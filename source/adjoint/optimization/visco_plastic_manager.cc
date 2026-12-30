/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/core/simulator_state.h>
#include <aspect/adjoint/optimization/visco_plastic_control.h>
#include <aspect/boundary_traction/interface.h>
#include <aspect/geometry_model/box.h>
#include <aspect/gravity_model/vertical.h>
#include <aspect/gravity_model/radial_constant.h>
#include <aspect/geometry_model/spherical_shell.h>
#include <aspect/boundary_velocity/interface.h>
#include <aspect/simulator.h>
#include <aspect/material_model/reference_profile_visco_plastic.h>
#include <aspect/adiabatic_conditions/function.h>
#include <aspect/adjoint/operators/pressure_normalization.h>
#include <aspect/adjoint/operators/conservative_cbf.h>
#include <deal.II/base/quadrature_lib.h>
#include <aspect/simulator/assemblers/stokes_viscosity.h>
#include <aspect/simulator/solver/stokes_block.h>
#include <aspect/simulator/solver/block_stokes_preconditioner.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_direct.h>
#include <chrono>
#include <sstream>
#include <iomanip>
#include <deal.II/base/scope_exit.h>
#include <deal.II/lac/lapack_full_matrix.h>

namespace aspect
{
  namespace MaterialModel
  {
    ASPECT_REGISTER_MATERIAL_MODEL(ReferenceProfileViscoPlastic,"reference profile visco plastic",
                                   "Serial closed-shell VP controls with prescribed reference density. Uses the Visco Plastic section.")
  }

  namespace Adjoint
  {
    namespace
    {
      using BV = LinearAlgebra::BlockVector;
      using BM = LinearAlgebra::BlockSparseMatrix;

      struct Transpose
      {
        aspect::internal::StokesBlock K;
        void vmult(BV &dst, const BV &src) const {K.Tvmult(dst,src);}
      };

      // Transpose the triangular coupling. Both variants use the original
      // approximate diagonal inverses, not a literal transpose of AMG.
      struct Lower
      {
        const BM &matrix;
        const LinearAlgebra::PreconditionAMG &velocity;
        const LinearAlgebra::PreconditionBase &pressure;
        mutable LinearAlgebra::Vector tmp;

        void vmult(BV &dst, const BV &src) const
        {
          velocity.vmult(dst.block(0),src.block(0));
          matrix.block(0,1).Tvmult(tmp,dst.block(0));
          tmp -= src.block(1);
          pressure.vmult(dst.block(1),tmp);
        }
      };

      struct Report
      {
        unsigned int n=0, iterations=0;
        double error=0;
      };

      Report solve_newton_transpose(const BM &matrix, const AffineConstraints<double> &constraints,
                                    const BV &rhs, BV &lambda, const std::string &method,
                                    const LinearAlgebra::PreconditionAMG *velocity,
                                    const LinearAlgebra::PreconditionBase *pressure,
                                    const std::vector<IndexSet> &partition, const MPI_Comm comm)
      {
        const auto nv = matrix.block(0,0).m();
        using Index = types::global_dof_index;
        const bool direct = method=="dense" || method=="sparse direct";
        AssertThrow(!direct || Utilities::MPI::n_mpi_processes(comm)==1,
                    ExcMessage("Distributed Newton transpose requires FGMRES."));
        std::vector<Index> free;
        unsigned int owned_free=0, valid=1;
        for (unsigned int block=0; block<2; ++block)
          for (const Index row : partition[block])
            {
              const Index i = row + block*nv;
              if (!constraints.is_constrained(i))
                {
                  ++owned_free;
                  if (direct)
                    free.push_back(i);
                }
              else if (block!=0 || !constraints.get_constraint_entries(i)->empty() ||
                       constraints.get_inhomogeneity(i)!=0. || rhs.block(block)[row]!=0.)
                valid=0;
            }
        AssertThrow(Utilities::MPI::min(valid,comm)==1,
                    ExcMessage("Expected condensed seed and homogeneous velocity constraints."));
        Report report;
        const unsigned int n = report.n = Utilities::MPI::sum(owned_free,comm);
        AssertThrow(n>0,ExcInternalError());
        BV b(partition,comm), x(partition,comm), check(partition,comm);
        b.block(0)=rhs.block(0);
        b.block(1)=rhs.block(1);
        x=0.;
        const Transpose op{aspect::internal::StokesBlock(matrix)};
        const double norm=b.l2_norm();
        if (direct)
          {
            Vector<double> f(n), solution(n);
            for (unsigned int i=0; i<n; ++i)
              f[i]=rhs[free[i]];
            if (method=="dense")
              {
                AssertThrow(n<=3500,ExcMessage("Dense Newton transpose exceeds the 3500 free DoF limit."));
                LAPACKFullMatrix<double> K(n);
                for (unsigned int i=0; i<n; ++i)
                  for (unsigned int j=0; j<n; ++j)
                    {
                      const unsigned int row=free[i]>=nv, col=free[j]>=nv;
                      K(i,j)=matrix.block(row,col).el(free[i]-row*nv,free[j]-col*nv);
                    }
                K.compute_lu_factorization();
                solution=f;
                K.solve(solution,true);
              }
            else
              {
#ifdef DEAL_II_WITH_UMFPACK
                std::vector<Index> local(nv+matrix.block(1,1).m(),n);
                for (unsigned int i=0; i<n; ++i)
                  local[free[i]]=i;
                const auto visit = [&](const auto &add)
                {
                  for (unsigned int i=0; i<n; ++i)
                    {
                      const unsigned int r=free[i]>=nv;
                      const auto row=free[i]-r*nv;
                      for (unsigned int c=0; c<2; ++c)
                        {
                          const auto &block=matrix.block(r,c);
                          for (auto it=block.begin(row); it!=block.end(row); ++it)
                            {
                              const auto j=local[it->column()+c*nv];
                              if (j<n && it->value()!=0.)
                                add(i,j,it->value());
                            }
                        }
                    }
                };
                DynamicSparsityPattern pattern(n,n);
                visit([&](Index i,Index j,double) {pattern.add(i,j);});
                SparsityPattern sparsity;
                sparsity.copy_from(pattern);
                SparseMatrix<double> K(sparsity);
                visit([&](Index i,Index j,double v) {K.set(i,j,v);});
                SparseDirectUMFPACK lu;
                lu.initialize(K);
                lu.Tvmult(solution,f);
#else
                AssertThrow(false,ExcMessage("Sparse direct Newton transpose requires UMFPACK."));
#endif
              }
            for (unsigned int i=0; i<n; ++i)
              x[free[i]]=solution[i];
            x.compress(VectorOperation::insert);
          }
        else if (norm>0.)
          {
            AssertThrow(velocity && pressure,ExcMessage("FGMRES requires block AMG."));
            SolverControl control(600,1e-12*norm);
            SolverFGMRES<BV> solver(control,SolverFGMRES<BV>::AdditionalData(50));
            if (method=="fgmres lower")
              solver.solve(op,x,b,Lower{matrix,*velocity,*pressure,b.block(1)});
            else
              {
                AssertThrow(method=="fgmres upper",ExcInternalError());
                aspect::internal::BlockSchurPreconditioner<LinearAlgebra::PreconditionAMG,
                  LinearAlgebra::PreconditionBase,LinearAlgebra::SparseMatrix,BV>
                  upper(*velocity,*pressure,matrix.block(0,1));
                solver.solve(op,x,b,upper);
              }
            report.iterations=control.last_step();
          }
        // Check all methods against the original four blocks, including
        // dummy rows. Never certify the factorization or Krylov estimate alone.
        op.vmult(check,x);
        check-=b;
        report.error=check.l2_norm()/(norm>0. ? norm : 1.);
        AssertThrow(report.error<1e-10,ExcMessage("Newton transpose residual exceeds tolerance."));
        lambda.reinit(rhs);
        lambda=0.;
        lambda.block(0)=x.block(0);
        lambda.block(1)=x.block(1);
        return report;
      }

      template<int dim>
      double stress_contraction(const SymmetricTensor<2,dim> &a,const SymmetricTensor<2,dim> &b,bool compressible)
      {
        return Assemblers::viscous_strain_entry(1.,a,b)+
               (compressible ? Assemblers::compressible_viscosity_entry(1.,trace(a),trace(b)) : 0.);
      }

      // The Picard operator supplies the residual and the frozen part of
      // its Jacobian. Differentiate only viscosity at the same quadrature.
      template<int dim,typename Add>
      void add_viscosity_tangent(const SimulatorAccess<dim> &access,
                                 const std::vector<int> &index,
                                 const double scaling,
                                 const double row_scale,
                                 const Add &add)
      {
        const auto &intro=access.introspection();
        FEValues<dim> fe(access.get_mapping(),access.get_fe(),intro.quadratures.velocities,
                         update_values|update_gradients|update_quadrature_points|update_JxW_values);
        std::vector<types::global_dof_index> ids(access.get_fe().dofs_per_cell);
        for (const auto &cell : access.get_dof_handler().active_cell_iterators())
          {
            fe.reinit(cell);
            cell->get_dof_indices(ids);
            MaterialModel::MaterialModelInputs<dim> in(fe,cell,intro,access.get_solution());
            MaterialModel::MaterialModelOutputs<dim> out(fe.n_quadrature_points,access.n_compositional_fields());
            auto d=std::make_shared<MaterialModel::ViscoPlasticDerivatives<dim>>(fe.n_quadrature_points);
            out.additional_outputs.push_back(d);
            access.get_material_model().evaluate(in,out);
            for (unsigned int q=0;q<fe.n_quadrature_points;++q)
              {
                const auto &dstrain=d->viscosity_derivative_wrt_strain_rate[q];
                const double dp=d->viscosity_derivative_wrt_pressure[q];
                std::vector<std::pair<unsigned int,double>> tests,trials;
                for (unsigned int i=0;i<ids.size();++i)
                  if (ids[i]<index.size() && index[ids[i]]>=0)
                    {
                      const auto strain=fe[intro.extractors.velocities].symmetric_gradient(i,q);
                      const double test=stress_contraction(strain,in.strain_rate[q],true);
                      if (test!=0.) tests.emplace_back(index[ids[i]],fe.JxW(q)*test);
                      trials.emplace_back(index[ids[i]],dstrain*strain+
                                          dp*scaling*fe[intro.extractors.pressure].value(i,q));
                    }
                for (const auto &[i,a]:tests)
                  for (const auto &[j,b]:trials)
                    add(i,j,a*b/row_scale);
              }
          }
      }

      // Serial reference solve in coordinates (u,p/scaling). The last
      // column spans the left nullspace, the last row fixes physical pressure.
      template<int dim>
      class BorderedVP
      {
        using V=Vector<double>;
        using M=LAPACKFullMatrix<double>;
        const SimulatorAccess<dim> &access;
        const double scaling;
        PressureNormalization<dim> gauge;
        std::vector<types::global_dof_index> free;
        std::vector<int> index;
        unsigned int nv,np,n;
        double row_scale=0.;
        M K;
        const bool sparse;
        SparsityPattern pattern;
        SparseMatrix<double> sparse_K;
        V x,accepted;
        double previous_norm=std::numeric_limits<double>::infinity(),fraction=1.;

        public:
          BorderedVP(const SimulatorAccess<dim> &a,Simulator<dim> &sim,double scale,bool sparse_direct)
            : access(a),scaling(scale),gauge(sim),sparse(sparse_direct)
          {
            nv=a.get_solution().block(0).size();
            np=a.get_solution().block(1).size();
            index.assign(nv+np,-1);
            const auto &constraints=a.get_current_constraints();
            for (unsigned int i=0;i<nv+np;++i)
              if (!constraints.is_constrained(i))
                {
                  index[i]=free.size();
                  free.push_back(i);
                }
              else
                AssertThrow(i<nv && constraints.get_constraint_entries(i)->empty() &&
                            constraints.get_inhomogeneity(i)==0.,ExcMessage("Expected homogeneous no-slip constraints."));
            n=free.size();
            AssertThrow(n>np && n<=(sparse ? 10000u : 3500u),
                        ExcMessage("Bordered VP requires interior velocities and at most 3500 dense or 10000 sparse free Stokes DoFs."));
            if (sparse)
              {
#ifndef DEAL_II_WITH_UMFPACK
                AssertThrow(false,ExcMessage("Sparse bordered VP requires UMFPACK."));
#endif
                // Include every possible viscosity derivative, even if its
                // coefficient vanishes at the initial, motionless state.
                DynamicSparsityPattern graph(n+1,n+1);
                std::vector<types::global_dof_index> ids(a.get_fe().dofs_per_cell);
                for (const auto &cell:a.get_dof_handler().active_cell_iterators())
                  {
                    cell->get_dof_indices(ids);
                    for (const auto i:ids)
                      if (i<index.size() && index[i]>=0)
                        for (const auto j:ids)
                          if (j<index.size() && index[j]>=0 && (i<nv || j<nv))
                            graph.add(index[i],index[j]);
                  }
                for (unsigned int i=n-np;i<n;++i)
                  {
                    graph.add(n,i);
                    graph.add(i,n);
                  }
                pattern.copy_from(graph);
                sparse_K.reinit(pattern);
              }
            else
              K.reinit(n+1);
            x.reinit(n+1);
            for (unsigned int i=n-np;i<n;++i) x[i]=gauge.target_pressure()/scaling;
          }

          void install(BV &state) const
          {
            state.block(0)=0.;
            state.block(1)=0.;
            for (unsigned int i=0;i<n;++i)
              state[free[i]]=x[i]*(free[i]>=nv ? scaling : 1.);
            state.compress(VectorOperation::insert);
          }

          bool step(const BM &matrix,const BV &load,const double tolerance,double &relative)
          {
            const auto &mean=gauge.mean_functional();
            if (sparse) sparse_K=0.;
            else K=0.;
            V b(n+1),res(n+1);
            for (unsigned int i=0;i<n;++i)
              {
                const unsigned int r=free[i]>=nv;
                b[i]=load[free[i]];
                const auto row=free[i]-r*nv;
                for (unsigned int c=0;c<2;++c)
                  {
                    const auto &block=matrix.block(r,c);
                    for (auto it=block.begin(row);it!=block.end(row);++it)
                      {
                        const int j=index[it->column()+c*nv];
                        if (j<0 || it->value()==0.) continue;
                        if (sparse) sparse_K.set(i,j,it->value());
                        else K(i,j)=it->value();
                      }
                  }
              }
            // Balance the constraint row against the physical equations.
            // Keep the scale fixed throughout the Newton solve.
            if (row_scale==0.)
              {
                for (unsigned int i=0;i<n-np;++i) row_scale=std::max(row_scale,std::abs(sparse ? sparse_K.diag_element(i) : K(i,i)));
                AssertThrow(std::isfinite(row_scale) && row_scale>0.,ExcMessage("Invalid viscous block."));
              }
            if (sparse) sparse_K*=1./row_scale;
            else K*=1./row_scale;
            b/=row_scale;
            const double norm=b.l2_norm();
            b[n]=gauge.target_pressure()/scaling;
            const auto add=[&](unsigned int i,unsigned int j,double value)
            {
              if (sparse) sparse_K.add(i,j,value);
              else K(i,j)+=value;
            };
            for (unsigned int i=n-np;i<n;++i)
              {
                add(n,i,mean[free[i]]);
                add(i,n,1./std::sqrt(double(np)));
              }
            if (sparse) sparse_K.vmult(res,x);
            else K.vmult(res,x);
            res-=b;
            const double datum_residual=res[n];
            const double datum_error=std::abs(datum_residual)*scaling;
            res[n]=0.;
            relative=res.l2_norm()/std::max(norm,1.e-30);
            res[n]=datum_residual;
            // Backtrack on the full augmented residual. Both endpoints
            // obey the same datum. A rejected trial needs no tangent or LU.
            const double trial_norm=res.l2_norm();
            if (trial_norm>(1.-1.e-4*fraction)*previous_norm && relative>=tolerance)
              {
                AssertThrow(fraction>1./4096.,ExcMessage("Bordered VP Newton backtracking failed."));
                fraction*=.5;
                x.sadd(.5,.5,accepted);
                access.get_pcout()<<"VP_BACKTRACK fraction="<<fraction<<std::endl;
                return false;
              }
            accepted=x;
            previous_norm=trial_norm;
            fraction=1.;
            add_viscosity_tangent(access,index,scaling,row_scale,add);
            if (relative<tolerance && datum_error<1.e-6 && std::abs(x[n])<tolerance*std::max(norm,1.e-30))
              return true;
            if (sparse)
              {
#ifdef DEAL_II_WITH_UMFPACK
                SparseDirectUMFPACK lu;
                lu.initialize(sparse_K);
                V update(n+1);
                lu.vmult(update,res);
                x-=update;
#endif
              }
            else
              {
                K.compute_lu_factorization();
                K.solve(res);
                x-=res;
              }
            return false;
          }

          Report transpose(const BV &rhs,BV &lambda) const
          {
            V b(n+1),check(n+1);
            for (unsigned int i=0;i<n;++i)
              b[i]=rhs[free[i]]*(free[i]>=nv ? scaling : 1.);
            auto solution=b;
            if (sparse)
              {
#ifdef DEAL_II_WITH_UMFPACK
                SparseDirectUMFPACK lu;
                lu.initialize(sparse_K);
                lu.Tvmult(solution,b);
                sparse_K.Tvmult(check,solution);
#endif
              }
            else
              {
                auto lu=K;
                lu.compute_lu_factorization();
                lu.solve(solution,true);
                K.Tvmult(check,solution);
              }
            check-=b;
            const double error=check.l2_norm()/std::max(1.e-30,b.l2_norm());
            AssertThrow(error<1.e-10,ExcMessage("Bordered Newton transpose residual exceeds tolerance."));
            lambda.reinit(rhs);
            lambda=0.;
            for (unsigned int i=0;i<n;++i) lambda[free[i]]=solution[i]/row_scale;
            lambda.compress(VectorOperation::insert);
            std::ostringstream datum;
            datum<<std::setprecision(17)<<solution[n]/scaling;
            access.get_pcout()<<"VP_DATUM gradient="<<datum.str()<<std::endl;
            return {n,1,error};
          }
      };

      // Each objective differentiates at fixed viscosity. Its
      // viscosity dual includes JxW and uses the native volume rule.
      // Complete both J_x and J_m before solving the bordered transpose.
      // Density, including its boundary trace, is independent of these VP
      // controls and of (u,p) for the admitted one-phase-per-composition EOS.
      template<int dim>
      void add_observation_viscosity(const SimulatorAccess<dim> &access,
                                     const MaterialModel::ViscoPlasticControl<dim> &control,
                                     const std::vector<ConservativeCBFResult<dim>> &paths,
                                     BV &physical,std::vector<double> &gradient)
      {
        const auto &intro=access.introspection();
        const auto &fe=access.get_fe();
        FEValues<dim> volume(access.get_mapping(),fe,QGauss<dim>(3),
                             update_values|update_gradients|update_quadrature_points);
        const auto nq=volume.n_quadrature_points;
        BV extra(intro.index_sets.system_partitioning,access.get_mpi_communicator());
        extra=0.;
        double replay=0.;
        for (const auto &path:paths)
          {
            replay=std::max(replay,path.native_replay_error);
            for (const auto &sample:path.material)
              {
                if (std::all_of(sample.viscosity.begin(),sample.viscosity.end(),[](double v){return v==0.;}))
                  continue;
                volume.reinit(sample.cell);
                AssertThrow(sample.viscosity.size()==nq && sample.volume_points==volume.get_quadrature_points(),
                            ExcMessage("Objective viscosity covectors must match the native quadrature."));
                MaterialModel::MaterialModelInputs<dim> in(volume,sample.cell,intro,access.get_solution());
                in.requested_properties=MaterialModel::MaterialProperties::viscosity|MaterialModel::MaterialProperties::density;
                MaterialModel::MaterialModelOutputs<dim> out(nq,access.n_compositional_fields());
                auto d=std::make_shared<MaterialModel::ViscoPlasticDerivatives<dim>>(nq);
                out.additional_outputs.push_back(d);
                access.get_material_model().evaluate(in,out);
                Vector<double> local(fe.dofs_per_cell);
                for (unsigned int q=0;q<nq;++q)
                  {
                    const auto dual=d->pullback(q,sample.viscosity[q]);
                    control.accumulate(dual,gradient);
                    for (unsigned int i=0;i<fe.dofs_per_cell;++i)
                      local[i]+=dual.strain_rate*volume[intro.extractors.velocities].symmetric_gradient(i,q)
                                +dual.pressure*volume[intro.extractors.pressure].value(i,q);
                  }
                sample.cell->distribute_local_to_global(local,extra);
              }
          }
        extra.compress(VectorOperation::add);
        physical+=extra;
        double norm=0.;
        for (double v:gradient) norm+=v*v;
        access.get_pcout()<<"VP_OBSERVATION replay="<<replay<<" direct="<<std::sqrt(norm)
                          <<" strain="<<extra.block(0).l2_norm()<<" pressure="<<extra.block(1).l2_norm()<<std::endl;
      }

      template <int dim>
      double integrate_controls(const SimulatorAccess<dim> &access,
                              const MaterialModel::ViscoPlasticControl<dim> &control,
                              const LinearAlgebra::BlockVector &lambda,
                              std::vector<double> &gradient)
      {
        const auto &intro = access.introspection();
        FEValues<dim> fe(access.get_mapping(),access.get_fe(),intro.quadratures.velocities,
                         update_values|update_gradients|update_quadrature_points|update_JxW_values);
        const unsigned int n = fe.n_quadrature_points;
        std::vector<SymmetricTensor<2,dim>> test(n);
        std::vector<types::global_dof_index> indices(access.get_fe().dofs_per_cell);
        const MPI_Comm comm=access.get_mpi_communicator();
        BV relevant(intro.index_sets.system_partitioning,intro.index_sets.system_relevant_partitioning,comm);
        relevant=lambda;
        LinearAlgebra::Vector load(intro.index_sets.system_partitioning[0],comm);
        const types::global_dof_index dummy=0;
        const double zero=0.;
        load.add(0,&dummy,&zero);
        unsigned int plastic=0;
        std::uint64_t signature=0;
        for (const auto &cell : access.get_dof_handler().active_cell_iterators())
          {
            if (!cell->is_locally_owned())
              continue;
            // Hash each cell independently so repartitioning preserves the signature.
            std::uint64_t branch_hash=14695981039346656037ULL;
            for (const char c : cell->id().to_string())
              branch_hash=(branch_hash ^ static_cast<unsigned char>(c))*1099511628211ULL;
            fe.reinit(cell);
            cell->get_dof_indices(indices);
            fe[intro.extractors.velocities].get_function_symmetric_gradients(relevant,test);
            MaterialModel::MaterialModelInputs<dim> in(fe,cell,intro,access.get_solution());
            MaterialModel::MaterialModelOutputs<dim> out(n,access.n_compositional_fields());
            auto d = std::make_shared<MaterialModel::ViscoPlasticDerivatives<dim>>(n);
            out.additional_outputs.push_back(d);
            access.get_material_model().evaluate(in,out);
            for (unsigned int q=0; q<n; ++q)
              {
                const auto force = out.densities[q]*access.get_gravity_model().gravity_vector(in.position[q]);
                for (unsigned int i=0; i<indices.size(); ++i)
                  if (indices[i]<load.size() && !access.get_current_constraints().is_constrained(indices[i]))
                    load[indices[i]] += fe.JxW(q)*(force*fe[intro.extractors.velocities].value(i,q));
                // A nonzero cohesion partial identifies an active, uncapped
                // plastic branch in the fixed-friction benchmark.
                for (const auto &phase : d->parameters[q])
                  {
                    const bool active = phase[MaterialModel::ViscoPlasticDerivatives<dim>::cohesion]!=0.;
                    plastic += active;
                    branch_hash=(branch_hash ^ active)*1099511628211ULL;
                  }
                const double seed = -fe.JxW(q)*stress_contraction(test[q],in.strain_rate[q],access.get_material_model().is_compressible());
                control.accumulate(d->pullback(q,seed),gradient);
              }
            signature+=branch_hash;
          }
        load.compress(VectorOperation::add);
        std::vector<double> global(gradient.size());
        Utilities::MPI::sum(gradient,comm,global);
        gradient.swap(global);
        plastic=Utilities::MPI::sum(plastic,comm);
        signature=Utilities::MPI::sum(signature,comm);
        access.get_pcout()<<"VP_ACTIVE cohesion="<<plastic<<" signature="<<signature<<std::endl;
        return load.l2_norm();
      }
    }

    template <int dim>
    std::pair<double,std::vector<double>>
    Manager<dim>::evaluate_visco_plastic_parameters(const std::vector<double> &x, const bool keep_state)
    {
      auto &s = *simulator;
      const auto &p = s.parameters;
      const auto &intro = this->introspection();
      auto *model = dynamic_cast<MaterialModel::ViscoPlastic<dim> *>(s.material_model.get());
      const auto &geometry=this->get_geometry_model();
      const auto &gravity=this->get_gravity_model();
      const bool box=typeid(geometry)==typeid(GeometryModel::Box<dim>) &&
                     typeid(gravity)==typeid(GravityModel::Vertical<dim>);
      const bool shell=dim==3 && typeid(geometry)==typeid(GeometryModel::SphericalShell<dim>) &&
                       typeid(gravity)==typeid(GravityModel::RadialConstant<dim>) &&
                       geometry.get_used_boundary_indicators().size()==2;
      const bool closed=p.use_conservative_reference_density_discretization;
      const auto &bc = this->get_boundary_velocity_manager();
      if (closed)
        AssertThrow(shell && dynamic_cast<MaterialModel::ReferenceProfileViscoPlastic<dim> *>(model) &&
                    typeid(this->get_adiabatic_conditions())==typeid(AdiabaticConditions::Function<dim>) &&
                    p.pressure_normalization=="surface" && s.do_pressure_rhs_compatibility_modification &&
                    Utilities::MPI::n_mpi_processes(this->get_mpi_communicator())==1 &&
                    (material_parameter_optimization.newton_transpose_solver=="dense" ||
                     material_parameter_optimization.newton_transpose_solver=="sparse direct") &&
                    geometry.get_periodic_boundary_pairs().empty() &&
                    bc.get_zero_boundary_velocity_indicators()==geometry.get_used_boundary_indicators(),
                    ExcMessage("Closed VP needs a serial no-slip shell, reference profile visco plastic, Function adiabat, surface pressure and dense or sparse direct transpose."));
      AssertThrow((box || shell) &&
                  model && (closed || typeid(*model)==typeid(MaterialModel::ViscoPlastic<dim>)) &&
                  s.timestep_number==0 && p.start_time==p.end_time && !p.initial_adaptive_refinement &&
                  !p.run_postprocessors_on_nonlinear_iterations && !s.stokes_matrix_free &&
                  !p.use_direct_stokes_solver && !p.mesh_deformation_enabled && !p.include_melt_transport &&
                  !p.use_locally_conservative_discretization && !p.use_equal_order_interpolation_for_stokes &&
                  !p.enable_elasticity && !p.enable_additional_stokes_rhs && !p.enable_prescribed_dilation &&
                  (closed || (!model->is_compressible() && p.formulation_mass_conservation==Parameters<dim>::Formulation::MassConservation::incompressible &&
                  p.pressure_normalization=="no" && !s.do_pressure_rhs_compatibility_modification)) &&
                  p.nullspace_removal==Parameters<dim>::NullspaceRemoval::none &&
                  p.material_averaging==MaterialModel::MaterialAveraging::none &&
                  this->get_boundary_traction_manager().get_prescribed_boundary_traction_indicators().empty() &&
                  intro.block_indices.velocities==0 && intro.block_indices.pressure==1 &&
                  this->get_fe().base_element(intro.base_elements.velocities).degree==2 &&
                  this->get_fe().base_element(intro.base_elements.pressure).degree==1,
                  ExcMessage("Visco Plastic controls require an instantaneous Q2/Q1 box with vertical gravity or full 3D shell with constant radial gravity, "
                             "no averaging and compatible pressure and assembly settings."));
      const auto top = this->get_geometry_model().translate_symbolic_boundary_name_to_id("top");
      const auto &names = bc.get_active_plugin_names();
      AssertThrow(closed || (!bc.get_prescribed_boundary_velocity_indicators().count(top) &&
                  !bc.get_zero_boundary_velocity_indicators().count(top) &&
                  !bc.get_tangential_boundary_velocity_indicators().count(top) &&
                  std::all_of(names.begin(),names.end(),[](const auto &name) {return name=="function";}) &&
                  (!shell || bc.get_prescribed_boundary_velocity_indicators().count(
                     geometry.translate_symbolic_boundary_name_to_id("bottom"))) &&
                  this->get_geometry_model().get_periodic_boundary_pairs().empty()),
                  ExcMessage("Visco Plastic controls require open top and fixed function velocities, including the shell bottom."));
      ScopedSimulatorState restore(s);
      MaterialModel::ViscoPlasticControl<dim> control(*model,intro.chemical_composition_field_names(),
                                                     material_parameter_optimization.rheology_controls,x);
      if (closed)
        {
          s.pressure_scaling=native_pressure_scaling;
          s.last_pressure_normalization_adjustment=0.;
          s.compute_current_constraints();
          BorderedVP<dim> solver(*this,s,s.pressure_scaling,material_parameter_optimization.newton_transpose_solver=="sparse direct");
          BV owned(intro.index_sets.system_partitioning,this->get_mpi_communicator());
          owned=s.solution;
          double relative=0.;
          bool converged=false;
          // Iteration zero uses the VP reference strain rate. Always
          // linearize the actual state-dependent law, including at rest.
          for (s.nonlinear_iteration=1;s.nonlinear_iteration<=p.max_nonlinear_iterations;++s.nonlinear_iteration)
            {
              solver.install(owned);
              s.solution=owned;
              s.current_linearization_point=owned;
              s.rebuild_stokes_matrix=true;
              s.assemble_stokes_system();
              converged=solver.step(s.system_matrix,s.system_rhs,std::min(p.nonlinear_tolerance,1.e-9),relative);
              this->get_pcout()<<"VP_BORDERED step="<<s.nonlinear_iteration<<" relative="<<relative<<std::endl;
              if (converged) break;
            }
          AssertThrow(converged && relative<1.e-9,ExcMessage("Bordered VP Newton failed to converge."));
          std::vector<double> gradient(x.size(),0.);
          std::vector<std::unique_ptr<ObjectiveResult>> results;
          if (objective_manager.get_active_plugin_names().front()=="velocity misfit")
            results=objective_manager.evaluate_and_assemble_right_hand_sides();
          else
            {
              TableHandler temporary;
              const auto required=objective_manager.required_forward_postprocessors();
              if (!required.empty())
                s.postprocess_manager.execute_selected_postprocessors(required,temporary);
              auto evaluations=objective_manager.evaluate_native_conservative_objectives();
              AssertThrow(evaluations.size()==1 || evaluations.size()==2,ExcInternalError());
              auto result=std::make_unique<ObjectiveResult>();
              result->objective_name=evaluations.size()==1 ? evaluations.front().objective_name :
                                     "conservative CBF misfit + geoid";
              result->value=0.;
              result->right_hand_side.reinit(intro.index_sets.system_partitioning,this->get_mpi_communicator());
              result->right_hand_side=0.;
              // Sum weighted physical seeds before the single bordered
              // transpose. Each observation also has its own direct VJP.
              for (auto &evaluation:evaluations)
                {
                  result->value+=evaluation.value;
                  auto &seed=evaluation.seed;
                  add_observation_viscosity<dim>(*this,control,seed.direct_paths,seed.physical_state,gradient);
                  result->right_hand_side+=seed.physical_state;
                }
              results.push_back(std::move(result));
            }
          AssertThrow(results.size()==1 && std::isfinite(results[0]->value),ExcMessage("Invalid VP objective."));
          auto state=std::make_unique<AdjointState>();
          state->objective_name=results[0]->objective_name;
          const auto report=solver.transpose(results[0]->right_hand_side,state->solution);
          integrate_controls<dim>(*this,control,state->solution,gradient);
          for (double value:gradient) AssertThrow(std::isfinite(value),ExcMessage("Nonfinite VP gradient."));
          this->get_pcout()<<"VP_CLOSED free="<<report.n<<" relative="<<relative<<" transpose="<<report.error<<std::endl;
          const double value=results[0]->value;
          if (keep_state)
            {
              objective_results=std::move(results);
              adjoint_states.clear();
              adjoint_states.push_back(std::move(state));
              restore.release();
              control.commit();
            }
          return {value,std::move(gradient)};
        }
      auto &newton = s.newton_handler->parameters;
      const auto saved = newton;
      const bool system = s.assemble_newton_stokes_system, matrix = s.assemble_newton_stokes_matrix;
      const double tolerance = p.linear_stokes_solver_tolerance;
      ScopeExit reset([&]()
      {
        newton = saved;
        s.parameters.linear_stokes_solver_tolerance = tolerance;
        s.assemble_newton_stokes_system = system;
        s.assemble_newton_stokes_matrix = matrix;
      });
      s.rebuild_stokes_matrix = s.rebuild_stokes_preconditioner = true;
      using Clock = std::chrono::steady_clock;
      const auto begin=Clock::now();
      s.solve_single_advection_iterated_newton_stokes(true);
      const auto accepted=Clock::now();

      // Solve the implicit equation at the accepted state. The last forward
      // iteration may have used a damped Jacobian or an earlier iterate.
      s.current_linearization_point = s.solution;
      s.assemble_newton_stokes_system = s.assemble_newton_stokes_matrix = true;
      s.rebuild_stokes_matrix = true;
      newton.newton_derivative_scaling_factor = 1.;
      newton.velocity_block_stabilization = Newton::Parameters::Stabilization::none;
      s.set_assemblers();
      s.compute_current_constraints();
      s.assemble_stokes_system();
      const auto assembled=Clock::now();
      const double residual = std::hypot(s.system_rhs.block(0).l2_norm(),s.system_rhs.block(1).l2_norm());
      auto results = objective_manager.evaluate_and_assemble_right_hand_sides();
      AssertThrow(results.size()==1 && std::isfinite(results[0]->value) && std::isfinite(residual),
                  ExcMessage("Invalid Newton control objective or residual."));
      auto state = std::make_unique<AdjointState>();
      state->objective_name = results[0]->objective_name;
      const auto &method=material_parameter_optimization.newton_transpose_solver;
      const auto start=Clock::now();
      if (method=="fgmres lower" || method=="fgmres upper")
        {
          AssertThrow(!p.use_bfbt && p.stokes_solver_type==Parameters<dim>::StokesSolverType::block_amg,
                      ExcMessage("Use block AMG with the standard pressure mass approximation."));
          s.rebuild_stokes_preconditioner=true;
          s.build_stokes_preconditioner();
        }
      const auto report=solve_newton_transpose(s.system_matrix,s.current_constraints,
                                               results[0]->right_hand_side,state->solution,method,
                                               s.Amg_preconditioner.get(),s.Mp_preconditioner.get(),
                                               intro.index_sets.stokes_partitioning,this->get_mpi_communicator());
      const auto solved=Clock::now();
      std::vector<double> gradient(x.size(),0.);
      const double load = integrate_controls<dim>(*this,control,state->solution,gradient);
      const auto ms=[](Clock::duration t) {return std::chrono::duration<double,std::milli>(t).count();};
      const std::vector<double> local_times={ms(accepted-begin),ms(assembled-accepted),
                                             ms(solved-start),ms(Clock::now()-solved)};
      std::vector<double> maxima(local_times.size());
      Utilities::MPI::max(local_times,this->get_mpi_communicator(),maxima);
      this->get_pcout()<<"VP_TIMING free="<<report.n<<" iterations="<<report.iterations
                       <<" forward_ms="<<maxima[0]<<" assembly_ms="<<maxima[1]
                       <<" transpose_ms="<<maxima[2]<<" vjp_ms="<<maxima[3]<<std::endl;
      const double relative = residual/std::max(1.,load);
      AssertThrow(relative<1e-9,ExcMessage("Accepted Newton residual exceeds the control tolerance."));
      for (const double value : gradient)
        AssertThrow(std::isfinite(value),ExcMessage("Nonfinite rheology gradient."));
      const double value = results[0]->value;
      this->get_pcout()<<"ASPECT_VP_ADJOINT residual="<<residual<<" relative="<<relative<<" transpose="<<report.error<<std::endl;
      if (keep_state)
        {
          objective_results = std::move(results);
          adjoint_states.clear();
          adjoint_states.push_back(std::move(state));
          restore.release();
          control.commit();
        }
      return {value,std::move(gradient)};
    }
  }
#define INSTANTIATE(dim) template std::pair<double,std::vector<double>> Adjoint::Manager<dim>::evaluate_visco_plastic_parameters(const std::vector<double> &,bool);
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}
