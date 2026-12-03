/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/material_model/simple.h>
#include <aspect/postprocess/interface.h>
#include <aspect/postprocess/geoid_harmonics.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/postprocess/boundary_pressures.h>
#include <aspect/gravity_model/interface.h>
#include <aspect/adjoint/operators/q1_density_control.h>
#include <aspect/adjoint/operators/density_geoid_operator.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/adjoint/core/simulator_state.h>
#include <aspect/simulator/solver/stokes_block.h>
#include <aspect/simulator/assemblers/interface.h>
#include <aspect/simulator.h>
#include <aspect/utilities.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_values.h>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <memory>
#include <cstdlib>
#include <map>
#include "density_checks.h"
#include "../m2_shell/constraint_audit.h"
#include "../m2_shell/mapping_audit.h"
#include "../adjoint_consistency/normalization_audit.h"
#include "../adjoint_consistency/native_trace_audit.h"
#include "../adjoint_consistency/volume_loss_audit.h"

namespace
{
  using namespace dealii;
  namespace LA=aspect::LinearAlgebra;
  // Test-only alternative forward pressure couplings. Unknown assembler types
  // deliberately remain ineligible for the production adjoint capability gate.
  template<int dim> class PressurePrototype : public aspect::Assemblers::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      void execute(aspect::internal::Assembly::Scratch::ScratchBase<dim> &base,
                   aspect::internal::Assembly::CopyData::CopyDataBase<dim> &copy) const override
      {
        auto &scratch=dynamic_cast<aspect::internal::Assembly::Scratch::StokesSystem<dim>&>(base);
        auto &data=dynamic_cast<aspect::internal::Assembly::CopyData::StokesSystem<dim>&>(copy);
        if(!scratch.rebuild_stokes_matrix)return;
        const auto &intro=this->introspection();const auto &fe=this->get_fe();
        const std::string kind=std::getenv("M3C_PRESSURE_PROTOTYPE");
        AssertThrow(kind=="gradient" || kind=="q6",ExcMessage("Unknown test pressure prototype."));
        const unsigned int order=kind=="q6" ? (std::getenv("M2_SHELL_QUADRATURE") ? std::stoul(std::getenv("M2_SHELL_QUADRATURE")):6):3;
        AssertThrow(order>=3 && order<=8,ExcMessage("Test pressure quadrature must have 3 to 8 points per direction."));
        FEValues<dim> higher(this->get_mapping(),fe,QGauss<dim>(order),update_values|update_gradients|update_JxW_values);
        higher.reinit(scratch.material_model_inputs.current_cell);
        std::vector<unsigned int> local;
        for(unsigned int i=0;i<fe.dofs_per_cell;++i)if(intro.is_stokes_component(fe.system_to_component_index(i).first))local.push_back(i);
        for(unsigned int i=0;i<local.size();++i)for(unsigned int j=0;j<local.size();++j)
          if(fe.system_to_component_index(local[i]).first!=intro.component_indices.pressure && fe.system_to_component_index(local[j]).first==intro.component_indices.pressure)
            {
              double delta=0;const auto &native=scratch.finite_element_values;
              for(unsigned int q=0;q<native.n_quadrature_points;++q)
                delta+=native[intro.extractors.velocities].divergence(local[i],q)*native[intro.extractors.pressure].value(local[j],q)*native.JxW(q);
              for(unsigned int q=0;q<higher.n_quadrature_points;++q)
                if(kind=="q6")delta-=higher[intro.extractors.velocities].divergence(local[i],q)*higher[intro.extractors.pressure].value(local[j],q)*higher.JxW(q);
                else delta+=(higher[intro.extractors.velocities].value(local[i],q)*higher[intro.extractors.pressure].gradient(local[j],q))*higher.JxW(q);
              data.local_matrix(i,j)+=this->get_pressure_scaling()*delta;
            }
      }
  };
  template<int dim> void connect(aspect::SimulatorSignals<dim> &signals)
  {
    signals.set_assemblers.connect([](const aspect::SimulatorAccess<dim> &,aspect::Assemblers::Manager<dim> &manager)
    {if(std::getenv("M3C_PRESSURE_PROTOTYPE"))manager.stokes_system.emplace_back(std::make_unique<PressurePrototype<dim>>());});
    if(std::getenv("M2_SHELL_SCALE"))signals.modify_pressure_scaling.connect([](const double,const double,const double){return std::stod(std::getenv("M2_SHELL_SCALE"));});
  }
  ASPECT_REGISTER_SIGNALS_CONNECTOR(connect<2>,connect<3>)
  template<int dim> class ShellMaterial : public aspect::MaterialModel::Simple<dim>
  {
    public:
      inline static const aspect::Adjoint::Q1DensityControl<dim> *space=nullptr;
      inline static const LA::Vector *direction=nullptr;
      inline static double epsilon=0;
      inline static double solver_estimate=0,solver_tolerance=0;
      inline static bool solver_success=false;
      inline static std::unique_ptr<LA::BlockVector> before_normalization;
      void initialize() override
      {
        deal_II_exceptions::suppress_stacktrace_in_exceptions();
        aspect::MaterialModel::Simple<dim>::initialize();
        if(std::getenv("ASPECT_INITIAL_PRESSURE_SHIFT"))
          this->get_signals().post_set_initial_state.connect([this](const aspect::SimulatorAccess<dim> &)
          {
            LA::BlockVector initial(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());initial=this->get_solution();
            initial.block(this->introspection().block_indices.pressure).add(std::stod(std::getenv("ASPECT_INITIAL_PRESSURE_SHIFT")));
            const_cast<LA::BlockVector&>(this->get_solution())=initial;
            // The first native linearization/initial guess comes from old_solution.
            const_cast<LA::BlockVector&>(this->get_old_solution())=initial;
          });
        this->get_signals().post_stokes_solver.connect([](const aspect::SimulatorAccess<dim> &access,const unsigned int,const unsigned int,const SolverControl &cheap,const SolverControl &expensive)
        {
          const auto &accepted=expensive.last_check()==SolverControl::success ? expensive:cheap;
          solver_estimate=accepted.last_value();solver_tolerance=accepted.tolerance();solver_success=accepted.last_check()==SolverControl::success;
          before_normalization=std::make_unique<LA::BlockVector>(access.introspection().index_sets.system_partitioning,access.get_mpi_communicator());
          *before_normalization=access.get_solution();
        });
      }
      bool is_compressible() const override { return true; }
      void evaluate(const aspect::MaterialModel::MaterialModelInputs<dim> &in,
                    aspect::MaterialModel::MaterialModelOutputs<dim> &out) const override
      {
        aspect::MaterialModel::Simple<dim>::evaluate(in,out);
        std::vector<double> perturbation(in.n_evaluation_points());
        if(space && in.current_cell.state()==IteratorState::valid)
          perturbation=space->sample(in.current_cell,in.position,*direction);
        for(unsigned int q=0;q<in.n_evaluation_points();++q)
          {
            const auto &p=in.position[q];
            out.densities[q]=2+.1*p[0]+.07*p[1]*p[dim-1]+epsilon*perturbation[q];
            out.viscosities[q]=1+.1*p[dim-1]*p[dim-1];
            out.compressibilities[q]=0;
          }
      }
  };
  ASPECT_REGISTER_MATERIAL_MODEL(ShellMaterial,"conservative geoid audit material","Frozen shell material, test-only Q1 density perturbations.")

  template<int dim> class DensityAudit : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      std::list<std::string> required_other_postprocessors() const override
      {return std::getenv("M3C_CBF_AUDIT") ? std::list<std::string>{"dynamic topography"}:std::list<std::string>{};}
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        AssertThrow(dim==3,ExcMessage("Shell geoid audit requires 3D."));
        auto &sim=const_cast<aspect::Simulator<dim>&>(this->get_simulator());
        if(std::getenv("M2_SHELL_ASSEMBLY_ONLY"))aspect::Adjoint::StokesAdjointSolver<dim>(sim).assemble_for_diagnostics(std::getenv("M2_SHELL_SCALE") ? std::stod(std::getenv("M2_SHELL_SCALE")):2.3);
        const auto view=aspect::Adjoint::StokesAdjointSolver<dim>(sim).assembled_linearization();
        if(std::getenv("ASPECT_NORMALIZATION_AUDIT"))discrete_graph::audit_normalization(sim,*this);
        if(std::getenv("M2_SHELL_CONSTRAINTS"))shell_constraints::run(*this,view);
        LA::BlockVector full(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());full=this->get_solution();full.block(1)/=view.pressure_scaling;view.constraints.set_zero(full);
        LA::BlockVector state(view.partitioning,this->get_mpi_communicator()),residual(view.partitioning,this->get_mpi_communicator());state.block(0)=full.block(0);state.block(1)=full.block(1);
        aspect::internal::StokesBlock(view.matrix).vmult(residual,state);for(unsigned int b=0;b<2;++b)residual.block(b)-=view.right_hand_side.block(b);
        const double true_residual=residual.l2_norm();
        const bool primal_accepted=ShellMaterial<dim>::solver_success && true_residual<=1.05*ShellMaterial<dim>::solver_tolerance;
        full=0;full.block(1)=1;view.constraints.set_zero(full);
        LA::BlockVector mode(view.partitioning,this->get_mpi_communicator()),right(view.partitioning,this->get_mpi_communicator()),left(view.partitioning,this->get_mpi_communicator());mode.block(0)=full.block(0);mode.block(1)=full.block(1);
        aspect::internal::StokesBlock(view.matrix).vmult(right,mode);aspect::internal::StokesBlock(view.matrix).Tvmult(left,mode);
        double compatibility=0;for(unsigned int b=0;b<2;++b)compatibility+=mode.block(b)*view.right_hand_side.block(b);
        const double right_norm=right.l2_norm(),left_norm=left.l2_norm();
        if(std::getenv("M2_SHELL_MAPPING_STUDY"))shell_mapping::run(*this,view,right_norm);
        AssertThrow(ShellMaterial<dim>::before_normalization || std::getenv("M2_SHELL_ASSEMBLY_ONLY"),ExcInternalError());
        LA::BlockVector pre(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());
        if(ShellMaterial<dim>::before_normalization)pre=*ShellMaterial<dim>::before_normalization;else pre=this->get_solution();
        pre.block(1)/=view.pressure_scaling;view.constraints.set_zero(pre);
        LA::BlockVector pre_state(view.partitioning,this->get_mpi_communicator()),pre_residual(view.partitioning,this->get_mpi_communicator()),shift(view.partitioning,this->get_mpi_communicator());
        pre_state.block(0)=pre.block(0);pre_state.block(1)=pre.block(1);
        aspect::internal::StokesBlock(view.matrix).vmult(pre_residual,pre_state);
        for(unsigned int b=0;b<2;++b)pre_residual.block(b)-=view.right_hand_side.block(b);
        shift=state;shift-=pre_state;
        const double pre_true=pre_residual.l2_norm(),pressure_shift=(shift.block(1)*mode.block(1))/(mode.block(1)*mode.block(1));
        auto predicted=right;predicted*=pressure_shift;residual-=pre_residual;residual-=predicted;
        const double shift_identity_error=residual.l2_norm();
        if(std::getenv("M3C_EXPORT_MATRIX"))
          {
            AssertThrow(Utilities::MPI::n_mpi_processes(this->get_mpi_communicator())==1,ExcMessage("Tiny shell matrix export is serial only."));
            const auto nv=view.matrix.block(0,0).m(),np=view.matrix.block(1,1).m();
            std::vector<types::global_dof_index> free;
            for(types::global_dof_index i=0;i<nv+np;++i)if(!view.constraints.is_constrained(i))free.push_back(i);
            AssertThrow(free.size()<=4000,ExcMessage("Refusing oversized dense-reference shell export; use refinement zero."));
            const auto mean=aspect::Adjoint::StokesAdjointSolver<dim>(sim).pressure_mean_functional();
            std::ofstream matrix(this->get_output_directory()+"matrix.csv"),vectors(this->get_output_directory()+"vectors.csv");
            matrix<<std::setprecision(17)<<"row,column,value\n";vectors<<std::setprecision(17)<<"index,global_index,is_pressure,rhs,pre,post,mean\n";
            for(unsigned int i=0;i<free.size();++i)
              {
                const unsigned int b=free[i]>=nv;const auto row=free[i]-(b ? nv:0);
                vectors<<i<<","<<free[i]<<","<<b<<","<<view.right_hand_side.block(b)[row]<<","<<pre_state.block(b)[row]<<","<<state.block(b)[row]<<","<<mean.block(b)[row]<<"\n";
                for(unsigned int j=0;j<free.size();++j)
                  {
                    const unsigned int c=free[j]>=nv;const auto column=free[j]-(c ? nv:0);
                    const double value=view.matrix.block(b,c).el(row,column);
                    if(value!=0)matrix<<i<<","<<j<<","<<value<<"\n";
                  }
              }
            // Independent pressure-coupling quadrature experiment only.
            // This does not replace any native matrix, solve or residual.
            std::vector<int> position(nv+np,-1);
            for(unsigned int i=0;i<free.size();++i)position[free[i]]=i;
            for(const unsigned int order:{3,4,5,6})
              {
                FEValues<dim> values(this->get_mapping(),this->get_fe(),QGauss<dim>(order),update_values|update_gradients|update_JxW_values);
                std::map<std::pair<int,int>,std::pair<double,double>> coupling;
                std::vector<types::global_dof_index> indices(this->get_fe().dofs_per_cell);
                const auto &intro=this->introspection();
                for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
                  {
                    values.reinit(cell);cell->get_dof_indices(indices);
                    std::vector<unsigned int> velocity,pressure;
                    std::vector<std::vector<std::pair<int,double>>> expansion(indices.size());
                    for(unsigned int i=0;i<indices.size();++i)
                      if(indices[i]<nv+np)
                        {
                          if(view.constraints.is_constrained(indices[i]))
                            {const auto entries=view.constraints.get_constraint_entries(indices[i]);if(entries)for(const auto &entry:*entries)if(entry.first<nv+np && position[entry.first]>=0)expansion[i].emplace_back(position[entry.first],entry.second);}
                          else expansion[i].emplace_back(position[indices[i]],1);
                          if(!expansion[i].empty()){if(indices[i]<nv)velocity.push_back(i);else pressure.push_back(i);}
                        }
                    for(const auto i:velocity)for(const auto j:pressure)
                      {
                        double divergence=0,gradient=0;
                        for(unsigned int q=0;q<values.n_quadrature_points;++q)
                          {
                            divergence-=view.pressure_scaling*values[intro.extractors.velocities].divergence(i,q)*values[intro.extractors.pressure].value(j,q)*values.JxW(q);
                            gradient+=view.pressure_scaling*(values[intro.extractors.velocities].value(i,q)*values[intro.extractors.pressure].gradient(j,q))*values.JxW(q);
                          }
                        for(const auto &row:expansion[i])for(const auto &column:expansion[j])
                          {auto &entry=coupling[{row.first,column.first}];entry.first+=row.second*column.second*divergence;entry.second+=row.second*column.second*gradient;}
                      }
                  }
                std::ofstream out(this->get_output_directory()+"pressure-q"+std::to_string(order)+".csv");
                out<<std::setprecision(17)<<"row,column,divergence,gradient\n";
                for(const auto &entry:coupling)out<<entry.first.first<<","<<entry.first.second<<","<<entry.second.first<<","<<entry.second.second<<"\n";
              }
          }
        using Coefficients=aspect::Postprocess::SphericalHarmonicCoefficients;
        aspect::Adjoint::Q1DensityControl<dim> space(this->get_simulator());
        auto direction=space.vector(),dual=space.vector();
        const auto points=DoFTools::map_dofs_to_support_points(this->get_mapping(),space.dof_handler());
        for(const auto i:space.owned())
          {const auto &p=points.at(i);direction[i]=.3+.2*p[0]-.17*p[1]+.11*p[0]*p[dim-1];}
        direction.compress(VectorOperation::insert);
        auto ghost=space.ghosted(direction);
        struct Reset {~Reset(){ShellMaterial<dim>::space=nullptr;ShellMaterial<dim>::direction=nullptr;ShellMaterial<dim>::epsilon=0;}} reset;
        ShellMaterial<dim>::space=&space;ShellMaterial<dim>::direction=&ghost;
        Coefficients seed(2,4),independent(2,4);
        for(unsigned int i=0;i<seed.size();++i)
          {seed.cosine(i)=(.2+.013*i)/aspect::constants::big_g;seed.sine(i)=(-.1+.017*i)/aspect::constants::big_g;}
        const auto native=aspect::Postprocess::compute_density_geoid_harmonics(*this,2,4,1,1);
        if(std::getenv("M3C_CBF_AUDIT"))
          {
            if(std::getenv("ASPECT_TRACE_AUDIT"))native_trace::audit(*this,space,ghost);
            const auto &topo=this->get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::DynamicTopography<dim>>();
            const auto &means=this->get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::BoundaryPressures<dim>>();
            const auto &intro=this->introspection();const auto &fe=this->get_fe();
            const auto unit=fe.base_element(intro.base_elements.temperature).get_unit_face_support_points();
            FEFaceValues<dim> support(this->get_mapping(),fe,Quadrature<dim-1>(unit),update_values|update_gradients|update_normal_vectors|update_quadrature_points);
            std::ofstream out(this->get_output_directory()+"cbf-support-rank"+std::to_string(Utilities::MPI::this_mpi_process(this->get_mpi_communicator()))+".csv");
            out<<std::setprecision(17)<<"boundary,x,y,z,nx,ny,nz,density,written_h,candidate_h\n";
            std::vector<types::global_dof_index> face_indices(fe.dofs_per_face);
            for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())for(const auto f:cell->face_indices())if(cell->at_boundary(f))
              {
                const bool bottom=cell->face(f)->boundary_id()==this->get_geometry_model().translate_symbolic_boundary_name_to_id("bottom");
                support.reinit(cell,f);cell->face(f)->get_dof_indices(face_indices);
                std::vector<Tensor<1,dim>> traction(unit.size());std::vector<double> h(unit.size());
                support[intro.extractors.velocities].get_function_values(topo.topography_vector(),traction);
                support[intro.extractors.temperature].get_function_values(topo.topography_vector(),h);
                for(unsigned int i=0;i<face_indices.size();++i)
                  if(fe.face_system_to_component_index(i).first==intro.component_indices.temperature)
                    {
                      const unsigned int q=fe.face_system_to_component_index(i).second;const auto &p=support.quadrature_point(q);const auto n=support.normal_vector(q);
                      const double rho=2+.1*p[0]+.07*p[1]*p[dim-1],contrast=rho-(bottom ? topo.get_density_below():topo.get_density_above());
                      const double pressure=bottom ? means.pressure_at_bottom():means.pressure_at_top();
                      const double candidate=(-traction[q]*n-pressure)/(contrast*this->get_gravity_model().gravity_vector(p).norm());
                      out<<(bottom ? "bottom":"top")<<","<<p[0]<<","<<p[1]<<","<<p[dim-1]<<","<<n[0]<<","<<n[1]<<","<<n[dim-1]<<","<<rho<<","<<h[q]<<","<<candidate<<"\n";
                    }
              }
            // Independent fixed-state pressure-shift test of native CBF.
            // Refresh original state and both caches before returning.
            aspect::Adjoint::ScopedSimulatorState<dim> restore(sim);
            LA::BlockVector base(intro.index_sets.system_partitioning,this->get_mpi_communicator()),before(intro.index_sets.system_partitioning,this->get_mpi_communicator());
            base=this->get_solution();before=topo.topography_vector();
            auto shifted=base;
            const double step=1e-3,old_surface=means.pressure_at_top(),old_bottom=means.pressure_at_bottom();
            for(const auto i:shifted.block(1).locally_owned_elements())shifted.block(1)[i]+=step;
            auto &state=const_cast<LA::BlockVector&>(this->get_solution());state=shifted;
            TableHandler temporary;
            auto &mutable_means=const_cast<aspect::Postprocess::BoundaryPressures<dim>&>(means);
            auto &mutable_topo=const_cast<aspect::Postprocess::DynamicTopography<dim>&>(topo);
            mutable_means.execute(temporary);mutable_topo.execute(temporary);
            LA::BlockVector difference(intro.index_sets.system_partitioning,this->get_mpi_communicator());difference=topo.topography_vector();difference-=before;
            const double max_derivative=difference.block(intro.block_indices.temperature).linfty_norm()/step;
            const double mean_top_change=means.pressure_at_top()-old_surface,mean_bottom_change=means.pressure_at_bottom()-old_bottom;
            // Differentiate the existing composition H(N(x)), not an imagined
            // gauge-invariant H. Only argument copies are normalized.
            const auto composed=[&](const LA::BlockVector &input)
            {
              LA::BlockVector normalized(intro.index_sets.system_partitioning,intro.index_sets.system_relevant_partitioning,this->get_mpi_communicator());normalized=input;
              this->normalize_pressure(normalized);state=normalized;
              mutable_means.execute(temporary);mutable_topo.execute(temporary);
              LA::BlockVector result(intro.index_sets.system_partitioning,this->get_mpi_communicator());result=topo.topography_vector();return result;
            };
            auto composite_delta=composed(shifted);composite_delta-=composed(base);
            const double composite_gap=composite_delta.block(intro.block_indices.temperature).linfty_norm();
            AssertThrow(composite_gap<1e-11,ExcMessage("Native CBF composed with native pressure normalization failed constant-input-shift cancellation."));
            const bool omitted_normalization_killed=max_derivative>1e-5 && composite_gap/step<1e-8;
            state=base;mutable_means.execute(temporary);mutable_topo.execute(temporary);
            if(Utilities::MPI::this_mpi_process(this->get_mpi_communicator())==0)
              {
                std::ofstream check(this->get_output_directory()+"cbf-pressure-shift.json");check<<std::setprecision(17)
                  <<"{\"physical_pressure_step\":"<<step<<",\"surface_mean_change\":"<<mean_top_change<<",\"bottom_mean_change\":"<<mean_bottom_change<<",\"max_topography_pressure_shift_derivative\":"<<max_derivative<<",\"native_normalization_composition_h_gap\":"<<composite_gap<<",\"normalization_omission_mutation_killed\":"<<(omitted_normalization_killed ? "true":"false")<<"}\n";
              }
          }
        const auto p0=aspect::Postprocess::compute_density_geoid_transpose(*this,seed,1,1);
        const QGauss<dim> quadrature(this->introspection().polynomial_degree.temperature);
        FEValues<dim> fe(this->get_mapping(),this->get_fe(),quadrature,update_values|update_quadrature_points|update_JxW_values);
        dual=0;dual.compress(VectorOperation::insert);
        const types::global_dof_index zero_index=0;const double zero=0;dual.add(0,&zero_index,&zero);
        double p0_prediction=0;
        for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
          {
            fe.reinit(cell);const auto perturbation=space.sample(cell,fe.get_quadrature_points(),ghost);
            std::vector<double> samples(quadrature.size(),0);
            for(unsigned int q=0;q<quadrature.size();++q)
              {
                const auto &p=fe.quadrature_point(q);const auto spherical=aspect::Utilities::Coordinates::cartesian_to_spherical_coordinates(p);
                const double rho=2+.1*p[0]+.07*p[1]*p[dim-1];
                for(unsigned int l=2;l<=4;++l)for(unsigned int m=0;m<=l;++m)
                  {
                    const auto y=aspect::Utilities::real_spherical_harmonic(l,m,spherical[2],spherical[1]);
                    const unsigned int i=seed.coefficient_index(l,m);
                    const double kernel=4*numbers::PI*aspect::constants::big_g*std::pow(p.norm(),l)/(2*l+1);
                    independent.cosine(i)+=rho*kernel*y.first*fe.JxW(q);
                    independent.sine(i)+=rho*kernel*y.second*fe.JxW(q);
                    samples[q]+=kernel*(seed.cosine(i)*y.first+seed.sine(i)*y.second)*fe.JxW(q);
                  }
                p0_prediction+=p0[cell->active_cell_index()]*perturbation[q]*fe.JxW(q);
              }
            space.add_volume_samples(cell,fe.get_quadrature_points(),samples,dual);
          }
        dual.compress(VectorOperation::add);
        auto production_dual=space.vector();production_dual=0;production_dual.compress(VectorOperation::insert);production_dual.add(0,&zero_index,&zero);
        aspect::Adjoint::DensityGeoidOperator<dim>(sim).for_each_density_covector(seed,1,1,
          [&](const auto &cell,const auto &points,const auto &samples){space.add_volume_samples(cell,points,samples,production_dual);});
        production_dual.compress(VectorOperation::add);
        auto difference=production_dual;difference-=dual;
        const double production_coordinate_error=difference.l2_norm(),production_prediction=production_dual*direction;
        AssertThrow(production_coordinate_error<1e-12,ExcMessage("Density geoid production sample pullback differs from independent integration."));
        if(std::getenv("M3C_DENSITY_EXTENDED"))shell_checks::run<dim,ShellMaterial<dim>>(*this,sim,space);
        if(std::getenv("ASPECT_VOLUME_LOSS_AUDIT"))discrete_graph::audit_volume_loss<dim,ShellMaterial<dim>>(*this,sim,space,ghost);
        double coefficient_error=0;
        for(unsigned int i=0;i<seed.size();++i)
          {
            coefficient_error=std::max(coefficient_error,std::abs(Utilities::MPI::sum(independent.cosine(i),this->get_mpi_communicator())-native.cosine(i))/aspect::constants::big_g);
            coefficient_error=std::max(coefficient_error,std::abs(Utilities::MPI::sum(independent.sine(i),this->get_mpi_communicator())-native.sine(i))/aspect::constants::big_g);
          }
        const auto functional=[&](double epsilon)
        {
          ShellMaterial<dim>::epsilon=epsilon;
          const auto c=aspect::Postprocess::compute_density_geoid_harmonics(*this,2,4,1,1);
          double value=0;for(unsigned int i=0;i<c.size();++i)value+=seed.cosine(i)*c.cosine(i)+seed.sine(i)*c.sine(i);return value;
        };
        const double fd=(functional(1e-4)-functional(-1e-4))/2e-4,prediction=dual*direction;
        p0_prediction=Utilities::MPI::sum(p0_prediction,this->get_mpi_communicator());
        AssertThrow(coefficient_error<1e-11 && std::abs(fd-prediction)<1e-8,ExcMessage("Native shell density geoid/Q1 pullback audit failed."));
        std::ofstream nodes(this->get_output_directory()+"density-dual-rank"+std::to_string(Utilities::MPI::this_mpi_process(this->get_mpi_communicator()))+".csv");
        nodes<<std::setprecision(17)<<"x,y,z,dual\n";
        for(const auto i:space.owned())
          {const auto &p=points.at(i);nodes<<p[0]<<","<<p[1]<<","<<p[dim-1]<<","<<dual[i]<<"\n";}
        if(Utilities::MPI::this_mpi_process(this->get_mpi_communicator())==0)
          {
            std::ofstream out(this->get_output_directory()+"density-audit.json");out<<std::setprecision(17)
              <<"{\"production_q1_prediction\":"<<production_prediction<<",\"production_coordinate_error\":"<<production_coordinate_error<<",\"primal_accepted\":"<<(primal_accepted ? "true":"false")<<",\"pre_normalization_true_residual\":"<<pre_true<<",\"scaled_pressure_shift\":"<<pressure_shift<<",\"normalization_residual_identity_error\":"<<shift_identity_error<<",\"constant_pressure_right_action\":"<<right_norm<<",\"constant_pressure_left_action\":"<<left_norm<<",\"constant_left_rhs_pairing\":"<<compatibility<<",\"solver_estimate\":"<<ShellMaterial<dim>::solver_estimate<<",\"solver_tolerance\":"<<ShellMaterial<dim>::solver_tolerance<<",\"true_residual\":"<<true_residual<<",\"coefficient_error_over_G\":"<<coefficient_error<<",\"fd\":"<<fd<<",\"q1_prediction\":"<<prediction<<",\"p0_reuse_prediction\":"<<p0_prediction<<",\"p0_reuse_gap\":"<<std::abs(p0_prediction-fd)<<"}\n";
          }
        return {"Shell density geoid audit",primal_accepted ? "density map passed; primal gate passed":"density map passed; PRIMAL GATE REJECTED"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(DensityAudit,"conservative shell density audit","Test-only fixed-state native density geoid audit; does not open production geoid adjoints.")
}
