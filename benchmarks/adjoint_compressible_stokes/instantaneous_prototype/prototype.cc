/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include "native_cbf_vjp.h"
#include "../adjoint_consistency/normalization_audit.h"
#include <aspect/material_model/simple.h>
#include <aspect/adjoint/operators/conservative_cbf_controls.h>
#include <aspect/adjoint/operators/density_geoid_operator.h>
#include <aspect/postprocess/geoid.h>
#include <aspect/postprocess/boundary_densities.h>
#include <aspect/adjoint/core/simulator_state.h>
#include <aspect/simulator/solver/stokes_block.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/lapack_full_matrix.h>
#include <fstream>
#include <iomanip>
#include <cstdlib>

namespace
{
  using namespace dealii;
  namespace LA=aspect::LinearAlgebra;
  double number(const char *name,double fallback=0){const auto p=std::getenv(name);return p ? std::stod(p):fallback;}
  std::string option(const char *name,const std::string &fallback){const auto p=std::getenv(name);return p ? p:fallback;}
  template<int dim> double rho_basis(const Point<dim> &p,unsigned int k)
  {return k==0 ? std::sin(2.3*p[0])*std::cos(3*p[dim-1])+.2*p[0]*p[1]:std::cos(2.1*p[1])*std::sin(2.7*p[dim-1])+.1*p[0]*p[dim-1];}
  template<int dim> double eta_basis(const Point<dim> &p){return .6*std::sin(3*p[0]+2*p[1])+.3*std::cos(4*p[dim-1]);}

  template<int dim> class Controlled : public aspect::MaterialModel::Simple<dim>
  {
    public:
      inline static std::unique_ptr<LA::BlockVector> before_normalization;
      inline static std::unique_ptr<LA::BlockVector> initial_denormalized;
      inline static double estimated=0,tolerance=0;
      std::unique_ptr<aspect::Adjoint::Q1DensityControl<dim>> density;
      LA::Vector d1,d2,g1,g2;
      double epsilon=number("PROTOTYPE_EPSILON"),m1=number("PROTOTYPE_M1"),m2=number("PROTOTYPE_M2");
      std::string kind=option("PROTOTYPE_CONTROL","rho");
      bool is_compressible() const override{return true;}
      void initialize() override
      {
        aspect::MaterialModel::Simple<dim>::initialize();deal_II_exceptions::suppress_stacktrace_in_exceptions();
        this->get_signals().post_set_initial_state.connect([this](const aspect::SimulatorAccess<dim> &)
        {
          density=std::make_unique<aspect::Adjoint::Q1DensityControl<dim>>(this->get_simulator());d1=density->vector();d2=density->vector();
          const auto points=DoFTools::map_dofs_to_support_points(this->get_mapping(),density->dof_handler());
          for(const auto i:density->owned()){d1[i]=rho_basis(points.at(i),0);d2[i]=rho_basis(points.at(i),1);}
          d1.compress(VectorOperation::insert);d2.compress(VectorOperation::insert);g1=density->ghosted(d1);g2=density->ghosted(d2);
          if(number("PROTOTYPE_INITIAL_PRESSURE")!=0)
            {LA::BlockVector initial(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());initial=this->get_solution();initial.block(1).add(number("PROTOTYPE_INITIAL_PRESSURE"));const_cast<LA::BlockVector&>(this->get_solution())=initial;const_cast<LA::BlockVector&>(this->get_old_solution())=initial;}
          initial_denormalized=std::make_unique<LA::BlockVector>(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());*initial_denormalized=this->get_old_solution();
          // This fixture prescribes identically zero adiabatic pressure before
          // native initialization normalization. Assert that restricted contract.
          for(const auto i:initial_denormalized->block(1).locally_owned_elements())AssertThrow(std::abs(initial_denormalized->block(1)[i]-this->get_parameters().surface_pressure-number("PROTOTYPE_INITIAL_PRESSURE"))<1e-12,ExcMessage("Initial pressure representative fixture changed."));
          this->denormalize_pressure(this->get_parameters().surface_pressure,*initial_denormalized);
        });
        this->get_signals().post_stokes_solver.connect([](const aspect::SimulatorAccess<dim> &access,unsigned int,unsigned int,const SolverControl &cheap,const SolverControl &expensive)
        {const auto &accepted=expensive.last_check()==SolverControl::success ? expensive:cheap;estimated=accepted.last_value();tolerance=accepted.tolerance();before_normalization=std::make_unique<LA::BlockVector>(access.introspection().index_sets.system_partitioning,access.get_mpi_communicator());*before_normalization=access.get_solution();});
      }
      void evaluate(const aspect::MaterialModel::MaterialModelInputs<dim> &in,aspect::MaterialModel::MaterialModelOutputs<dim> &out) const override
      {
        aspect::MaterialModel::Simple<dim>::evaluate(in,out);
        for(unsigned int q=0;q<in.n_evaluation_points();++q)
          {
            auto cell=in.current_cell;
            double r1=0,r2=0;
            if(density)
              {
                // Native boundary-densities does not supply current_cell.
                // The physical control field must still be sampled there.
                if(cell.state()!=IteratorState::valid)cell=GridTools::find_active_cell_around_point(this->get_mapping(),density->dof_handler(),in.position[q]).first;
                r1=density->sample(cell,{in.position[q]},g1)[0];r2=density->sample(cell,{in.position[q]},g2)[0];
              }
            const auto &p=in.position[q];const double base=1+.1*p[dim-1]*p[dim-1];
            const double e=cell.state()==IteratorState::valid ? eta_basis(cell->center()):0;
            out.densities[q]=2+.1*p[0]+.07*p[1]*p[dim-1]+m1*r1+m2*r2+((kind=="rho" || kind=="mixed") ? epsilon*r1:0);
            out.viscosities[q]=kind=="log eta" ? base*std::exp(epsilon*e):base+((kind=="eta" || kind=="mixed") ? epsilon*e:0);
            out.compressibilities[q]=0;
            AssertThrow(out.viscosities[q]>0 && out.densities[q]>0,ExcMessage("Prototype physical controls left the positive envelope."));
          }
      }
  };
  ASPECT_REGISTER_MATERIAL_MODEL(Controlled,"instantaneous compressible controls","Prototype physical P0 viscosity and continuous Q1 density; frozen Stokes-state dependencies.")

  template<int dim> class Prototype : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    using Path=aspect::Adjoint::ConservativeCBFResult<dim>;
    struct Observation{double value=0;LA::BlockVector state;std::vector<Path> paths;};
    public:
      std::list<std::string> required_other_postprocessors() const override{return {"dynamic topography","geoid"};}
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        AssertThrow(dim==3 && Utilities::MPI::n_mpi_processes(this->get_mpi_communicator())==1,ExcMessage("First instantaneous prototype is a serial 3D shell."));
        auto &sim=const_cast<aspect::Simulator<dim>&>(this->get_simulator());auto &material=const_cast<Controlled<dim>&>(dynamic_cast<const Controlled<dim>&>(this->get_material_model()));
        AssertThrow(typeid(this->get_material_model())==typeid(Controlled<dim>),ExcMessage("Native shell prototype requires its continuous analytic+CG1 total-density model."));
        if(option("PROTOTYPE_PHASE","reduced")=="fixed"){fixed_checks(sim,material);return {"Native compressible VJP","fixed-state checks passed"};}
        auto observation=observe(true);
        double trace_range=0;for(const auto &path:observation.paths)trace_range=std::max(trace_range,path.maximum_total_density_trace_range);
        std::ofstream trace(this->get_output_directory()+"density-traces.json");trace<<std::setprecision(17)<<"{\"maximum_total_density_trace_range\":"<<trace_range<<",\"relative_roundoff_bound\":"<<4096*std::numeric_limits<double>::epsilon()<<"}\n";
        discrete_graph::NativePressureNormalization<dim> normalization(sim);auto rhs=normalization.vjp(observation.state);
        const auto view=aspect::Adjoint::StokesAdjointSolver<dim>(sim).assembled_linearization();
        // Scope: homogeneous no-slip; every constrained line is Dirichlet.
        for(const auto &line:view.constraints.get_lines())AssertThrow(line.entries.empty() && line.inhomogeneity==0,ExcMessage("Prototype solve currently requires homogeneous Dirichlet constraints."));
        view.constraints.set_zero(rhs);rhs.block(1)*=view.pressure_scaling;
        auto mean=aspect::Adjoint::StokesAdjointSolver<dim>(sim).pressure_mean_functional();
        const bool weighted=option("PROTOTYPE_REPRESENTATIVE","weighted mass")=="weighted mass";
        double mass_sum=1;
        if(weighted)
          {
            auto one=mean;one=0;one.block(1)=1;mean=0;
            this->get_system_preconditioner_matrix().block(1,1).vmult(mean.block(1),one.block(1));
            mass_sum=mean.block(1)*one.block(1);mean/=mass_sum;
          }
        const auto adjoint=transpose(view,rhs,mean);
        aspect::Adjoint::ConservativeCBFControls<dim> controls(sim);
        const auto gradient=controls.evaluate(adjoint,observation.paths);
        double eta=0,log_eta=0;
        for(const auto &cell:this->get_triangulation().active_cell_iterators())if(cell->is_locally_owned())
          {const auto i=cell->active_cell_index();eta+=gradient.additive_viscosity_dual[i]*eta_basis(cell->center());log_eta+=gradient.log_viscosity_dual[i]*eta_basis(cell->center());}
        double representative_eta=0,representative_log_eta=0,representative_defect=0;
        if(weighted)
          {
            auto delta=*material.before_normalization;delta-=*material.initial_denormalized;representative_defect=mean*delta/view.pressure_scaling;
            const auto &intro=this->introspection();FEValues<dim> values(this->get_mapping(),this->get_fe(),intro.quadratures.velocities,update_values|update_gradients|update_quadrature_points|update_JxW_values);
            std::vector<double> pressure(values.n_quadrature_points);
            for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
              {
                values.reinit(cell);values[intro.extractors.pressure].get_function_values(delta,pressure);
                aspect::MaterialModel::MaterialModelInputs<dim> in(values,cell,intro,this->get_current_linearization_point());aspect::MaterialModel::MaterialModelOutputs<dim> out(values.n_quadrature_points,intro.n_compositional_fields);this->get_material_model().evaluate(in,out);
                for(unsigned int q=0;q<values.n_quadrature_points;++q)
                  {const double term=gauge_multiplier*view.pressure_scaling*pressure[q]*values.JxW(q)*eta_basis(cell->center())/(mass_sum*out.viscosities[q]*out.viscosities[q]);representative_eta+=term;representative_log_eta+=out.viscosities[q]*term;}
              }
            eta+=representative_eta;log_eta+=representative_log_eta;
          }
        const double rho1=gradient.q1_density_dual*material.d1,rho2=gradient.q1_density_dual*material.d2;
        const auto residual=[&](const LA::BlockVector &physical)
        {auto full=physical;full.block(1)/=view.pressure_scaling;view.constraints.set_zero(full);LA::BlockVector x(view.partitioning,this->get_mpi_communicator()),r(view.partitioning,this->get_mpi_communicator());x.block(0)=full.block(0);x.block(1)=full.block(1);aspect::internal::StokesBlock(view.matrix).vmult(r,x);for(unsigned int b=0;b<2;++b)r.block(b)-=view.right_hand_side.block(b);return r.l2_norm();};
        std::ofstream out(this->get_output_directory()+"prototype.json");out<<std::setprecision(17)<<"{\"objective\":"<<observation.value<<",\"eta\":"<<eta<<",\"log_eta\":"<<log_eta<<",\"rho\":"<<rho1<<",\"rho2\":"<<rho2<<",\"mixed\":"<<eta+rho1<<",\"primal_estimated\":"<<material.estimated<<",\"primal_tolerance\":"<<material.tolerance<<",\"primal_pre_true\":"<<residual(*material.before_normalization)<<",\"primal_post_true\":"<<residual(this->get_solution())<<",\"transpose_augmented_true\":"<<augmented_residual<<",\"transpose_raw_true\":"<<raw_residual<<",\"rhs_compatibility\":"<<compatibility<<",\"gauge_multiplier\":"<<gauge_multiplier<<"}\n";
        std::ofstream rep(this->get_output_directory()+"representative.json");rep<<std::setprecision(17)<<"{\"weighted_mass\":"<<(weighted ? "true":"false")<<",\"eta_correction\":"<<representative_eta<<",\"log_eta_correction\":"<<representative_log_eta<<",\"forward_representative_defect\":"<<representative_defect<<"}\n";
        return {"Instantaneous compressible prototype","native CBF objective and full physical gradient"};
      }
    private:
      mutable double augmented_residual=0,raw_residual=0,compatibility=0,gauge_multiplier=0;
      LA::BlockVector owned() const{return LA::BlockVector(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());}
      void begin_add(LA::BlockVector &v) const{v=0;v.compress(VectorOperation::insert);const types::global_dof_index i=0;const double z=0;for(unsigned int b=0;b<v.n_blocks();++b)v.block(b).add(0,&i,&z);}
      void refresh() const
      {
        TableHandler temporary;
        const_cast<aspect::Postprocess::BoundaryPressures<dim>&>(this->get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::BoundaryPressures<dim>>()).execute(temporary);
        const_cast<aspect::Postprocess::DynamicTopography<dim>&>(this->get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::DynamicTopography<dim>>()).execute(temporary);
        const_cast<aspect::Postprocess::BoundaryDensities<dim>&>(this->get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::BoundaryDensities<dim>>()).execute(temporary);
        const_cast<aspect::Postprocess::Geoid<dim>&>(this->get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::Geoid<dim>>()).execute(temporary);
      }
      Observation observe(bool derivatives,bool omit_compressible=false,bool omit_denominator=false) const
      {
        if(option("PROTOTYPE_OBJECTIVE","").find("geoid")!=std::string::npos)return geoid(derivatives,omit_compressible,omit_denominator);
        Observation result;result.state=owned();result.state=0;
        const auto &intro=this->introspection();const auto &fe=this->get_fe();
        const auto &native=this->get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::DynamicTopography<dim>>();
        const auto mode=option("PROTOTYPE_OBJECTIVE","mixed topography");
        QGauss<dim-1> quadrature(3);FEFaceValues<dim> face(this->get_mapping(),fe,quadrature,update_values|update_quadrature_points|update_JxW_values);
        std::vector<double> h(quadrature.size());
        for(const bool bottom:{false,true})
          {
            const double weight=mode=="surface topography" ? (bottom ? 0:1):mode=="CMB topography" ? (bottom ? 1:0):(bottom ? 1.2:.7);
            auto seed=owned();begin_add(seed);
            const auto boundary=this->get_geometry_model().translate_symbolic_boundary_name_to_id(bottom ? "bottom":"top");
            for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())for(const auto f:cell->face_indices())if(cell->at_boundary(f) && cell->face(f)->boundary_id()==boundary)
              {
                face.reinit(cell,f);face[intro.extractors.temperature].get_function_values(native.topography_vector(),h);Vector<double> local(fe.dofs_per_cell);
                for(unsigned int q=0;q<quadrature.size();++q)
                  {
                    const auto &p=face.quadrature_point(q);const double target=bottom ? -.03+.07*std::cos(2*numbers::PI*p[0]):.05+.1*std::sin(2*numbers::PI*p[0]);
                    const double error=h[q]-target;result.value+=.5*weight*error*error*face.JxW(q);
                    for(unsigned int i=0;i<fe.dofs_per_cell;++i)local[i]+=weight*error*face[intro.extractors.temperature].value(i,q)*face.JxW(q);
                  }
                cell->distribute_local_to_global(local,seed);
              }
            seed.compress(VectorOperation::add);
            if(derivatives)
              {
                aspect::Adjoint::NativeCBFPrototype<dim> cbf(this->get_simulator());auto path=cbf.apply(seed,bottom ? aspect::Postprocess::DynamicTopographyBoundary::cmb:aspect::Postprocess::DynamicTopographyBoundary::surface,omit_compressible);
                if(omit_denominator)for(auto &samples:path.material)std::fill(samples.support_density.begin(),samples.support_density.end(),0);
                result.state+=path.physical_state_dual;result.paths.push_back(std::move(path));
              }
          }
        return result;
      }
      Observation geoid(bool derivatives,bool omit_compressible,bool omit_denominator) const
      {
        using namespace aspect::Postprocess;
        Observation result;result.state=owned();result.state=0;
        const auto mode=option("PROTOTYPE_OBJECTIVE","full geoid");
        const bool surface=mode!="CMB geoid" && mode!="volume geoid",cmb=mode!="surface geoid" && mode!="volume geoid";
        const auto &intro=this->introspection();const auto &fe=this->get_fe();
        const auto &h=this->get_postprocess_manager().template get_matching_active_plugin<DynamicTopography<dim>>().topography_vector();
        const auto &density=this->get_postprocess_manager().template get_matching_active_plugin<BoundaryDensities<dim>>();
        const double contrasts[2]={density.density_at_top()-1,3-density.density_at_bottom()};
        auto total=compute_density_geoid_harmonics(*this,2,4,1,1);
        std::vector<SphericalHarmonicCoefficients> boundary;
        boundary.push_back(compute_surface_topography_geoid_harmonics(*this,h,2,4,1,1,contrasts[0]));
        boundary.push_back(compute_cmb_topography_geoid_harmonics(*this,h,2,4,1,.5,1,contrasts[1]));
        for(unsigned int i=0;i<total.size();++i){if(surface){total.cosine(i)+=boundary[0].cosine(i);total.sine(i)+=boundary[0].sine(i);}if(cmb){total.cosine(i)+=boundary[1].cosine(i);total.sine(i)+=boundary[1].sine(i);}}
        // The native postprocessor is an independent forward reference; its
        // PRM contribution switches must match this objective.
        const auto &reference=this->get_postprocess_manager().template get_matching_active_plugin<Geoid<dim>>();
        for(const Point<dim> p:{Point<dim>(1,.2,.3),Point<dim>(.1,.8,-.4)})
          {const auto spherical=aspect::Utilities::Coordinates::cartesian_to_spherical_coordinates(p);AssertThrow(std::abs(reference.evaluate(p)-total.evaluate(spherical[2],spherical[1]))<1e-18,ExcMessage("Native full-geoid replay failed."));}
        SphericalHarmonicCoefficients target(2,4),seed(2,4);
        const auto target_file=option("PROTOTYPE_TARGET_COEFFICIENTS","");std::ifstream truth(target_file);
        if(!target_file.empty())AssertThrow(truth.good(),ExcMessage("Cannot read geoid synthetic observations."));
        std::ofstream coefficients(this->get_output_directory()+"coefficients.txt");coefficients<<std::setprecision(17);
        for(unsigned int l=2;l<=4;++l)for(unsigned int m=0;m<=l;++m)
          {
            const auto i=total.coefficient_index(l,m);target.cosine(i)=.03*aspect::constants::big_g*std::cos(i+1);target.sine(i)=m ? .02*aspect::constants::big_g*std::sin(i+1):0;
            if(!target_file.empty()){truth>>target.cosine(i)>>target.sine(i);AssertThrow(!truth.fail(),ExcMessage("Truncated geoid observations."));}
            coefficients<<total.cosine(i)<<' '<<total.sine(i)<<'\n';
            const double c=(total.cosine(i)-target.cosine(i))/aspect::constants::big_g,s=(total.sine(i)-target.sine(i))/aspect::constants::big_g;
            result.value+=.5*(c*c+s*s);seed.cosine(i)=c/aspect::constants::big_g;seed.sine(i)=s/aspect::constants::big_g;
          }
        if(!derivatives)return result;
        Path direct;
        aspect::Adjoint::DensityGeoidOperator<dim> volume(this->get_simulator());
        volume.for_each_density_covector(seed,1,1,[&](const auto &cell,const auto &points,const auto &dual)
          {aspect::Adjoint::CBFMaterialCovectors<dim> sample;sample.cell=cell;sample.volume_points=points;sample.volume_density=dual;sample.viscosity.resize(points.size(),0);direct.material.push_back(std::move(sample));});
        for(unsigned int b=0;b<2;++b)if(b ? cmb:surface)
          {
            auto hseed=b ? compute_cmb_topography_geoid_transpose(seed,1,.5,1,contrasts[b]):compute_surface_topography_geoid_transpose(seed,1,1,contrasts[b]);
            auto nodal=owned();begin_add(nodal);double contrast_dual=0;
            for(unsigned int i=0;i<seed.size();++i)contrast_dual+=(seed.cosine(i)*boundary[b].cosine(i)+seed.sine(i)*boundary[b].sine(i))/contrasts[b];
            const auto id=this->get_geometry_model().translate_symbolic_boundary_name_to_id(b ? "bottom":"top");
            QGauss<dim-1> quadrature(intro.polynomial_degree.temperature);
            FEFaceValues<dim> face(this->get_mapping(),fe,quadrature,update_values|update_quadrature_points|update_JxW_values);
            FEFaceValues<dim> average(this->get_mapping(),fe,intro.face_quadratures.temperature,update_quadrature_points|update_JxW_values);
            double area=0;
            for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())for(const auto f:cell->face_indices())if(cell->at_boundary(f) && cell->face(f)->boundary_id()==id)
              {
                face.reinit(cell,f);average.reinit(cell,f);Vector<double> local(fe.dofs_per_cell);
                for(unsigned int q=0;q<quadrature.size();++q){const auto spherical=aspect::Utilities::Coordinates::cartesian_to_spherical_coordinates(face.quadrature_point(q));const double value=hseed.evaluate(spherical[2],spherical[1]);for(unsigned int i=0;i<fe.dofs_per_cell;++i)local[i]+=value*face[intro.extractors.temperature].value(i,q)*face.JxW(q);}
                cell->distribute_local_to_global(local,nodal);for(unsigned int q=0;q<average.n_quadrature_points;++q)area+=average.JxW(q);
              }
            nodal.compress(VectorOperation::add);area=Utilities::MPI::sum(area,this->get_mpi_communicator());
            aspect::Adjoint::NativeCBFPrototype<dim> cbf(this->get_simulator());auto path=cbf.apply(nodal,b ? DynamicTopographyBoundary::cmb:DynamicTopographyBoundary::surface,omit_compressible);
            if(omit_denominator)for(auto &sample:path.material)std::fill(sample.support_density.begin(),sample.support_density.end(),0);
            result.state+=path.physical_state_dual;result.paths.push_back(std::move(path));
            // Native geoid contrasts use the native face-average material
            // density, a distinct path from the CBF nodal denominator.
            for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())for(const auto f:cell->face_indices())if(cell->at_boundary(f) && cell->face(f)->boundary_id()==id)
              {average.reinit(cell,f);aspect::Adjoint::CBFMaterialCovectors<dim> sample;sample.cell=cell;sample.support_points=average.get_quadrature_points();for(unsigned int q=0;q<average.n_quadrature_points;++q)sample.support_density.push_back((b ? -1:1)*contrast_dual*average.JxW(q)/area);direct.material.push_back(std::move(sample));}
          }
        result.paths.push_back(std::move(direct));return result;
      }
      LA::BlockVector direction(bool pressure,bool constant=false) const
      {
        auto result=owned();result=0;const auto &intro=this->introspection();const auto &fe=this->get_fe();std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
        for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
          {cell->get_dof_indices(indices);for(unsigned int i=0;i<indices.size();++i)
              {const auto component=fe.system_to_component_index(i).first;const auto p=this->get_mapping().transform_unit_to_real_cell(cell,fe.get_unit_support_points()[i]);if(pressure && component==intro.component_indices.pressure)result(indices[i])=constant ? 1:.3+.2*p[0]-.1*std::sin(2*p[dim-1]);if(!pressure && intro.component_masks.velocities[component])result(indices[i])=(component+1)*std::sin(2*p[0]+p[1])*std::cos(3*p[dim-1])*(p.norm()-.5)*(1-p.norm());}}
        result.compress(VectorOperation::insert);this->get_current_constraints().distribute(result);return result;
      }
      void fixed_checks(aspect::Simulator<dim> &sim,Controlled<dim> &material) const
      {
        aspect::Adjoint::ScopedSimulatorState<dim> restore(sim);auto &state=const_cast<LA::BlockVector&>(this->get_solution());auto original=owned();original=this->get_solution();auto base=original;auto velocity=direction(false);base+=velocity;state=base;refresh();
        const auto observation=observe(true);auto zero=owned();zero=0;aspect::Adjoint::ConservativeCBFControls<dim> controls(sim);const auto gradient=controls.evaluate(zero,observation.paths);
        const auto contract_eta=[&](const auto &g,bool logarithmic){double value=0;for(const auto &cell:this->get_triangulation().active_cell_iterators())if(cell->is_locally_owned())value+=(logarithmic ? g.log_viscosity_dual[cell->active_cell_index()]:g.additive_viscosity_dual[cell->active_cell_index()])*eta_basis(cell->center());return value;};
        const auto pressure=direction(true),constant=direction(true,true);
        std::vector<double> predicted={observation.state*velocity,observation.state*pressure,observation.state*constant,contract_eta(gradient,false),contract_eta(gradient,true),gradient.q1_density_dual*material.d1};
        std::vector<double> finite;
        const auto old_kind=material.kind;const double old_epsilon=material.epsilon;
        for(unsigned int k=0;k<6;++k)
          {
            const auto evaluate=[&](double epsilon)
            {
              auto changed=base;
              if(k<3){auto delta=k==0 ? velocity:k==1 ? pressure:constant;delta*=epsilon;changed+=delta;}
              else {material.kind=k==3 ? "eta":k==4 ? "log eta":"rho";material.epsilon=epsilon;}
              state=changed;refresh();return observe(false).value;
            };
            const double step=4e-5,fd=(evaluate(step)-evaluate(-step))/(2*step);finite.push_back(fd);
            AssertThrow(std::abs(fd-predicted[k])<1e-7*(1+std::abs(predicted[k])),ExcMessage("Full native CBF fixed-state finite-difference VJP failed at path "+std::to_string(k)));
            material.kind=old_kind;material.epsilon=old_epsilon;state=base;refresh();
          }
        const auto wrong=observe(true,true),missing=observe(true,false,true);
        const auto wrong_gradient=controls.evaluate(zero,wrong.paths),missing_gradient=controls.evaluate(zero,missing.paths);
        const double chi_state_gap=std::abs(wrong.state*velocity-finite[0]),chi_eta_gap=std::abs(contract_eta(wrong_gradient,false)-finite[3]),denominator_gap=std::abs(missing_gradient.q1_density_dual*material.d1-finite[5]);
        AssertThrow(chi_state_gap>1e-8 && chi_eta_gap>1e-8 && denominator_gap>1e-8,ExcMessage("A native CBF derivative omission mutation survived."));
        discrete_graph::NativePressureNormalization<dim> normalization(sim);const auto normalized_seed=normalization.vjp(observation.state);
        AssertThrow(std::abs(normalized_seed*constant)<1e-9,ExcMessage("Native normalization transpose failed in full CBF VJP."));
        std::ofstream out(this->get_output_directory()+"fixed-vjp.json");out<<std::setprecision(17)<<"{\"predictions\":[";for(unsigned int i=0;i<predicted.size();++i)out<<(i ? ",":"")<<predicted[i];out<<"],\"finite_differences\":[";for(unsigned int i=0;i<finite.size();++i)out<<(i ? ",":"")<<finite[i];out<<"],\"chi_state_mutation_gap\":"<<chi_state_gap<<",\"chi_eta_mutation_gap\":"<<chi_eta_gap<<",\"denominator_mutation_gap\":"<<denominator_gap<<",\"actual_primal_state_used\":false,\"checks_passed\":true}\n";
        material.kind=old_kind;material.epsilon=old_epsilon;state=original;refresh();
      }
      LA::BlockVector transpose(const aspect::Adjoint::AssembledStokesLinearization &view,const LA::BlockVector &rhs,const LA::BlockVector &mean) const
      {
        const auto nv=view.matrix.block(0,0).m(),np=view.matrix.block(1,1).m();std::vector<types::global_dof_index> free;
        for(types::global_dof_index i=0;i<nv+np;++i)if(!view.constraints.is_constrained(i))free.push_back(i);
        const unsigned int n=free.size();AssertThrow(n<=3500,ExcMessage("Serial prototype dense transpose size exceeds memory guard; use coarse shell."));
        LAPACKFullMatrix<double> border(n+1);Vector<double> right(n+1),solution(n+1),null(n+1),check(n+1);
        for(unsigned int i=0;i<n;++i)
          {const unsigned int b=free[i]>=nv;const auto row=free[i]-(b ? nv:0);right[i]=rhs.block(b)[row];border(i,n)=mean.block(b)[row];border(n,i)=b ? 1/std::sqrt(static_cast<double>(np)):0;for(unsigned int j=0;j<n;++j){const unsigned int c=free[j]>=nv;border(i,j)=view.matrix.block(c,b).el(free[j]-(c ? nv:0),row);}}
        auto original=border;border.compute_lu_factorization();solution=right;border.solve(solution);null[n]=1;border.solve(null,true);
        original.vmult(check,solution);check-=right;augmented_residual=check.l2_norm();gauge_multiplier=solution[n];compatibility=0;double squared=0;
        for(unsigned int i=0;i<n;++i){compatibility+=null[i]*right[i];const double r=check[i]-original(i,n)*solution[n];squared+=r*r;}raw_residual=std::sqrt(squared);
        AssertThrow(augmented_residual<1e-9*(1+right.l2_norm()),ExcMessage("Prototype true augmented transpose residual failed."));
        auto result=owned();result=0;for(unsigned int i=0;i<n;++i)result(free[i])=solution[i];view.constraints.distribute(result);return result;
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(Prototype,"instantaneous compressible prototype","Serial native-CBF instantaneous compressible adjoint prototype with explicit diagnostics.")
  template<int dim> void connect(aspect::SimulatorSignals<dim> &signals)
  {signals.modify_pressure_scaling.connect([](double original,double,double){return number("PROTOTYPE_PRESSURE_SCALE",original);});}
  ASPECT_REGISTER_SIGNALS_CONNECTOR(connect<2>,connect<3>)
}
