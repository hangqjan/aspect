/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include "native_cbf_vjp.h"
#include <aspect/adjoint/operators/pressure_normalization.h>
#include <aspect/material_model/simple.h>
#include <aspect/adjoint/operators/conservative_cbf_controls.h>
#include <aspect/adjoint/operators/density_geoid_operator.h>
#include <aspect/adjoint/operators/conventional_geoid_operator.h>
#include <aspect/postprocess/geoid.h>
#include <aspect/postprocess/boundary_densities.h>
#include <aspect/adjoint/core/simulator_state.h>
#include <aspect/adjoint/core/instantaneous_stokes_workflow.h>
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
  template<int dim> double eta_basis(const Point<dim> &p,unsigned int index=numbers::invalid_unsigned_int)
  {
    const auto path=option("PROTOTYPE_P0_DIRECTION_FILE","");
    if(path.empty())return .6*std::sin(3*p[0]+2*p[1])+.3*std::cos(4*p[dim-1]);
    static const std::map<unsigned int,double> direction=[&]()
    {
      std::ifstream input(path);AssertThrow(input.good(),ExcMessage("Cannot read P0 direction fixture."));
      std::map<unsigned int,double> result;unsigned int i;double v;
      while(input>>i>>v){AssertThrow(std::isfinite(v) && result.emplace(i,v).second,ExcMessage("Invalid P0 direction fixture."));}
      AssertThrow(input.eof(),ExcMessage("Malformed P0 direction fixture."));return result;
    }();
    AssertThrow(direction.count(index),ExcMessage("P0 direction fixture misses an active cell."));return direction.at(index);
  }

  template<int dim> class Controlled : public aspect::MaterialModel::Simple<dim>
  {
    public:
      std::unique_ptr<aspect::Adjoint::InstantaneousStokesStateCapture<dim>> capture;
      std::unique_ptr<aspect::Adjoint::Q1DensityControl<dim>> density;
      LA::Vector d1,d2,g1,g2;
      double epsilon=number("PROTOTYPE_EPSILON"),m1=number("PROTOTYPE_M1"),m2=number("PROTOTYPE_M2");
      std::string kind=option("PROTOTYPE_CONTROL","rho");
      bool is_compressible() const override{return true;}
      void initialize() override
      {
        aspect::MaterialModel::Simple<dim>::initialize();deal_II_exceptions::suppress_stacktrace_in_exceptions();
        capture=std::make_unique<aspect::Adjoint::InstantaneousStokesStateCapture<dim>>(const_cast<aspect::Simulator<dim>&>(this->get_simulator()));
        this->get_signals().post_set_initial_state.connect([this](const aspect::SimulatorAccess<dim> &)
        {
          density=std::make_unique<aspect::Adjoint::Q1DensityControl<dim>>(this->get_simulator());d1=density->vector();d2=density->vector();
          const auto points=DoFTools::map_dofs_to_support_points(this->get_mapping(),density->dof_handler());
          for(const auto i:density->owned()){d1[i]=rho_basis(points.at(i),0);d2[i]=rho_basis(points.at(i),1);}
          d1.compress(VectorOperation::insert);d2.compress(VectorOperation::insert);g1=density->ghosted(d1);g2=density->ghosted(d2);
          if(number("PROTOTYPE_INITIAL_PRESSURE")!=0)
            {LA::BlockVector initial(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());initial=this->get_solution();initial.block(1).add(number("PROTOTYPE_INITIAL_PRESSURE"));const_cast<LA::BlockVector&>(this->get_solution())=initial;const_cast<LA::BlockVector&>(this->get_old_solution())=initial;}
          LA::BlockVector initial_denormalized(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());initial_denormalized=this->get_old_solution();
          // This fixture prescribes identically zero adiabatic pressure before
          // native initialization normalization. Assert that restricted contract.
          for(const auto i:initial_denormalized.block(1).locally_owned_elements())AssertThrow(std::abs(initial_denormalized.block(1)[i]-this->get_parameters().surface_pressure-number("PROTOTYPE_INITIAL_PRESSURE"))<1e-12,ExcMessage("Initial pressure representative fixture changed."));
          this->denormalize_pressure(this->get_parameters().surface_pressure,initial_denormalized);
          capture->arm(initial_denormalized);
        });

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
            const double e=cell.state()==IteratorState::valid ? eta_basis(cell->center(),cell->active_cell_index()):0;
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
        if(option("PROTOTYPE_PHASE","reduced")=="capture audit")
          {prepared_capture_checks(sim,*material.capture);return {"Prepared state","native capture and state matching checks passed"};}
        if(option("PROTOTYPE_PHASE","reduced")=="representative fixed")
          {representative_fixed_checks(sim);return {"Weighted representative","fixed-state material VJP audit"};}
        if(option("PROTOTYPE_PHASE","reduced")=="fixed"){fixed_checks(sim,material);return {"Native compressible VJP","fixed-state checks passed"};}
        auto observation=observe(true);
        double trace_range=0;for(const auto &path:observation.paths)trace_range=std::max(trace_range,path.maximum_total_density_trace_range);
        std::ofstream trace(this->get_output_directory()+"density-traces.json");trace<<std::setprecision(17)<<"{\"maximum_total_density_trace_range\":"<<trace_range<<",\"relative_roundoff_bound\":"<<4096*std::numeric_limits<double>::epsilon()<<"}\n";
        const bool weighted=option("PROTOTYPE_REPRESENTATIVE","weighted mass")=="weighted mass";
        const auto prepared=aspect::Adjoint::InstantaneousStokesWorkflow<dim>::evaluate_prepared_conservative_state(
          sim,*material.capture,observation.state,observation.paths,weighted);
        const auto &gradient=prepared.gradients;const auto &representative=prepared.representative;
        double eta=0,log_eta=0,representative_eta=0,representative_log_eta=0;
        const double representative_defect=prepared.representative_defect;
        augmented_residual=prepared.transpose.augmented_true_residual;raw_residual=prepared.transpose.raw_true_residual;
        compatibility=prepared.transpose.rhs_compatibility;gauge_multiplier=prepared.transpose.gauge_multiplier;
        std::ofstream frame(this->get_output_directory()+"capture.json");
        frame<<std::setprecision(17)<<"{\"accepted_snapshots\":"<<material.capture->accepted_snapshots()<<",\"normalization_replay_error\":"<<prepared.normalization_replay_error<<"}\n";
        std::ofstream cells(this->get_output_directory()+"p0-viscosity-duals.csv");
        cells<<std::setprecision(17)<<"cell,additive,log,representative_additive,representative_log,direction\n";
        for(const auto &cell:this->get_triangulation().active_cell_iterators())if(cell->is_locally_owned())
          {
            const auto i=cell->active_cell_index();const double basis=eta_basis(cell->center(),i);
            eta+=gradient.additive_viscosity_dual[i]*basis;log_eta+=gradient.log_viscosity_dual[i]*basis;
            representative_eta+=representative.additive_viscosity[i]*basis;representative_log_eta+=representative.log_viscosity[i]*basis;
            cells<<i<<','<<gradient.additive_viscosity_dual[i]<<','<<gradient.log_viscosity_dual[i]<<','<<representative.additive_viscosity[i]<<','<<representative.log_viscosity[i]<<','<<basis<<'\n';
          }
        const double rho1=gradient.q1_density_dual*material.d1,rho2=gradient.q1_density_dual*material.d2;
        std::ofstream out(this->get_output_directory()+"prototype.json");out<<std::setprecision(17)<<"{\"objective\":"<<observation.value<<",\"eta\":"<<eta<<",\"log_eta\":"<<log_eta<<",\"rho\":"<<rho1<<",\"rho2\":"<<rho2<<",\"mixed\":"<<eta+rho1<<",\"primal_estimated\":"<<prepared.primal_estimated<<",\"primal_tolerance\":"<<prepared.primal_tolerance<<",\"primal_pre_true\":"<<prepared.primal_before_true<<",\"primal_post_true\":"<<prepared.primal_after_true<<",\"transpose_augmented_true\":"<<augmented_residual<<",\"transpose_raw_true\":"<<raw_residual<<",\"rhs_compatibility\":"<<compatibility<<",\"gauge_multiplier\":"<<gauge_multiplier<<"}\n";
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
        aspect::Adjoint::ConventionalGeoidConfiguration config;
        config.minimum_degree=2;config.maximum_degree=4;
        config.reference_radius=1;config.cmb_radius=.5;config.surface_gravity=1;
        config.density_above=1;config.density_below=3;
        config.include_surface=surface;config.include_cmb=cmb;
        aspect::Adjoint::ConventionalGeoidOperator<dim> geoid_operator(this->get_simulator(),config);
        const auto &total=geoid_operator.coefficients();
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
        auto covectors=geoid_operator.vjp(seed);
        for(unsigned int b=0;b<2;++b)if(b ? cmb:surface)
          {
            aspect::Adjoint::NativeCBFPrototype<dim> cbf(this->get_simulator());
            auto path=cbf.apply(covectors.topography[b],b ? DynamicTopographyBoundary::cmb:DynamicTopographyBoundary::surface,omit_compressible);
            if(omit_denominator)for(auto &sample:path.material)std::fill(sample.support_density.begin(),sample.support_density.end(),0);
            result.state+=path.physical_state_dual;result.paths.push_back(std::move(path));
          }
        Path direct;direct.material=std::move(covectors.material);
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
      void prepared_capture_checks(aspect::Simulator<dim> &sim,const aspect::Adjoint::InstantaneousStokesStateCapture<dim> &capture) const
      {
        AssertThrow(capture.accepted_snapshots()==1,ExcMessage("Native primal was not captured exactly once."));
        auto state=owned(),rhs_before=owned(),action_before=owned(),action_after=owned();
        state=this->get_solution();rhs_before=aspect::Adjoint::StokesAdjointSolver<dim>(sim).assembled_linearization().right_hand_side;this->get_system_matrix().vmult(action_before,state);
        auto seed=owned();seed=0;
        const auto result=aspect::Adjoint::InstantaneousStokesWorkflow<dim>::evaluate_prepared_conservative_state(sim,capture,seed,{},true);
        AssertThrow(result.solution.l2_norm()==0 && result.gradients.additive_viscosity_dual.l2_norm()==0
                    && result.gradients.log_viscosity_dual.l2_norm()==0 && result.gradients.q1_density_dual.l2_norm()==0,
                    ExcMessage("Prepared zero-seed workflow returned a nonzero derivative."));
        unsigned int rejected=0;
        try{LA::BlockVector empty;aspect::Adjoint::InstantaneousStokesWorkflow<dim>::evaluate_prepared_conservative_state(sim,capture,empty,{},true);}
        catch(const ExceptionBase &){++rejected;}
        {
          aspect::Adjoint::ScopedSimulatorState<dim> restore(sim);
          auto changed=state;changed.block(1)[0]+=.01;const_cast<LA::BlockVector&>(this->get_solution())=changed;
          try{aspect::Adjoint::InstantaneousStokesWorkflow<dim>::evaluate_prepared_conservative_state(sim,capture,seed,{},true);}
          catch(const ExceptionBase &error){if(std::string(error.what()).find("no longer matches")!=std::string::npos)++rejected;}
        }
        AssertThrow(rejected==2,ExcMessage("Prepared workflow did not reject invalid seed/stale normalized state."));
        auto after=owned(),rhs_after=owned();after=this->get_solution();rhs_after=aspect::Adjoint::StokesAdjointSolver<dim>(sim).assembled_linearization().right_hand_side;after-=state;rhs_after-=rhs_before;
        this->get_system_matrix().vmult(action_after,state);action_after-=action_before;
        AssertThrow(after.l2_norm()==0 && rhs_after.l2_norm()==0 && action_after.l2_norm()==0 && capture.accepted_snapshots()==1,
                    ExcMessage("Prepared stage modified primal state/capture or matrix action."));
        std::ofstream out(this->get_output_directory()+"capture-native.json");
        out<<std::setprecision(17)<<"{\"checks_passed\":true,\"rejections\":"<<rejected
           <<",\"normalization_replay_error\":"<<result.normalization_replay_error
           <<",\"accepted_snapshots\":"<<capture.accepted_snapshots()<<",\"state_error\":0,\"rhs_error\":0,\"matrix_action_error\":0}\n";
      }
      void representative_fixed_checks(aspect::Simulator<dim> &sim) const
      {
        const auto view=aspect::Adjoint::StokesAdjointSolver<dim>(sim).assembled_linearization();
        auto one=owned(),mass=owned();one=0;mass=0;one.block(1)=1;
        this->get_system_preconditioner_matrix().block(1,1).vmult(mass.block(1),one.block(1));
        const double current_sum=mass.block(1)*one.block(1);
        const double fixed_sum=number("PROTOTYPE_FIXED_MASS_SUM",current_sum),alpha=.7;
        const auto delta=direction(true);
        const double functional=-alpha*(mass*delta)/(view.pressure_scaling*fixed_sum);
        aspect::Adjoint::ConservativeCBFControls<dim> controls(sim);
        const auto dual=controls.weighted_representative_viscosity_vjp(delta,fixed_sum,alpha);
        const auto zero=controls.weighted_representative_viscosity_vjp(delta,fixed_sum,0);
        AssertThrow(zero.additive_viscosity.l2_norm()==0 && zero.log_viscosity.l2_norm()==0,ExcMessage("Zero representative multiplier failed."));
        unsigned int rejected=0;
        for(unsigned int i=0;i<3;++i)
          try
            {
              if(i==0)controls.weighted_representative_viscosity_vjp(delta,0,alpha);
              if(i==1){LA::BlockVector empty;controls.weighted_representative_viscosity_vjp(empty,fixed_sum,alpha);}
              if(i==2)controls.weighted_representative_viscosity_vjp(delta,fixed_sum,std::numeric_limits<double>::quiet_NaN());
            }
          catch(const ExceptionBase &){++rejected;}
        AssertThrow(rejected==3,ExcMessage("Invalid representative input was admitted."));
        double additive=0,logarithmic=0;
        for(const auto &cell:this->get_triangulation().active_cell_iterators())if(cell->is_locally_owned())
          {
            const auto e=cell->active_cell_index();const double basis=eta_basis(cell->center(),e);
            additive+=dual.additive_viscosity[e]*basis;logarithmic+=dual.log_viscosity[e]*basis;
          }
        std::ofstream out(this->get_output_directory()+"representative-fixed.json");
        out<<std::setprecision(17)<<"{\"functional\":"<<functional<<",\"mass_sum\":"<<current_sum
           <<",\"fixed_mass_sum\":"<<fixed_sum<<",\"additive\":"<<additive<<",\"logarithmic\":"<<logarithmic
           <<",\"invalid_inputs_rejected\":true,\"zero_multiplier_checked\":true}\n";
      }
      void fixed_checks(aspect::Simulator<dim> &sim,Controlled<dim> &material) const
      {
        aspect::Adjoint::ScopedSimulatorState<dim> restore(sim);auto &state=const_cast<LA::BlockVector&>(this->get_solution());auto original=owned();original=this->get_solution();auto base=original;auto velocity=direction(false);base+=velocity;state=base;refresh();
        const auto observation=observe(true);auto zero=owned();zero=0;aspect::Adjoint::ConservativeCBFControls<dim> controls(sim);const auto gradient=controls.evaluate(zero,observation.paths);
        const auto contract_eta=[&](const auto &g,bool logarithmic){double value=0;for(const auto &cell:this->get_triangulation().active_cell_iterators())if(cell->is_locally_owned())value+=(logarithmic ? g.log_viscosity_dual[cell->active_cell_index()]:g.additive_viscosity_dual[cell->active_cell_index()])*eta_basis(cell->center(),cell->active_cell_index());return value;};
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
        aspect::Adjoint::PressureNormalization<dim> normalization(sim);const auto normalized_seed=normalization.vjp(observation.state);
        AssertThrow(std::abs(normalized_seed*constant)<1e-9,ExcMessage("Native normalization transpose failed in full CBF VJP."));
        std::ofstream out(this->get_output_directory()+"fixed-vjp.json");out<<std::setprecision(17)<<"{\"predictions\":[";for(unsigned int i=0;i<predicted.size();++i)out<<(i ? ",":"")<<predicted[i];out<<"],\"finite_differences\":[";for(unsigned int i=0;i<finite.size();++i)out<<(i ? ",":"")<<finite[i];out<<"],\"chi_state_mutation_gap\":"<<chi_state_gap<<",\"chi_eta_mutation_gap\":"<<chi_eta_gap<<",\"denominator_mutation_gap\":"<<denominator_gap<<",\"actual_primal_state_used\":false,\"checks_passed\":true}\n";
        material.kind=old_kind;material.epsilon=old_epsilon;state=original;refresh();
      }

  };
  ASPECT_REGISTER_POSTPROCESSOR(Prototype,"instantaneous compressible prototype","Serial native-CBF instantaneous compressible adjoint prototype with explicit diagnostics.")
  template<int dim> void connect(aspect::SimulatorSignals<dim> &signals)
  {signals.modify_pressure_scaling.connect([](double original,double,double){return number("PROTOTYPE_PRESSURE_SCALE",original);});}
  ASPECT_REGISTER_SIGNALS_CONNECTOR(connect<2>,connect<3>)
}
