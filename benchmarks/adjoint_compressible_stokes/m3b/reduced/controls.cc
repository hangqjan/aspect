/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/material_model/simple.h>
#include <aspect/postprocess/interface.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/postprocess/boundary_pressures.h>
#include <aspect/adjoint/core/simulator_state.h>
#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/operators/conservative_cbf_controls.h>
#include <aspect/simulator.h>
#include <deal.II/dofs/dof_tools.h>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cstdlib>
#ifdef __APPLE__
#include <mach/mach.h>
#endif
namespace
{
  double setting(const char *name,double fallback){const auto v=std::getenv(name);return v ? std::stod(v):fallback;}
  std::string choice(const char *name,const std::string &fallback){const auto v=std::getenv(name);return v ? v:fallback;}
  template<int dim> double nodal_direction(const dealii::Point<dim> &p)
  {
    const auto kind=choice("CBF_Q1_DIRECTION","random");const unsigned int n=static_cast<unsigned int>(setting("CBF_Q1_N",4));
    if(kind=="constant")return 1;
    if(kind=="boundary" || kind=="interior")
      {
        bool selected=true;
        for(unsigned int d=0;d<dim;++d)selected &= std::abs(p[d]-((d==dim-1 && kind=="boundary") ? setting("CBF_Q1_BOUNDARY_Z",1):.5))<1e-10;
        return selected ? 1:0;
      }
    unsigned int id=0,stride=1;
    for(unsigned int d=0;d<dim;++d){id+=stride*static_cast<unsigned int>(std::lround(n*p[d]));stride*=n+1;}
    return .6*std::sin(12.9898*(id+1))+.2*std::cos(7.7*(id+1));
  }
  template<int dim> double cell_direction(const dealii::Point<dim> &center)
  {
    const auto kind=choice("CBF_Q1_DIRECTION","random");const unsigned int n=static_cast<unsigned int>(setting("CBF_Q1_N",4));
    if(kind=="constant")return 1;
    unsigned int id=0,stride=1;bool selected=true;
    for(unsigned int d=0;d<dim;++d)
      {
        const auto i=std::min(n-1,static_cast<unsigned int>(std::floor(n*center[d])));id+=stride*i;stride*=n;
        selected &= i==((d==dim-1 && kind=="boundary") ? (setting("CBF_Q1_BOUNDARY_Z",1)>0 ? n-1:0):n/2);
      }
    if(kind=="boundary" || kind=="interior")return selected ? 1:0;
    return .6*std::sin(12.9898*(id+1))+.2*std::cos(7.7*(id+1));
  }
  template<int dim> class Controlled : public aspect::MaterialModel::Simple<dim>
  {
    public:
      bool is_compressible() const override{return true;}
      void initialize_control()
      {
        space=std::make_unique<aspect::Adjoint::Q1DensityControl<dim>>(this->get_simulator());
        auto values=space->vector();const auto points=dealii::DoFTools::map_dofs_to_support_points(this->get_mapping(),space->dof_handler());
        for(const auto i:space->owned())values[i]=nodal_direction(points.at(i));values.compress(dealii::VectorOperation::insert);control=space->ghosted(values);
      }
      void evaluate(const aspect::MaterialModel::MaterialModelInputs<dim> &in,aspect::MaterialModel::MaterialModelOutputs<dim> &out) const override
      {
        aspect::MaterialModel::Simple<dim>::evaluate(in,out);
        const double epsilon=setting("CBF_Q1_EPSILON",0);const auto kind=choice("CBF_Q1_CONTROL","rho");
        std::vector<double> density_direction(in.n_evaluation_points());
        if(space && in.current_cell.state()==dealii::IteratorState::valid)density_direction=space->sample(in.current_cell,in.position,control);
        for(unsigned int q=0;q<in.n_evaluation_points();++q)
          {
            const auto &p=in.position[q];const double pi=dealii::numbers::PI;double modulation=1;
            if constexpr(dim==3)modulation+=.1*std::cos(2*pi*p[1]);
            const double eta=1+.2*std::cos(2*pi*p[0])*std::sin(pi*p[dim-1])*modulation;
            double rho=2+.2*std::sin(2*pi*p[0])+.1*std::cos(pi*p[dim-1]);if constexpr(dim==3)rho+=.05*std::sin(2*pi*p[1]);
            const double h=in.current_cell.state()==dealii::IteratorState::valid ? cell_direction(in.current_cell->center()):0;
            out.viscosities[q]=kind=="eta" ? eta+epsilon*h:(kind=="log eta" ? eta*std::exp(epsilon*h):eta);
            const bool support=p[dim-1]<1e-12 || p[dim-1]>1-1e-12;
            const bool density_path=kind=="rho" || (kind=="rho volume" && !support) || (kind=="rho support" && support);
            out.densities[q]=rho+(density_path ? epsilon*density_direction[q]:0);out.compressibilities[q]=0;
            if(setting("CBF_Q1_BAD_BACKGROUND",0)!=0 && in.current_cell.state()==dealii::IteratorState::valid)out.densities[q]+=.1*in.current_cell->center()[0];
          }
      }
    private:
      std::unique_ptr<aspect::Adjoint::Q1DensityControl<dim>> space;
      aspect::LinearAlgebra::Vector control;
  };
  ASPECT_REGISTER_MATERIAL_MODEL(Controlled,"conservative CBF Q1 controls","Test-only shared CG1 density field and independent P0 eta/log-eta.")
  template<int dim> class Check : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      void parse_parameters(dealii::ParameterHandler &prm) override
      {prm.enter_subsection("Adjoint");prm.enter_subsection("Conservative CBF misfit");surface=prm.get_double("Surface weight");bottom=prm.get_double("CMB weight");prm.leave_subsection();prm.leave_subsection();}
      std::pair<std::string,std::string> execute(dealii::TableHandler &) override
      {
        using namespace dealii;const auto comm=this->get_mpi_communicator();const auto &manager=this->get_adjoint_manager();
        const auto &g=manager.get_conservative_cbf_gradients();const auto &space=manager.get_conservative_cbf_density_space();
        const auto coords=DoFTools::map_dofs_to_support_points(this->get_mapping(),space.dof_handler());auto direction=space.vector();
        for(const auto i:space.owned())direction[i]=nodal_direction(coords.at(i));direction.compress(VectorOperation::insert);
        const double rho_derivative=g.q1_density_dual*direction;
        auto mass_riesz=space.vector();space.mass_vmult(mass_riesz,g.q1_density_riesz);const double rho_riesz=mass_riesz*direction;
        double eta=0,log_eta=0;for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
          {const auto e=cell->active_cell_index();const double h=cell_direction(cell->center());eta+=g.additive_viscosity_dual[e]*h;log_eta+=g.log_viscosity_dual[e]*h;}
        eta=Utilities::MPI::sum(eta,comm);log_eta=Utilities::MPI::sum(log_eta,comm);
        const auto &native=this->get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::DynamicTopography<dim>>();
        QGauss<dim-1> quadrature(3);FEFaceValues<dim> face(this->get_mapping(),this->get_fe(),quadrature,update_values|update_quadrature_points|update_JxW_values);
        std::vector<double> h(quadrature.size());double objective=0;
        const auto top_id=this->get_geometry_model().translate_symbolic_boundary_name_to_id("top"),bottom_id=this->get_geometry_model().translate_symbolic_boundary_name_to_id("bottom");
        for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())for(const auto f:cell->face_indices())
          if(cell->at_boundary(f) && (cell->face(f)->boundary_id()==top_id || cell->face(f)->boundary_id()==bottom_id))
            {
              const bool is_bottom=cell->face(f)->boundary_id()==bottom_id;face.reinit(cell,f);face[this->introspection().extractors.temperature].get_function_values(native.topography_vector(),h);
              for(unsigned int q=0;q<h.size();++q)
                {
                  const double target=is_bottom ? -.03+.07*std::cos(2*numbers::PI*face.quadrature_point(q)[0]):.05+.1*std::sin(2*numbers::PI*face.quadrature_point(q)[0]);
                  objective+=.5*(is_bottom ? bottom:surface)*(h[q]-target)*(h[q]-target)*face.JxW(q);
                }
            }
        objective=Utilities::MPI::sum(objective,comm);const auto production=manager.get_objective_values();
        AssertThrow(std::abs(production.at("conservative CBF misfit")-objective)<1e-12 && std::abs(rho_derivative-rho_riesz)<1e-10,ExcMessage("CBF objective/Q1 Riesz independent check failed."));
        const auto rank=Utilities::MPI::this_mpi_process(comm);std::ofstream csv(this->get_output_directory()+"q1-gradient-rank"+std::to_string(rank)+".csv");csv<<std::setprecision(17)<<"x,y,z,dual,riesz\n";
        for(const auto i:space.owned()){const auto &p=coords.at(i);csv<<p[0]<<","<<p[1]<<","<<(dim==3 ? p[dim-1]:0)<<","<<g.q1_density_dual[i]<<","<<g.q1_density_riesz[i]<<"\n";}
        std::ofstream cells(this->get_output_directory()+"p0-gradient-rank"+std::to_string(rank)+".csv");
        cells<<std::setprecision(17)<<"cell_id,volume,eta_dual,log_eta_dual\n";
        for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
          {const auto e=cell->active_cell_index();cells<<cell->id().to_string()<<","<<g.volumes[e]<<","<<g.additive_viscosity_dual[e]<<","<<g.log_viscosity_dual[e]<<"\n";}
        if(rank==0){std::ofstream out(this->get_output_directory()+"reduced.json");out<<std::setprecision(17)<<R"({"objective":)"<<objective<<R"(,"eta":)"<<eta<<R"(,"log eta":)"<<log_eta<<R"(,"rho":)"<<rho_derivative<<R"(,"riesz_pairing_error":)"<<std::abs(rho_derivative-rho_riesz)<<"}\n";}
        return {"Conservative CBF CG1/P0 reduced controls",std::to_string(objective)};
      }
    private:double surface=1,bottom=0;
  };
  ASPECT_REGISTER_POSTPROCESSOR(Check,"conservative CBF reduced checks","Independent native-CBF functional and CG1/P0 derivative outputs.")

  template<int dim> class FixedCheck : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      void parse_parameters(dealii::ParameterHandler &prm) override
      {prm.enter_subsection("Adjoint");prm.enter_subsection("Conservative CBF misfit");weights[0]=prm.get_double("Surface weight");weights[1]=prm.get_double("CMB weight");prm.leave_subsection();prm.leave_subsection();}
      std::pair<std::string,std::string> execute(dealii::TableHandler &) override
      {
        using namespace dealii;namespace LA=aspect::LinearAlgebra;using namespace aspect::Adjoint;
        auto &sim=const_cast<aspect::Simulator<dim>&>(this->get_simulator());ScopedSimulatorState<dim> restore(sim);
        const auto comm=this->get_mpi_communicator();const auto &intro=this->introspection();const auto &fe=this->get_fe();
        auto &native=const_cast<aspect::Postprocess::DynamicTopography<dim>&>(this->get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::DynamicTopography<dim>>());
        auto &pressure=const_cast<aspect::Postprocess::BoundaryPressures<dim>&>(this->get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::BoundaryPressures<dim>>());
        const auto refresh=[&](){TableHandler statistics;pressure.execute(statistics);native.execute(statistics);};
        const auto functional=[&](bool bottom,LA::BlockVector *seed)
        {
          QGauss<dim-1> quadrature(3);FEFaceValues<dim> face(this->get_mapping(),fe,quadrature,update_values|update_quadrature_points|update_JxW_values);
          const auto id=this->get_geometry_model().translate_symbolic_boundary_name_to_id(bottom ? "bottom":"top");
          std::vector<double> h(quadrature.size());double value=0;
          if(seed){seed->reinit(intro.index_sets.system_partitioning,comm);*seed=0;seed->compress(VectorOperation::insert);const types::global_dof_index i=0;const double zero=0;for(unsigned int b=0;b<seed->n_blocks();++b)seed->block(b).add(0,&i,&zero);}
          for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())for(const auto f:cell->face_indices())if(cell->at_boundary(f) && cell->face(f)->boundary_id()==id)
            {
              face.reinit(cell,f);face[intro.extractors.temperature].get_function_values(native.topography_vector(),h);Vector<double> local(fe.dofs_per_cell);
              for(unsigned int q=0;q<quadrature.size();++q)
                {
                  const double target=bottom ? -.03+.07*std::cos(2*numbers::PI*face.quadrature_point(q)[0]):.05+.1*std::sin(2*numbers::PI*face.quadrature_point(q)[0]);
                  const double residual=h[q]-target;value+=.5*weights[bottom]*residual*residual*face.JxW(q);
                  if(seed)for(unsigned int i=0;i<fe.dofs_per_cell;++i)local[i]+=weights[bottom]*residual*face[intro.extractors.temperature].value(i,q)*face.JxW(q);
                }
              if(seed)cell->distribute_local_to_global(local,*seed);
            }
          if(seed)seed->compress(VectorOperation::add);return Utilities::MPI::sum(value,comm);
        };
        AssertThrow(std::abs(setting("CBF_Q1_EPSILON",0))<1e-15,ExcMessage("Fixed-state control test starts at epsilon zero."));
        refresh();std::vector<ConservativeCBFResult<dim>> paths;
        for(const bool bottom:{false,true}){LA::BlockVector seed;functional(bottom,&seed);paths.push_back(ConservativeCBF<dim>(sim).apply(seed,bottom ? aspect::Postprocess::DynamicTopographyBoundary::cmb:aspect::Postprocess::DynamicTopographyBoundary::surface));}
        ConservativeCBFControls<dim> controls(sim);LA::BlockVector zero(intro.index_sets.system_partitioning,comm);zero=0;
        const auto gradient=controls.evaluate(zero,paths);const auto &space=controls.density_space();auto direction=space.vector();const auto coords=DoFTools::map_dofs_to_support_points(this->get_mapping(),space.dof_handler());
        for(const auto i:space.owned())direction[i]=nodal_direction(coords.at(i));direction.compress(VectorOperation::insert);
        std::vector<double> predicted(5);predicted[2]=gradient.q1_density_dual*direction;
        for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
          {const auto e=cell->active_cell_index();const double h=cell_direction(cell->center());predicted[0]+=h*gradient.additive_viscosity_dual[e];predicted[1]+=h*gradient.log_viscosity_dual[e];}
        predicted[0]=Utilities::MPI::sum(predicted[0],comm);predicted[1]=Utilities::MPI::sum(predicted[1],comm);
        auto missing_denominator=paths;for(auto &path:missing_denominator)for(auto &cell:path.material)for(auto &value:cell.support_density)value=0;
        const auto mutated=controls.evaluate(zero,missing_denominator);const double mutation_prediction=mutated.q1_density_dual*direction;
        const double mutation_gap=std::abs(mutation_prediction-predicted[2]);
        predicted[3]=mutation_prediction;predicted[4]=predicted[2]-predicted[3];
        std::vector<std::vector<double>> finite_differences(5);
        const std::string original_kind=choice("CBF_Q1_CONTROL","rho");
        const char *names[]={"eta","log eta","rho","rho volume","rho support"};const double steps[]={1e-3,2e-4,4e-5};
        for(unsigned int k=0;k<5;++k)
          {
            setenv("CBF_Q1_CONTROL",names[k],1);
            for(const double step:steps)
              {
                const auto sample=[&](double epsilon){std::ostringstream value;value<<std::setprecision(17)<<epsilon;setenv("CBF_Q1_EPSILON",value.str().c_str(),1);refresh();return functional(false,nullptr)+functional(true,nullptr);};
                const double fd=(sample(step)-sample(-step))/(2*step);finite_differences[k].push_back(fd);
              }
            AssertThrow(std::abs(finite_differences[k].back()-predicted[k])<2e-8,ExcMessage("CG1/P0 fixed-state CBF native FD mismatch."));
          }
        setenv("CBF_Q1_EPSILON","0",1);setenv("CBF_Q1_CONTROL",original_kind.c_str(),1);refresh();
        const unsigned int memory_iterations=static_cast<unsigned int>(setting("CBF_Q1_MEMORY_ITERATIONS",0));
        if(memory_iterations>0)
          {
            std::ofstream memory(this->get_output_directory()+"memory-stress.csv");memory<<"iteration,rss_bytes,footprint_bytes\n";
            unsigned long long minimum=std::numeric_limits<unsigned long long>::max(),maximum=0;
            for(unsigned int iteration=0;iteration<memory_iterations;++iteration)
              {
                refresh();
                {
                  std::vector<ConservativeCBFResult<dim>> repeat_paths;
                  for(const bool bottom:{false,true}){LA::BlockVector seed;functional(bottom,&seed);repeat_paths.push_back(ConservativeCBF<dim>(sim).apply(seed,bottom ? aspect::Postprocess::DynamicTopographyBoundary::cmb:aspect::Postprocess::DynamicTopographyBoundary::surface));}
                  ConservativeCBFControls<dim> repeated_controls(sim);
                  const auto repeated_gradient=repeated_controls.evaluate(zero,repeat_paths);
                  AssertThrow(std::abs(repeated_gradient.q1_density_dual*direction-predicted[2])<1e-10,ExcMessage("Repeated CBF control evaluation changed its gradient."));
                }
#ifdef __APPLE__
                task_vm_info_data_t info;mach_msg_type_number_t count=TASK_VM_INFO_COUNT;
                AssertThrow(task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&info),&count)==KERN_SUCCESS,ExcMessage("Cannot sample own memory footprint."));
                memory<<iteration<<","<<info.resident_size<<","<<info.phys_footprint<<"\n";
                if(iteration>=20){minimum=std::min(minimum,static_cast<unsigned long long>(info.phys_footprint));maximum=std::max(maximum,static_cast<unsigned long long>(info.phys_footprint));}
#endif
              }
#ifdef __APPLE__
            if(memory_iterations>20)
              AssertThrow(maximum-minimum<64ULL*1024*1024,ExcMessage("CBF repeated-evaluation footprint grew by more than 64 MiB after warmup."));
#endif
          }
        const bool killed=std::abs(finite_differences[2].back()-mutation_prediction)>2e-8;
        if(choice("CBF_Q1_DIRECTION","random")!="interior")AssertThrow(killed,ExcMessage("Denominator-omission mutation was not detected."));
        if(Utilities::MPI::this_mpi_process(comm)==0)
          {
            std::ofstream out(this->get_output_directory()+"fixed_q1.json");out<<std::setprecision(17)<<R"({"denominator_mutation_gap":)"<<mutation_gap<<R"(,"denominator_mutation_killed":)"<<(killed ? "true":"false")<<R"(,"checks":[)";
            for(unsigned int k=0;k<5;++k){out<<(k ? ",":"")<<R"({"control":")"<<names[k]<<R"(","prediction":)"<<predicted[k]<<R"(,"fd":[)";for(unsigned int j=0;j<3;++j)out<<(j ? ",":"")<<finite_differences[k][j];out<<"]}";}out<<"]}\n";
          }
        return {"Fixed-state Q1/P0 CBF tests","native FD and denominator mutation passed"};
      }
    private:double weights[2]={1,0};
  };
  ASPECT_REGISTER_POSTPROCESSOR(FixedCheck,"conservative CBF Q1 fixed-state checks","Joint independent control sampler and positive CBF VJP, native postprocessor FD and denominator mutation.")
  template<int dim> void connect(aspect::SimulatorSignals<dim> &signals)
  {
    dealii::deal_II_exceptions::suppress_stacktrace_in_exceptions();
    signals.post_set_initial_state.connect([](const aspect::SimulatorAccess<dim> &sim)
      {const_cast<Controlled<dim>&>(dynamic_cast<const Controlled<dim>&>(sim.get_material_model())).initialize_control();});
    signals.modify_pressure_scaling.connect([](double original,double,double){return setting("CBF_Q1_SCALE",original);});
  }
  ASPECT_REGISTER_SIGNALS_CONNECTOR(connect<2>,connect<3>)
}
