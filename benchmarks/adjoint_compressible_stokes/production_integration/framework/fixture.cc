/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later.
 * Synthetic material and facade-result exporter only. No adjoint solver,
 * pressure normalization, derivative assembly or objective loss lives here. */
#include <aspect/material_model/simple.h>
#include <aspect/simulator.h>
#include <aspect/gravity_model/interface.h>
#include <deal.II/dofs/dof_tools.h>
#include <aspect/adjoint/operators/q1_density_control.h>
#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/core/instantaneous_stokes_workflow.h>
#include <aspect/adjoint/operators/conventional_geoid_operator.h>
#include <aspect/postprocess/interface.h>
#include <aspect/postprocess/geoid.h>
#include <aspect/geometry_model/spherical_shell.h>
#include <deal.II/grid/grid_tools.h>
#include <fstream>
#include <iomanip>
#include <map>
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

  template<int dim> class FrameworkReport : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      std::list<std::string> required_other_postprocessors() const override{return {"geoid","dynamic topography","boundary densities"};}
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        const auto &manager=this->get_adjoint_manager();
        const auto values=manager.get_objective_values();
        AssertThrow(!values.empty(),ExcMessage("No framework objective result."));
        const auto name=option("FRAMEWORK_REPORT_OBJECTIVE",values.begin()->first);
        const auto &result=manager.get_native_conservative_result(name);
        const auto &material=dynamic_cast<const Controlled<dim>&>(this->get_material_model());
        const auto &gradient=result.gradients;
        AssertThrow(manager.get_native_conservative_density_space().owned()==material.density->owned(),ExcMessage("Facade CG1 control numbering differs from fixture control field."));
        double eta=0,log_eta=0,re=0,rl=0;
        std::ofstream cells(this->get_output_directory()+"p0-viscosity-duals.csv");cells<<std::setprecision(17)<<"cell,additive,log,representative_additive,representative_log,direction\n";
        for(const auto &cell:this->get_triangulation().active_cell_iterators())if(cell->is_locally_owned())
          {
            const auto i=cell->active_cell_index();const double basis=eta_basis(cell->center(),i);
            eta+=gradient.additive_viscosity_dual[i]*basis;log_eta+=gradient.log_viscosity_dual[i]*basis;
            re+=result.representative.additive_viscosity[i]*basis;rl+=result.representative.log_viscosity[i]*basis;
            cells<<i<<','<<gradient.additive_viscosity_dual[i]<<','<<gradient.log_viscosity_dual[i]<<','<<result.representative.additive_viscosity[i]<<','<<result.representative.log_viscosity[i]<<','<<basis<<'\n';
          }
        const double rho1=gradient.q1_density_dual*material.d1,rho2=gradient.q1_density_dual*material.d2;
        std::ofstream out(this->get_output_directory()+"prototype.json");out<<std::setprecision(17)
          <<"{\"objective\":"<<values.at(name)<<",\"eta\":"<<eta<<",\"log_eta\":"<<log_eta<<",\"rho\":"<<rho1<<",\"rho2\":"<<rho2<<",\"mixed\":"<<eta+rho1
          <<",\"primal_estimated\":"<<result.primal_estimated<<",\"primal_tolerance\":"<<result.primal_tolerance<<",\"primal_pre_true\":"<<result.primal_before_true<<",\"primal_post_true\":"<<result.primal_after_true
          <<",\"transpose_augmented_true\":"<<result.transpose.augmented_true_residual<<",\"transpose_raw_true\":"<<result.transpose.raw_true_residual
          <<",\"rhs_compatibility\":"<<result.transpose.rhs_compatibility<<",\"gauge_multiplier\":"<<result.transpose.gauge_multiplier<<"}\n";
        std::ofstream frame(this->get_output_directory()+"capture.json");frame<<std::setprecision(17)<<"{\"accepted_snapshots\":"<<result.accepted_snapshots<<",\"normalization_replay_error\":"<<result.normalization_replay_error<<"}\n";
        std::ofstream rep(this->get_output_directory()+"representative.json");rep<<std::setprecision(17)<<"{\"weighted_mass\":true,\"eta_correction\":"<<re<<",\"log_eta_correction\":"<<rl<<",\"forward_representative_defect\":"<<result.representative_defect<<"}\n";
        // Forward observations for synthetic truth/export. Uses the formal
        // observation operator; no loss or derivative is duplicated here.
        const auto &shell=dynamic_cast<const aspect::GeometryModel::SphericalShell<dim>&>(this->get_geometry_model());
        aspect::Adjoint::ConventionalGeoidConfiguration config;config.minimum_degree=2;config.maximum_degree=4;
        config.reference_radius=shell.outer_radius();config.cmb_radius=shell.inner_radius();
        Point<dim> p;p[0]=config.reference_radius;config.surface_gravity=this->get_gravity_model().gravity_vector(p).norm();config.density_above=1;config.density_below=3;
        const auto mode=option("PROTOTYPE_OBJECTIVE","full geoid");config.include_surface=mode!="CMB geoid" && mode!="volume geoid";config.include_cmb=mode!="surface geoid" && mode!="volume geoid";
        aspect::Adjoint::ConventionalGeoidOperator<dim> observation(this->get_simulator(),config);
        const auto &coefficients=observation.coefficients();
        const auto &native=this->get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::Geoid<dim>>();
        for(const Point<dim> point:{Point<dim>(1,.2,.3),Point<dim>(.1,.8,-.4)})
          {const auto q=aspect::Utilities::Coordinates::cartesian_to_spherical_coordinates(point);AssertThrow(std::abs(native.evaluate(point)-coefficients.evaluate(q[2],q[1]))<1e-18,ExcMessage("Independent native geoid replay failed."));}
        std::ofstream coefficients_file(this->get_output_directory()+"coefficients.txt");coefficients_file<<std::setprecision(17);
        for(unsigned int i=0;i<coefficients.size();++i)coefficients_file<<coefficients.cosine(i)<<' '<<coefficients.sine(i)<<'\n';
        std::ofstream objectives(this->get_output_directory()+"framework-objectives.txt");objectives<<std::setprecision(17);for(const auto &value:values)objectives<<value.first<<'\t'<<value.second<<'\n';
        return {"Framework native controls","result exported from existing adjoint facade"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(FrameworkReport,"native framework report","Synthetic fixture result exporter; all derivatives are computed by the framework.")
}
