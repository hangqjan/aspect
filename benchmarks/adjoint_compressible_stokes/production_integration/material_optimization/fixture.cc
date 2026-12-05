/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later.
 * Synthetic physical material and parameter map only. All PDE solves,
 * objective losses, physical VJPs and optimization live in the framework. */
#include <aspect/material_model/simple.h>
#include <aspect/adjoint/optimization/material_parameter_control.h>
#include <aspect/simulator_signals.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/grid/grid_tools.h>
#include <cmath>

namespace
{
  using namespace dealii;
  namespace Adj=aspect::Adjoint;
  template<int dim> double density_basis(const Point<dim> &p,unsigned int k)
  {return k==0 ? std::sin(2.3*p[0])*std::cos(3*p[dim-1])+.2*p[0]*p[1] : std::cos(2.1*p[1])*std::sin(2.7*p[dim-1])+.1*p[0]*p[dim-1];}
  template<int dim> double viscosity_basis(const Point<dim> &p)
  {return .6*std::sin(3*p[0]+2*p[1])+.3*std::cos(4*p[dim-1]);}

  template<int dim> class ParameterizedMaterial : public aspect::MaterialModel::Simple<dim>,public Adj::MaterialParameterControl<dim>
  {
    public:
      bool is_compressible() const override {return true;}
      static void declare_parameters(ParameterHandler &prm)
      {
        aspect::MaterialModel::Simple<dim>::declare_parameters(prm);
        prm.enter_subsection("Material model");prm.enter_subsection("Parameterized controls");
        prm.declare_entry("Controls","density",Patterns::Selection("density|viscosity|mixed"));
        prm.declare_entry("Parameters","",Patterns::Anything(),"Empty initializes zero; controls order is density_1,density_2,viscosity for mixed.");
        prm.leave_subsection();prm.leave_subsection();
      }
      void parse_parameters(ParameterHandler &prm) override
      {
        aspect::MaterialModel::Simple<dim>::parse_parameters(prm);
        prm.enter_subsection("Material model");prm.enter_subsection("Parameterized controls");
        kind=prm.get("Controls");const auto input=aspect::Utilities::split_string_list(prm.get("Parameters"));
        prm.leave_subsection();prm.leave_subsection();
        coefficients.assign(parameter_names().size(),0);
        if(!input.empty())
          {
            std::vector<double> values;
            for(const auto &item:input){std::size_t end=0;values.push_back(std::stod(item,&end));AssertThrow(end==item.size(),ExcMessage("Invalid material fixture parameter."));}
            set_parameters(values);
          }
      }
      std::vector<std::string> parameter_names() const override
      {
        if(kind=="density")return {"density_1","density_2"};
        if(kind=="viscosity")return {"viscosity"};
        return {"density_1","density_2","viscosity"};
      }
      std::vector<double> parameters() const override {return coefficients;}
      void set_parameters(const std::vector<double> &values) override
      {
        AssertThrow(values.size()==parameter_names().size(),ExcMessage("Material fixture parameter dimension mismatch."));
        for(const auto value:values)AssertThrow(std::isfinite(value) && std::abs(value)<=0.5,ExcMessage("Material fixture parameters must remain in the validated positive envelope [-0.5,0.5]."));
        coefficients=values;
      }
      void initialize() override
      {
        aspect::MaterialModel::Simple<dim>::initialize();
        this->get_signals().post_set_initial_state.connect([this](const aspect::SimulatorAccess<dim> &)
        {
          density=std::make_unique<Adj::Q1DensityControl<dim>>(this->get_simulator());
          const auto points=DoFTools::map_dofs_to_support_points(this->get_mapping(),density->dof_handler());
          for(unsigned int k=0;k<2;++k)
            {
              auto field=density->vector();
              for(const auto i:density->owned())field[i]=density_basis(points.at(i),k);
              field.compress(VectorOperation::insert);basis[k]=density->ghosted(field);
            }
        });
      }
      void evaluate(const aspect::MaterialModel::MaterialModelInputs<dim> &in,aspect::MaterialModel::MaterialModelOutputs<dim> &out) const override
      {
        aspect::MaterialModel::Simple<dim>::evaluate(in,out);
        for(unsigned int q=0;q<in.n_evaluation_points();++q)
          {
            auto cell=in.current_cell;double perturbation=0;
            if(density && kind!="viscosity")
              {
                if(cell.state()!=IteratorState::valid)cell=GridTools::find_active_cell_around_point(this->get_mapping(),density->dof_handler(),in.position[q]).first;
                for(unsigned int k=0;k<2;++k)perturbation+=coefficients[k]*density->sample(cell,{in.position[q]},basis[k])[0];
              }
            const auto &p=in.position[q];
            out.densities[q]=2+.1*p[0]+.07*p[1]*p[dim-1]+perturbation;
            out.viscosities[q]=1+.1*p[dim-1]*p[dim-1];
            if(kind!="density" && cell.state()==IteratorState::valid)out.viscosities[q]+=coefficients.back()*viscosity_basis(cell->center());
            out.compressibilities[q]=0;
            AssertThrow(out.densities[q]>0 && out.viscosities[q]>0,ExcMessage("Material fixture lost positivity."));
          }
      }
      std::vector<double> pullback(const Adj::ConservativeCBFControlGradients &duals,const Adj::Q1DensityControl<dim> &space) const override
      {
        std::vector<double> result(coefficients.size(),0);
        if(kind!="viscosity")
          {
            // Explicitly construct the parameter-to-Q1 map in the supplied
            // dual layout. No equality of independent global numbering is used.
            const auto points=DoFTools::map_dofs_to_support_points(this->get_mapping(),space.dof_handler());
            for(unsigned int k=0;k<2;++k)
              {
                auto direction=space.vector();
                for(const auto i:space.owned())direction[i]=density_basis(points.at(i),k);
                direction.compress(VectorOperation::insert);result[k]=duals.q1_density_dual*direction;
              }
          }
        if(kind!="density")
          for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
            result.back()+=duals.additive_viscosity_dual[cell->active_cell_index()]*viscosity_basis(cell->center());
        return result;
      }
    private:
      std::string kind="density";
      std::vector<double> coefficients;
      std::unique_ptr<Adj::Q1DensityControl<dim>> density;
      aspect::LinearAlgebra::Vector basis[2];
  };
  ASPECT_REGISTER_MATERIAL_MODEL(ParameterizedMaterial,"parameterized compressible controls","Synthetic continuous-density and P0-viscosity material implementing the framework material-parameter capability.")
}

#include <aspect/postprocess/interface.h>
#include <aspect/adjoint/operators/conventional_geoid_operator.h>
#include <aspect/geometry_model/spherical_shell.h>
#include <aspect/gravity_model/interface.h>
#include <fstream>
#include <iomanip>
namespace
{
  /** Independent truth export only; no loss, derivative or optimizer code. */
  template<int dim> class TruthCoefficients : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      std::list<std::string> required_other_postprocessors() const override
      {return {"geoid","dynamic topography","boundary densities"};}
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        const auto &shell=dynamic_cast<const aspect::GeometryModel::SphericalShell<dim>&>(this->get_geometry_model());
        Adj::ConventionalGeoidConfiguration config;config.minimum_degree=2;config.maximum_degree=4;
        config.reference_radius=shell.outer_radius();config.cmb_radius=shell.inner_radius();
        Point<dim> p;p[0]=config.reference_radius;config.surface_gravity=this->get_gravity_model().gravity_vector(p).norm();
        config.density_above=1;config.density_below=3;config.include_surface=config.include_cmb=true;
        Adj::ConventionalGeoidOperator<dim> observation(this->get_simulator(),config);
        const auto &coefficients=observation.coefficients();
        std::ofstream output(this->get_output_directory()+"truth_coefficients.txt");
        AssertThrow(output.good(),ExcMessage("Cannot write synthetic truth coefficients."));
        output<<std::setprecision(17);
        for(unsigned int i=0;i<coefficients.size();++i)output<<coefficients.cosine(i)<<' '<<coefficients.sine(i)<<'\n';
        return {"Synthetic coefficients","Exported from formal forward observation operator"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(TruthCoefficients,"material truth coefficients","Benchmark-only full-geoid truth export; no adjoint or optimization implementation.")
}
