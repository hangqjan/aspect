/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include "manufactured.h"
#include <aspect/material_model/simple.h>
#include <aspect/postprocess/interface.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <deal.II/base/quadrature_lib.h>
#include <fstream>
#include <iomanip>
#include <cstdlib>

namespace
{
  double beta()
  {
    const auto value=std::getenv("ACCEPTANCE_BETA");
    return value ? std::stod(value) : .8;
  }
  template <int dim>
  class ManufacturedMaterial : public aspect::MaterialModel::Simple<dim>
  {
    public:
      bool is_compressible() const override
      {
        return true;
      }
      void evaluate(const aspect::MaterialModel::MaterialModelInputs<dim> &in,
                    aspect::MaterialModel::MaterialModelOutputs<dim> &out) const override
      {
        aspect::MaterialModel::Simple<dim>::evaluate(in,out);
        for (unsigned int q=0; q<in.n_evaluation_points(); ++q)
          {
            out.viscosities[q]=1;
            out.densities[q]=manufactured::density(in.position[q][0],in.position[q][dim-1],beta());
            out.compressibilities[q]=0;
          }
      }
  };
  ASPECT_REGISTER_MATERIAL_MODEL(ManufacturedMaterial,"conservative acceptance manufactured",
                                 "Frozen manufactured mass-flux solution; vertical forcing only.")

  template <int dim>
  class FrozenMaterial : public aspect::MaterialModel::Simple<dim>
  {
    public:
      bool is_compressible() const override
      {
        return true;
      }
      void evaluate(const aspect::MaterialModel::MaterialModelInputs<dim> &in,
                    aspect::MaterialModel::MaterialModelOutputs<dim> &out) const override
      {
        aspect::MaterialModel::Simple<dim>::evaluate(in,out);
        const auto setting=std::getenv("M2A_LOAD");
        const double amplitude=setting ? std::stod(setting) : .1;
        for (unsigned int q=0; q<in.n_evaluation_points(); ++q)
          {
            const auto &p=in.position[q];
            out.viscosities[q]=1+.2*std::cos(2*dealii::numbers::PI*p[0])*std::sin(dealii::numbers::PI*p[dim-1]);
            out.densities[q]=1+amplitude*(std::sin(2*dealii::numbers::PI*p[0])+.7*std::cos(2*dealii::numbers::PI*p[0]))*std::sin(dealii::numbers::PI*p[dim-1]);
            out.compressibilities[q]=0;
          }
      }
  };
  ASPECT_REGISTER_MATERIAL_MODEL(FrozenMaterial,"conservative acceptance frozen","Frozen coefficients matching the earlier compatibility study.")

  template <int dim>
  class Errors : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(dealii::TableHandler &) override
      {
        using namespace dealii;
        const auto &intro=this->introspection();
        const auto &fe=this->get_fe();
        QGauss<dim> quadrature(6);
        FEValues<dim> values(this->get_mapping(),fe,quadrature,update_values|update_gradients|update_quadrature_points|update_JxW_values);
        std::vector<Tensor<1,dim>> u(quadrature.size());
        std::vector<Tensor<2,dim>> grad(quadrature.size());
        std::vector<double> p(quadrature.size());
        double eu=0,ep=0,mass=0,normal=0,integral=0;
        for (const auto &cell : this->get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              values.reinit(cell);
              values[intro.extractors.velocities].get_function_values(this->get_solution(),u);
              values[intro.extractors.velocities].get_function_gradients(this->get_solution(),grad);
              values[intro.extractors.pressure].get_function_values(this->get_solution(),p);
              for (unsigned int q=0; q<quadrature.size(); ++q)
                {
                  const auto point=values.quadrature_point(q);
                  Tensor<1,dim> exact;
                  exact[0]=manufactured::ux(point[0],point[dim-1],beta());
                  exact[dim-1]=manufactured::uz(point[0],point[dim-1],beta());
                  const double dp=p[q]-manufactured::pressure(point[0],point[dim-1],beta());
                  const double normalized=trace(grad[q])-beta()*u[q][dim-1];
                  const double conservative=std::exp(beta()*(1-point[dim-1]))*normalized;
                  eu+=(u[q]-exact).norm_square()*values.JxW(q);
                  ep+=dp*dp*values.JxW(q);
                  mass+=conservative*conservative*values.JxW(q);
                  normal+=normalized*normalized*values.JxW(q);
                  integral+=conservative*values.JxW(q);
                }
            }
        const auto comm=this->get_mpi_communicator();
        const double ue=std::sqrt(Utilities::MPI::sum(eu,comm)),pe=std::sqrt(Utilities::MPI::sum(ep,comm));
        const double mass_error=std::sqrt(Utilities::MPI::sum(mass,comm)),normal_error=std::sqrt(Utilities::MPI::sum(normal,comm)),mass_integral=Utilities::MPI::sum(integral,comm);
        if (Utilities::MPI::this_mpi_process(comm)==0)
          {
            std::ofstream out(this->get_output_directory()+"manufactured_errors.json");
            out<<std::setprecision(17)<<"{\"velocity_l2\":"<<ue<<",\"pressure_l2\":"<<pe
               <<",\"mass_divergence_l2\":"<<mass_error
               <<",\"normalized_divergence_l2\":"<<normal_error
               <<",\"integrated_mass_divergence\":"<<mass_integral<<"}\n";
          }
        return {"Manufactured velocity/pressure error",std::to_string(ue)+" / "+std::to_string(pe)};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(Errors,"conservative manufactured errors","Independent high-quadrature errors against a mass-flux manufactured solution.")
}
