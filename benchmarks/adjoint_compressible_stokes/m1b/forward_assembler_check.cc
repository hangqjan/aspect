/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#include <aspect/adjoint/operators/stokes_coefficient_vjp.h>
#include <aspect/material_model/simple.h>
#include <aspect/simulator.h>
#include <aspect/simulator/assemblers/stokes.h>

#include <deal.II/base/quadrature_lib.h>

#include <cmath>

namespace
{
  template <int dim>
  aspect::Assemblers::Manager<dim> *&active_assemblers()
  {
    static aspect::Assemblers::Manager<dim> *manager = nullptr;
    return manager;
  }

  /** Mechanical fixture: compressible stress, frozen full buoyancy density. */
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
        aspect::MaterialModel::Simple<dim>::evaluate(in, out);
        for (unsigned int q = 0; q < in.n_evaluation_points(); ++q)
          {
            out.viscosities[q] = 1.0;
            out.densities[q] = 1.0;
            out.compressibilities[q] = 0.2;
          }
      }
  };

  ASPECT_REGISTER_MATERIAL_MODEL(FrozenMaterial, "m1b frozen mechanical material",
                                 "Test-only frozen coefficients for a local assembler VJP audit.")

  template <int dim>
  void remember_assemblers(const aspect::SimulatorAccess<dim> &,
                           aspect::Assemblers::Manager<dim> &manager)
  {
    active_assemblers<dim>() = &manager;
  }

  template <int dim>
  void check_forward_assemblers(const aspect::SimulatorAccess<dim> &simulator,
                                const unsigned int, const unsigned int,
                                const dealii::SolverControl &, const dealii::SolverControl &)
  {
    using namespace aspect;
    using namespace aspect::Adjoint;
    const auto &manager = *active_assemblers<dim>();
    StokesCoefficientPullback<dim> pullback(manager, {}, standard_stokes_coefficient_derivatives<dim>());
    const auto &fe = simulator.get_fe();
    const auto &introspection = simulator.introspection();
    std::vector<unsigned int> stokes_indices;
    for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
      if (introspection.is_stokes_component(fe.system_to_component_index(i).first))
        stokes_indices.push_back(i);
    const unsigned int n = stokes_indices.size();
    const QGauss<dim> quadrature(3);
    const QGauss<dim-1> face_quadrature(3);
    const bool reference_profile = simulator.get_parameters().formulation_mass_conservation
                                   == Parameters<dim>::Formulation::MassConservation::implicit_reference_density_profile;
    aspect::internal::Assembly::Scratch::StokesSystem<dim> scratch(
      fe, simulator.get_mapping(), quadrature, face_quadrature,
      update_values | update_gradients | update_quadrature_points | update_JxW_values,
      update_values, simulator.n_compositional_fields(), n, false, reference_profile, true, false, false);

    unsigned int local_comparisons = 0;
    double local_error = 0.0;
    for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          scratch.reinit(cell);
          const auto &values = scratch.finite_element_values;
          std::vector<StokesCoefficientPoint<dim>> points(quadrature.size());
          std::vector<StokesResidualCotangent<dim>> seeds(quadrature.size());
          std::vector<double> eta(quadrature.size()), density(quadrature.size());
          Vector<double> state(n), dual(n);
          for (unsigned int i = 0; i < n; ++i)
            {
              state[i] = std::sin(0.7*(i+1));
              dual[i] = std::cos(0.31*(i+2));
            }
          for (unsigned int q = 0; q < quadrature.size(); ++q)
            {
              auto &point = points[q];
              point.JxW = values.JxW(q);
              point.gravity = simulator.get_gravity_model().gravity_vector(values.quadrature_point(q));
              point.reference_density = 3.0 + 0.1*q;
              point.reference_density_depth_derivative = 0.4 + 0.03*q;
              eta[q] = 1.7 + 0.3*std::sin(q+1);
              density[q] = 2.2 + 0.1*std::cos(q+1);
              for (unsigned int i = 0; i < n; ++i)
                {
                  const unsigned int j = stokes_indices[i];
                  const auto phi = values[introspection.extractors.velocities].value(j,q);
                  const auto epsilon = values[introspection.extractors.velocities].symmetric_gradient(j,q);
                  const double divergence = values[introspection.extractors.velocities].divergence(j,q);
                  point.velocity += state[i]*phi;
                  point.strain_rate += state[i]*epsilon;
                  point.divergence += state[i]*divergence;
                  seeds[q].velocity += dual[i]*phi;
                  seeds[q].strain_rate += dual[i]*epsilon;
                  seeds[q].divergence += dual[i]*divergence;
                  seeds[q].pressure += dual[i]*values[introspection.extractors.pressure].value(j,q);
                }
            }
          MaterialModelOutputAdjoints<dim> material(quadrature.size());
          StokesReferenceSampleAdjoints reference(quadrature.size());
          pullback.add(manager, {}, {points,seeds,simulator.get_pressure_scaling(),StokesCoefficientSampling::unaveraged},
                       material, reference);
          std::vector<double> log_seed(quadrature.size());
          add_log_viscosity_pullback(eta, material, log_seed);

          // Execute the actual initialized forward objects on detached scratch
          // and copy data. No production matrix, RHS or solution is modified.
          const auto evaluate = [&](const unsigned int control, const double h)
          {
            aspect::internal::Assembly::Scratch::StokesSystem<dim> trial(scratch);
            trial.reinit(cell);
            aspect::internal::Assembly::CopyData::StokesSystem<dim> data(n, false);
            for (unsigned int q = 0; q < quadrature.size(); ++q)
              {
                const double direction = 0.3 + 0.05*std::sin(0.8*(q+1));
                trial.material_model_outputs.viscosities[q] = eta[q] + (control == 0 ? h *direction : 0.0);
                if (control == 4)
                  trial.material_model_outputs.viscosities[q] = eta[q]*std::exp(h*direction);
                trial.material_model_outputs.densities[q] = density[q] + (control == 1 ? h *direction : 0.0);
                if (reference_profile)
                  {
                    trial.reference_densities[q] = points[q].reference_density + (control == 2 ? h *direction : 0.0);
                    trial.reference_densities_depth_derivative[q] = points[q].reference_density_depth_derivative
                                                                    + (control == 3 ? h *direction : 0.0);
                  }
              }
            for (const auto &assembler : manager.stokes_system)
              if (typeid(*assembler) != typeid(Assemblers::StokesPressureRHSCompatibilityModification<dim>))
                assembler->execute(trial, data);
            Vector<double> residual(n);
            data.local_matrix.vmult(residual,state);
            residual -= data.local_rhs;
            return dual*residual;
          };
          for (unsigned int control = 0; control < 5; ++control)
            {
              double predicted = 0.0;
              for (unsigned int q = 0; q < quadrature.size(); ++q)
                {
                  const double direction = 0.3 + 0.05*std::sin(0.8*(q+1));
                  if (control == 0) predicted += material.viscosities[q]*direction;
                  if (control == 1) predicted += material.densities[q]*direction;
                  if (control == 2) predicted += reference.densities[q]*direction;
                  if (control == 3) predicted += reference.depth_derivatives[q]*direction;
                  if (control == 4) predicted += log_seed[q]*direction;
                }
              const double h = 2.e-4;
              const double observed = (evaluate(control,h)-evaluate(control,-h))/(2*h);
              const double error = std::abs(observed-predicted)/(1.0+std::abs(predicted));
              AssertThrow(error < 2.e-7, ExcMessage("Actual forward assembler coefficient VJP check failed: "
                                                    + std::to_string(error)));
              local_error = std::max(local_error,error);
              ++local_comparisons;
            }
        }
    const auto communicator = simulator.get_mpi_communicator();
    const unsigned int comparisons = dealii::Utilities::MPI::sum(local_comparisons,communicator);
    const double error = dealii::Utilities::MPI::max(local_error,communicator);
    AssertThrow(comparisons > 0, dealii::ExcMessage("No local assembler VJP checks executed."));
    simulator.get_pcout() << "M1b actual forward assemblers verified: dim=" << dim
                          << " reference=" << reference_profile << " comparisons=" << comparisons
                          << " max_scaled_error=" << error
                          << " pressure_scaling=" << simulator.get_pressure_scaling() << std::endl;
  }

  template <int dim>
  void connect(aspect::SimulatorSignals<dim> &signals)
  {
    signals.set_assemblers.connect(&remember_assemblers<dim>);
    signals.post_stokes_solver.connect(&check_forward_assemblers<dim>);
    // Non-unit row/unknown scaling exposes missing or duplicated s_p factors.
    signals.modify_pressure_scaling.connect([](const double, const double, const double)
    {
      return 2.3;
    });
  }

  ASPECT_REGISTER_SIGNALS_CONNECTOR(connect<2>,connect<3>)
}
