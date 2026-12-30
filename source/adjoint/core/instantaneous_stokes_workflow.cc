/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.

  ASPECT is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2, or (at your option)
  any later version.
*/

#include <aspect/adjoint/core/instantaneous_stokes_workflow.h>
#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/simulator.h>

#include <deal.II/base/table_handler.h>

#include <algorithm>
#include <iomanip>
#include <iterator>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    InstantaneousStokesWorkflow<dim>::InstantaneousStokesWorkflow(
      Simulator<dim> &simulator_object,
      Objective::Manager<dim> &objectives)
      :
      simulator(simulator_object),
      objective_manager(objectives)
    {
      this->initialize_simulator(simulator_object);
    }



    template <int dim>
    void
    InstantaneousStokesWorkflow<dim>::validate_setup() const
    {
      using MassConservation =
        typename Parameters<dim>::Formulation::MassConservation;
      const std::vector<std::string> &objective_names =
        objective_manager.get_active_plugin_names();
      const bool uses_dynamic_topography =
        std::find(objective_names.begin(), objective_names.end(),
                  "dynamic topography") != objective_names.end();

      if (uses_dynamic_topography)
        AssertThrow(
          this->get_postprocess_manager().template has_matching_active_plugin<
          Postprocess::DynamicTopography<dim>>(),
          ExcMessage("The dynamic topography adjoint objective requires the "
                     "dynamic topography postprocessor."));

      AssertThrow(this->get_parameters().formulation_mass_conservation
                  == MassConservation::incompressible,
                  ExcMessage("The instantaneous Stokes adjoint currently supports "
                             "only incompressible mass conservation."));
      AssertThrow(!this->get_material_model().is_compressible(),
                  ExcMessage("The instantaneous Stokes adjoint currently supports "
                             "only incompressible material models."));
    }



    template <int dim>
    void
    InstantaneousStokesWorkflow<dim>::prepare_required_forward_postprocessors()
    {
      // Objectives declare data dependencies rather than invoking
      // postprocessors themselves. Execute the union once so dynamic
      // topography, boundary density, and geoid caches all correspond to the
      // same freshly accepted Stokes solution.
      const std::set<std::string> required =
        objective_manager.required_forward_postprocessors();
      if (required.empty())
        return;

      TableHandler temporary_statistics;
      simulator.postprocess_manager.execute_selected_postprocessors(required,
                                                                    temporary_statistics);
    }



    template <int dim>
    void
    InstantaneousStokesWorkflow<dim>::run(
      std::vector<std::unique_ptr<ObjectiveResult>> &objective_results,
      std::vector<std::unique_ptr<AdjointState>> &adjoint_states,
      KernelRepository<dim> &kernels,
      const bool forward_only)
    {
      validate_setup();

      // The steady computation graph is
      //
      //   parameters -> Stokes state -> required postprocessors -> J,
      //
      // and its reverse is
      //
      //   J -> objective RHS -> Stokes transpose -> volume kernels,
      //                         \-> direct postprocessor kernels.
      //
      // Every derivative below is evaluated at this newly assembled forward
      // Stokes state. Required postprocessors run before objective evaluation
      // so their cached boundary fields refer to the same state.
      {
        TimerOutput::Scope timer(this->get_computing_timer(),
                                 "Adjoint instantaneous: forward Stokes state");
        simulator.assemble_and_solve_stokes();
      }
      {
        TimerOutput::Scope timer(this->get_computing_timer(),
                                 "Adjoint instantaneous: required forward postprocessors");
        prepare_required_forward_postprocessors();
      }
      objective_manager.begin_instantaneous_evaluation();
      try
        {
          {
            TimerOutput::Scope timer(this->get_computing_timer(),
                                     "Adjoint instantaneous: forward objective");
            objective_results = objective_manager.evaluate_instantaneous_objectives();
          }
          AssertThrow(!objective_results.empty(),
                      ExcMessage("No instantaneous adjoint objective is active."));
          for (const auto &objective_result : objective_results)
            this->get_pcout() << "ASPECT_INSTANTANEOUS_OBJECTIVE name="
                              << objective_result->objective_name
                              << " value=" << std::setprecision(17)
                              << objective_result->value << std::endl;

          simulator.get_adjoint_manager().report_benchmark_memory("post_forward");

          adjoint_states.clear();
          if (forward_only)
            {
              kernels = KernelRepository<dim>();
              objective_manager.end_instantaneous_evaluation();
              return;
            }

          {
            TimerOutput::Scope timer(this->get_computing_timer(),
                                     "Adjoint instantaneous: objective derivative RHS");
            objective_manager.assemble_instantaneous_right_hand_sides(objective_results);
          }
          const auto &objectives = objective_manager.get_active_plugins();
          const auto &objective_names = objective_manager.get_active_plugin_names();
          AssertThrow(objectives.size() == objective_names.size(), ExcInternalError());
          StokesAdjointSolver<dim> stokes_solver(simulator);

          for (const auto &objective_result : objective_results)
            {
              // Match the result to the capability-bearing plugin by its stable
              // registered name. Each objective owns a distinct RHS and adjoint
              // state so kernels remain attributable when several functionals are
              // active in one run.
              const auto name = std::find(objective_names.begin(),
                                          objective_names.end(),
                                          objective_result->objective_name);
              AssertThrow(name != objective_names.end(), ExcInternalError());
              const auto objective = std::next(objectives.begin(),
                                               std::distance(objective_names.begin(), name));
              const auto *instantaneous =
                dynamic_cast<const Objective::InstantaneousInterface<dim> *>(
                  objective->get());
              AssertThrow(instantaneous != nullptr, ExcInternalError());

              auto adjoint_state = std::make_unique<AdjointState>();
              adjoint_state->objective_name = objective_result->objective_name;
              if (instantaneous->requires_physical_stokes_adjoint())
                {
                  TimerOutput::Scope timer(this->get_computing_timer(),
                                           "Adjoint instantaneous: physical Stokes adjoint");
                  stokes_solver.solve(objective_result->right_hand_side, adjoint_state->solution);
                }
              else
                {
                  // A purely explicit functional still participates in the same
                  // result/kernel pipeline. Its implicit-state derivative is
                  // exactly zero, represented by a correctly partitioned vector;
                  // direct kernels are added after the loop.
                  adjoint_state->solution.reinit(
                    this->introspection().index_sets.system_partitioning,
                    this->get_mpi_communicator());
                  adjoint_state->solution = 0.0;
                }
              adjoint_states.push_back(std::move(adjoint_state));
            }

          KernelCalculator<dim> kernel_calculator(simulator);
          // KernelCalculator contracts the physical adjoint with derivatives of
          // the Stokes residual. Objective-specific explicit paths (for example
          // density in a harmonic observation or CBF denominator) are additive
          // and are appended by the objective manager afterward.
          {
            TimerOutput::Scope timer(this->get_computing_timer(),
                                     "Adjoint instantaneous: implicit kernel");
            kernels = kernel_calculator.calculate(objective_results, adjoint_states);
          }
          {
            TimerOutput::Scope timer(this->get_computing_timer(),
                                     "Adjoint instantaneous: direct objective kernels");
            objective_manager.add_direct_kernel_contributions(kernels);
          }
          // Scalar viscosity-control covectors are deliberately emitted with
          // their physical-path names. This makes a five-control gradient
          // auditable before an optimizer is permitted to consume it.
          for (const auto &entry : kernels.viscosity_control_gradients())
            {
              this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_GRADIENT objective="
                                << entry.first.first << " path=" << entry.first.second
                                << " values=";
              for (unsigned int i = 0; i < entry.second.size(); ++i)
                this->get_pcout() << (i == 0 ? "" : ",") << entry.second[i];
              this->get_pcout() << std::endl;
            }
          for (const auto &objective_result : objective_results)
            {
              const std::vector<double> total_gradient =
                kernels.total_viscosity_control_gradient(objective_result->objective_name);
              if (!total_gradient.empty())
                {
                  this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_GRADIENT_TOTAL objective="
                                    << objective_result->objective_name << " values=";
                  for (unsigned int i = 0; i < total_gradient.size(); ++i)
                    this->get_pcout() << (i == 0 ? "" : ",") << total_gradient[i];
                  this->get_pcout() << std::endl;
                }
            }
        }
      catch (...)
        {
          objective_manager.end_instantaneous_evaluation();
          throw;
        }
      objective_manager.end_instantaneous_evaluation();
      simulator.get_adjoint_manager().report_benchmark_memory("post_reverse");
    }
  }
}

namespace aspect
{
#define INSTANTIATE(dim) \
  template class Adjoint::InstantaneousStokesWorkflow<dim>;

  ASPECT_INSTANTIATE(INSTANTIATE)

#undef INSTANTIATE
}
