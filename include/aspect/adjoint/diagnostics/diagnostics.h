/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.

  ASPECT is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2, or (at your option)
  any later version.
*/

#ifndef _aspect_adjoint_diagnostics_diagnostics_h
#define _aspect_adjoint_diagnostics_diagnostics_h

#include <aspect/advection_field.h>
#include <aspect/adjoint/operators/advection_adjoint_calculator.h>
#include <aspect/adjoint/time_dependent/trajectory_store.h>
#include <aspect/simulator_access.h>

#include <map>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim> class Manager;

    namespace Diagnostics
    {
      /**
       * Test-driver access to perturbing reduced-control checks.
       *
       * These operations restore or rerun the forward model and therefore do
       * not belong to the public production facade. Keeping them behind this
       * adapter makes their side effects explicit to a test driver.
       *
       * @ingroup Adjoint
       */
      template <int dim>
      class InitialTemperatureOptimizationChecks
      {
        public:
          explicit InitialTemperatureOptimizationChecks(
            ::aspect::Adjoint::Manager<dim> &manager);

          void reuse() const;
          void single_evaluation() const;
          void taylor() const;
          void initialization_stage(const unsigned int stage) const;

        private:
          ::aspect::Adjoint::Manager<dim> &manager;
      };

      /**
       * Test-driver access to perturbing and high-cost checks for the
       * advection transpose. Keeping this adapter in Diagnostics prevents the
       * production operator from exposing a public family of run_* methods.
       *
       * @ingroup Adjoint
       */
      template <int dim>
      class AdvectionOperatorChecks
      {
        public:
          explicit AdvectionOperatorChecks(AdvectionAdjointCalculator<dim> &calculator);

          void velocity_transpose(const AdvectionField &advection_field,
                                  const ForwardStateView<dim> &snapshot,
                                  const LinearAlgebra::BlockVector &current_field_adjoint,
                                  const double epsilon) const;

          void transposed_constraints(const AdvectionField &advection_field,
                                      const ForwardStateView<dim> &snapshot,
                                      const LinearAlgebra::BlockVector &current_field_adjoint) const;

          void artificial_viscosity_coefficient_seed(
            const AdvectionField &advection_field,
            const ForwardStateView<dim> &snapshot,
            const LinearAlgebra::BlockVector &current_field_adjoint,
            const double epsilon) const;

          void artificial_viscosity_estimator_transpose(
            const AdvectionField &advection_field,
            const ForwardStateView<dim> &snapshot,
            const double epsilon) const;

          void local_entropy_residual_transpose(const AdvectionField &advection_field,
                                                const ForwardStateView<dim> &snapshot,
                                                const double epsilon) const;

          void global_entropy_denominator_scalar(const AdvectionField &advection_field,
                                                 const ForwardStateView<dim> &snapshot,
                                                 const double epsilon) const;

          void global_entropy_variation_transpose(const AdvectionField &advection_field,
                                                  const ForwardStateView<dim> &snapshot,
                                                  const double epsilon) const;

        private:
          AdvectionAdjointCalculator<dim> &calculator;
      };

      /**
       * Central entry point for lightweight, non-perturbing adjoint runtime
       * diagnostics. Numerical differentiation and transpose checks belong in
       * test drivers and are intentionally not part of this interface.
       *
       * @ingroup Adjoint
       */
      template <int dim>
      class Manager : public SimulatorAccess<dim>
      {
        public:
          /** Enable or disable rank-local memory checkpoints. */
          void
          set_output_memory_checkpoints(const bool enabled);

          /** Enable or disable the terminal advection-seed diagnostic output. */
          void
          set_output_terminal_seed_diagnostics(const bool enabled);

          /** Return whether terminal advection-seed diagnostics are enabled. */
          bool
          output_terminal_seed_diagnostics_enabled() const;

          /** Reset the opt-in terminal-objective evaluation counter. */
          void
          begin_terminal_seed_diagnostics();

          /** Record the return from the existing terminal objective evaluation. */
          void
          record_terminal_objective_evaluation();

          /**
           * Write a read-only snapshot of an already assembled terminal
           * advection seed. This routine never evaluates an objective or
           * changes the supplied vector.
           */
          void
          report_terminal_seed(
            const AdvectionField &advection_field,
            const std::map<std::string, double> &terminal_objective_values,
            const LinearAlgebra::BlockVector &seed) const;

          /** Report durable trajectory storage and the active replay cache. */
          void
          report_trajectory(
            const TrajectoryStore &trajectory,
            const std::string &stage,
            const std::size_t local_cache_memory,
            const std::size_t local_current_record_memory,
            const unsigned int stokes_recovery_solves,
            const unsigned int sparse_peak_window_state_count,
            const unsigned int sparse_replay_transition_count,
            const unsigned int sparse_restart_replay_transition_count) const;

          /** Emit one allocation-free, rank-local memory checkpoint. */
          void
          report_memory_checkpoint(
            const std::string &stage,
            const LinearAlgebra::BlockVector &state,
            const std::size_t reverse_cache_size) const;

          /**
           * Emit a collective MPI memory summary reporting VmHWM (max per rank
           * and sum of per-rank peaks), simultaneous VmRSS (max per rank and
           * aggregate sum), and VmPeak (max per rank).
           */
          void
          report_benchmark_memory(const std::string &stage) const;

        private:
          bool output_memory_checkpoints = false;
          bool output_terminal_seed_diagnostics = false;
          unsigned int terminal_objective_evaluation_count = 0;
      };
    }
  }
}

#endif
