/*
  Copyright (C) 2026 by the authors of the ASPECT code.

  This file is part of ASPECT.

  ASPECT is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2, or (at your option)
  any later version.
*/

#ifndef _aspect_adjoint_core_simulator_state_h
#define _aspect_adjoint_core_simulator_state_h

#include <aspect/global.h>
#include <aspect/simulator_access.h>
#include <boost/signals2/connection.hpp>

#include <deal.II/lac/affine_constraints.h>

namespace aspect
{
  template <int dim>
  class Simulator;

  namespace Adjoint
  {
    /** One-shot observer for the native primal Stokes solve whose output is
     * SimulatorAccess::get_solution(). arm() is collective and must precede
     * that solve. The native signal is after physical pressure rescaling and
     * before pressure normalization. Failed solves never create a ready frame.
     * Later signals are ignored until explicitly re-armed; destruction removes
     * the observer. No forward vector or normalization offset is modified.
     *
     * Owns only the initial-denormalized and accepted pre-normalization vectors,
     * not a trajectory. Accessors require the same fixed mesh/partition, time,
     * nonlinear iteration and normalization configuration. Re-arm after any
     * mesh/mapping/state change; same-size remeshing cannot be inferred here.
     * This is not a generic observer for solve_stokes(other_solution_vector).
     */
    template<int dim> class InstantaneousStokesStateCapture : public SimulatorAccess<dim>
    {
      public:
        using Vector=LinearAlgebra::BlockVector;
        explicit InstantaneousStokesStateCapture(Simulator<dim> &simulator);
        InstantaneousStokesStateCapture(const InstantaneousStokesStateCapture &)=delete;
        InstantaneousStokesStateCapture &operator=(const InstantaneousStokesStateCapture &)=delete;
        InstantaneousStokesStateCapture(InstantaneousStokesStateCapture &&)=delete;
        InstantaneousStokesStateCapture &operator=(InstantaneousStokesStateCapture &&)=delete;
        void arm(const Vector &initial_denormalized);
        void disarm();
        bool ready() const;
        unsigned int accepted_snapshots() const;
        const Vector &initial_denormalized() const;
        const Vector &before_normalization() const;
        double estimated_residual() const;
        double requested_tolerance() const;
        double pressure_scaling() const;
      private:
        void validate_ready() const;
        Vector initial,accepted;
        boost::signals2::scoped_connection observer;
        bool armed=false,captured=false;
        unsigned int snapshots=0,timestep=0,nonlinear_iteration=0;
        double time=0,target=0,estimate=0,tolerance=0,scaling=0;
        std::string mode;
    };

    /**
     * An exception-safe guard for the mutable part of Simulator state used by
     * adjoint assembly, trajectory replay, and diagnostic perturbations.
     *
     * A number of adjoint operations temporarily install a reconstructed
     * forward state in Simulator because the existing ASPECT assembly code
     * obtains its inputs from SimulatorAccess. This class makes that mutation
     * explicit and restores the complete affected state on every exit path.
     * Keeping the restore operation in one place also prevents a newly added
     * Simulator field from being restored by one adjoint path but forgotten by
     * another.
     *
     * The guard is deliberately non-copyable and non-movable. Its lifetime
     * defines the interval during which temporary Simulator state may be
     * installed.
     *
     * @ingroup Adjoint
     */
    template <int dim>
    class ScopedSimulatorState
    {
      public:
        explicit ScopedSimulatorState(Simulator<dim> &simulator);

        ScopedSimulatorState(const ScopedSimulatorState &) = delete;
        ScopedSimulatorState &operator=(const ScopedSimulatorState &) = delete;
        ScopedSimulatorState(ScopedSimulatorState &&) = delete;
        ScopedSimulatorState &operator=(ScopedSimulatorState &&) = delete;

        /** Restore the captured state. Repeated calls have no effect. */
        void restore();

        /**
         * Keep the currently installed Simulator state when this object goes
         * out of scope. This is only appropriate when ownership of the
         * mutation has deliberately been transferred to the caller.
         */
        void release();

        ~ScopedSimulatorState() noexcept;

      private:
        Simulator<dim> &simulator;
        LinearAlgebra::BlockVector solution;
        LinearAlgebra::BlockVector old_solution;
        LinearAlgebra::BlockVector old_old_solution;
        LinearAlgebra::BlockVector current_linearization_point;
        LinearAlgebra::BlockVector system_rhs;
        AffineConstraints<double> current_constraints;
        double time;
        double time_step;
        double old_time_step;
        double pressure_normalization_adjustment;
        double pressure_scaling;
        unsigned int timestep_number;
        unsigned int nonlinear_iteration;
        unsigned int nonlinear_solver_failures;
        unsigned int linear_solver_failures;
        bool rebuild_sparsity_and_matrices;
        bool rebuild_stokes_matrix;
        bool rebuild_stokes_preconditioner;
        bool active;
    };
  }
}

#endif
