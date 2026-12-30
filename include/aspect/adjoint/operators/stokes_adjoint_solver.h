/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.

  ASPECT is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2, or (at your option)
  any later version.
*/

#ifndef _aspect_adjoint_operators_stokes_adjoint_solver_h
#define _aspect_adjoint_operators_stokes_adjoint_solver_h

#include <aspect/global.h>
#include <aspect/simulator_access.h>

namespace aspect
{
  template <int dim> class Simulator;
  namespace Assemblers
  {
    template <int dim> class Manager;
  }

  namespace Adjoint
  {
    /**
     * Non-owning view of an assembled, scaled two-block Stokes linearization.
     * It expires at the next assembly, mesh/constraint change or simulator
     * destruction. Constrained dummy rows remain in matrix; free-space
     * embeddings must exclude them. This is not a gauged inverse or a
     * certificate of RHS compatibility. Shape integrals are valid only when
     * pressure_rhs_compatibility is true.
     */
    struct AssembledStokesLinearization
    {
      const LinearAlgebra::BlockSparseMatrix &matrix;
      const LinearAlgebra::BlockVector &right_hand_side;
      const LinearAlgebra::BlockVector &pressure_shape_integrals;
      const LinearAlgebra::BlockVector &linearization_point;
      const AffineConstraints<double> &constraints;
      const std::vector<IndexSet> &partitioning;
      double pressure_scaling;
      double volume;
      bool pressure_rhs_compatibility;
    };

    struct DistributedStokesTransposeDiagnostics
    {
      unsigned int iterations = 0;
      unsigned int true_residual_restarts = 0;
      double gauge_multiplier = 0.0;
      double estimated_residual = 0.0;
      double true_residual = 0.0;
      double requested_tolerance = 0.0;
    };

    /** Diagnostics of the bounded serial bordered transpose backend.
     * rhs_compatibility is the frozen prototype's border-normalized pairing
     * (B^{-T} e_last)^T rhs. It is not a general nullspace-dimension or
     * Euclidean-normalized compatibility certificate. Raw and augmented
     * residuals are separately recomputed from the original bordered matrix. */
    struct SerialStokesTransposeDiagnostics
    {
      unsigned int free_dofs = 0;
      double augmented_true_residual = 0;
      double raw_true_residual = 0;
      double rhs_compatibility = 0;
      double gauge_multiplier = 0;
    };

    /**
     * Apply the transpose of the assembled Stokes operator using ASPECT's
     * existing Stokes solver. The operation temporarily installs homogeneous
     * adjoint constraints and is strongly exception safe.
     *
     * @ingroup Adjoint
     */
    template <int dim>
    class StokesAdjointSolver : public SimulatorAccess<dim>
    {
      public:
        explicit StokesAdjointSolver(Simulator<dim> &simulator);

        /** Read-only access for assembled AMG diagnostics and transpose actions. */
        AssembledStokesLinearization assembled_linearization() const;

        /** Actual initialized terms; expires at the next assembler reset. */
        const Assemblers::Manager<dim> &assembled_stokes_terms() const;

        /** E^T times the actual surface/volume pressure-normalization mean.
         * Uses the same quadrature and measure as normalize_pressure(). */
        LinearAlgebra::BlockVector pressure_mean_functional() const;

        /**
         * Explicit assembly-only diagnostic, restricted to the existing
         * no-Advection/no-Stokes scheme and frozen Stokes-state coefficients.
         * Installs the current physical state as linearization point and
         * assembles the primal matrix/RHS, without a preconditioner or solve.
         * The caller supplies a finite positive pressure scale: the normal
         * scaling estimator intentionally returns NaN for this no-solve scheme.
         * It leaves these newly assembled primal caches in the simulator.
         * No production adjoint workflow invokes this diagnostic entry.
         */
        void assemble_for_diagnostics(const double pressure_scale);

        /** Apply the actual primal RHS compatibility map to caller-owned data. */
        void apply_primal_pressure_rhs_compatibility(LinearAlgebra::BlockVector &vector) const;

        /** Internal M2b positive-seed inverse for the conservative envelope.
         * Requires an already built primal AMG/pressure-mass preconditioner.
         * Seed and condensed mean are in assembled algebraic coordinates;
         * the mean has zero velocity part and F^T n_p=1. The returned owned
         * system vector contains E times the free adjoint, with zero other
         * fields. No primal matrix/RHS/state is overwritten. Caller output
         * is committed only after a true augmented residual certificate.
         * This does not open a production objective workflow.
         */
        DistributedStokesTransposeDiagnostics solve_conservative_transpose(
          const LinearAlgebra::BlockVector &algebraic_seed,
          const LinearAlgebra::BlockVector &pressure_mean,
          LinearAlgebra::BlockVector &adjoint,
          const double relative_tolerance = 1e-10,
          const unsigned int maximum_iterations = 2000) const;

        /** Explicit bounded backend migrated from the validated shell prototype.
         * Solves [K^T F; n_p^T/sqrt(n_pressure) 0] [psi; alpha]=[seed;0]
         * on free Stokes DoFs. Restricted to serial native 3D Q2/Q1 shells,
         * conservative continuity and homogeneous Dirichlet constraints, with
         * no constrained pressure. At most 3500 free DoFs are admitted before
         * allocating either dense matrix. No automatic backend selection or
         * distributed fallback is performed.
         *
         * Both inputs are finite owned full-system vectors in assembled
         * algebraic coordinates. The seed has zero constrained/non-Stokes
         * entries. F has only pressure entries with F^T n_p=1. Caller applies
         * normalization transpose, E^T and pressure scaling exactly once.
         * No matrix, RHS, state or solver cache is overwritten; output is
         * committed only after the original true augmented residual check.
         * This solves a bordered system, not an unreported RHS projection.
         * Raw residual/compatibility remain visible even if nonzero. It does
         * not differentiate the selected representative or enable a workflow.
         */
        SerialStokesTransposeDiagnostics solve_serial_conservative_transpose(
          const LinearAlgebra::BlockVector &algebraic_seed,
          const LinearAlgebra::BlockVector &pressure_mean,
          LinearAlgebra::BlockVector &adjoint) const;

        void
        solve(const LinearAlgebra::BlockVector &right_hand_side,
              LinearAlgebra::BlockVector &adjoint_solution,
              const LinearAlgebra::BlockVector *initial_guess = nullptr);

      private:
        Simulator<dim> &simulator;
    };
  }
}

#endif
