/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_stokes_gauged_diagnostic_h
#define _aspect_adjoint_stokes_gauged_diagnostic_h

#include <aspect/adjoint/operators/stokes_adjoint_solver.h>

namespace aspect
{
  namespace Adjoint
  {
    struct GaugedStokesDiagnosticResult
    {
      std::vector<types::global_dof_index> free_indices;
      Vector<double> free_values;
      double gauge_multiplier;
      double relative_augmented_residual;
    };

    /** Serial tiny-system positive-seed transpose solve, diagnostic only.
     * The seed and mean functional are in the assembled scaled algebraic
     * coordinates. The mean is already condensed by E^T; F^T n_p must be one.
     * Uses analytic constant-pressure left/right modes, both checked against
     * the actual free matrix. Thus a general normalized compressible operator
     * is rejected. No production workflow calls this inverse. The supplied
     * non-owning linearization must remain valid throughout the call.
     */
    GaugedStokesDiagnosticResult solve_gauged_stokes_transpose_diagnostic(
      const AssembledStokesLinearization &linearization,
      const LinearAlgebra::BlockVector &algebraic_seed,
      const LinearAlgebra::BlockVector &pressure_mean);
  }
}
#endif
