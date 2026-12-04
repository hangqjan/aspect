/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_operators_conservative_cbf_controls_h
#define _aspect_adjoint_operators_conservative_cbf_controls_h
#include <aspect/adjoint/operators/conservative_cbf.h>
#include <aspect/adjoint/operators/q1_density_control.h>
namespace aspect
{
  namespace Adjoint
  {
    struct ConservativeCBFControlGradients
    {
      Vector<double> volumes,additive_viscosity_dual,log_viscosity_dual;
      LinearAlgebra::Vector q1_density_dual,q1_density_riesz;
    };
    /** Cell-coordinate covectors of the validated, frozen weighted-pressure
     * representative viscosity correction. Only locally owned active-cell
     * entries are populated. No control basis is embedded in this result. */
    struct WeightedRepresentativeViscosityDuals
    {
      Vector<double> additive_viscosity,log_viscosity;
    };
    /** Objective-independent physical control maps: P0 eta/log eta, CG1 rho_b.
     * Reference density remains fixed. No P0/DG density trace is inferred. */
    template<int dim> class ConservativeCBFControls : public SimulatorAccess<dim>
    {
      public:
        explicit ConservativeCBFControls(const Simulator<dim> &simulator);
        const Q1DensityControl<dim> &density_space() const;
        ConservativeCBFControlGradients evaluate(const LinearAlgebra::BlockVector &positive_adjoint,
                                                 const std::vector<ConservativeCBFResult<dim>> &direct_paths) const;
        /** Existing serial-shell representative correction, separated from
         * objective/material sampling and from the solver itself. delta is
         * physical pre-normalization minus initial-denormalized state; W is
         * the actual pressure-mass constant pairing; alpha is the bordered
         * transpose multiplier. Returns per-cell integrals of
         * alpha*S*delta_p/(W*eta^2) and eta times that integrand, respectively.
         * Uses the native velocity quadrature and current linearization-point
         * material samples. Neither JxW nor pressure scaling is applied again
         * by the consumer. Recreate inputs after any assembly/state change.
         *
         * Explicitly restricted to the validated serial native 3D Q2/Q1 shell, standard non-BFBT pressure mass, fixed pressure scaling,
         * conservative continuity and unaveraged frozen material dependencies.
         * This migrates the existing partial correction; it is not a general
         * differentiated Krylov solve or normalized-mean quotient pullback.
         * Caller must retain representative-defect/tolerance diagnostics.
         * evaluate() remains unchanged and does not add this term implicitly.
         */
        WeightedRepresentativeViscosityDuals weighted_representative_viscosity_vjp(
          const LinearAlgebra::BlockVector &physical_delta,
          const double pressure_mass_sum,
          const double gauge_multiplier) const;
      private:
        Q1DensityControl<dim> density;
    };
  }
}
#endif
