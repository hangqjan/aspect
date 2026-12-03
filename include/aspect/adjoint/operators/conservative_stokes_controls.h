/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_operators_conservative_stokes_controls_h
#define _aspect_adjoint_operators_conservative_stokes_controls_h
#include <aspect/simulator_access.h>
namespace aspect
{
  namespace Adjoint
  {
    /** Cellwise P0 coordinate duals, indexed by locally active cell index.
     * Only locally owned entries are populated. L2 Riesz values are dual/volume.
     * Log viscosity is differentiated pointwise before cell integration.
     * These independent physical controls hold the reference profile fixed;
     * they do not imply a material-input or reference-parameter chain rule. */
    struct ConservativeStokesControlDuals
    {
      Vector<double> volumes,additive_viscosity,log_viscosity,buoyancy_density;
    };
    template <int dim>
    class ConservativeStokesControls : public SimulatorAccess<dim>
    {
      public:
        explicit ConservativeStokesControls(const Simulator<dim> &simulator);
        /** psi is the positive algebraic residual cotangent, K^T psi=J_x. */
        ConservativeStokesControlDuals evaluate(const LinearAlgebra::BlockVector &psi) const;
    };
  }
}
#endif
