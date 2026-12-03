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
    /** Objective-independent physical control maps: P0 eta/log eta, CG1 rho_b.
     * Reference density remains fixed. No P0/DG density trace is inferred. */
    template<int dim> class ConservativeCBFControls : public SimulatorAccess<dim>
    {
      public:
        explicit ConservativeCBFControls(const Simulator<dim> &simulator);
        const Q1DensityControl<dim> &density_space() const;
        ConservativeCBFControlGradients evaluate(const LinearAlgebra::BlockVector &positive_adjoint,
                                                 const std::vector<ConservativeCBFResult<dim>> &direct_paths) const;
      private:
        Q1DensityControl<dim> density;
    };
  }
}
#endif
