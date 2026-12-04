/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_conventional_geoid_operator_h
#define _aspect_adjoint_conventional_geoid_operator_h
#include <aspect/adjoint/operators/conservative_cbf.h>
#include <aspect/postprocess/geoid_harmonics.h>
#include <array>

namespace aspect
{
  namespace Adjoint
  {
    /** Fixed parameters of the conventional, non-self-gravitating observation.
     * Exterior densities affect harmonic sheet contrasts, independently of
     * the exterior densities configured in native CBF. The caller must choose
     * consistent physical parameters when composing the two operators. */
    struct ConventionalGeoidConfiguration
    {
      unsigned int minimum_degree=0, maximum_degree=0;
      double reference_radius=0, cmb_radius=0, surface_gravity=0;
      double density_above=0, density_below=0;
      bool include_surface=false, include_cmb=false;
    };

    template<int dim> struct ConventionalGeoidCovectors
    {
      /** Owned physical nodal duals in the temperature carrier, surface then
       * CMB. Disabled paths contain zero vectors. These are inputs to CBF VJP,
       * not Stokes right-hand sides. */
      std::array<LinearAlgebra::BlockVector,2> topography;
      /** Volume density and boundary-average density sample covectors include
       * JxW. Boundary samples use support_points for the existing control-space
       * sampler, but are face quadrature points, not CBF denominator nodes. */
      std::vector<CBFMaterialCovectors<dim>> material;
      std::array<double,2> density_contrast={{0,0}};
    };

    /** Fixed-state snapshot of the native conventional geoid composition.
     * Reuses native harmonic analysis and its transpose, with the separate
     * native BoundaryDensities quadrature for face-average-density derivatives.
     * Construct after updating native postprocessor caches; destroy/recreate
     * after any state, material, mesh, mapping or configuration change.
     * All construction/actions are collective and seeds use replicated native
     * harmonic layout. Radius/gravity/mesh/material-state dependencies are
     * frozen; this class does not differentiate a material law, CBF, pressure
     * normalization, constraints, a solver, an objective loss, or self-gravity.
     * The caller composes topography seeds with ConservativeCBF, then merges
     * material covectors through the existing control-space pullback.
     */
    template<int dim> class ConventionalGeoidOperator : public SimulatorAccess<dim>
    {
      public:
        ConventionalGeoidOperator(const Simulator<dim> &simulator,
                                  const ConventionalGeoidConfiguration &configuration);
        const Postprocess::SphericalHarmonicCoefficients &coefficients() const;
        ConventionalGeoidCovectors<dim> vjp(
          const Postprocess::SphericalHarmonicCoefficients &coefficient_seed) const;
      private:
        ConventionalGeoidConfiguration config;
        Postprocess::SphericalHarmonicCoefficients total;
        std::array<Postprocess::SphericalHarmonicCoefficients,2> boundary;
        std::array<double,2> contrasts={{0,0}};
    };
  }
}
#endif
