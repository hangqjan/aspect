/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_density_geoid_operator_h
#define _aspect_adjoint_density_geoid_operator_h

#include <aspect/simulator_access.h>
#include <aspect/postprocess/geoid_harmonics.h>
#include <functional>

namespace aspect
{
  namespace Adjoint
  {
    /** Physical density transpose of the native, non-self-gravitating volume
     * geoid map. Reference radius, surface gravity, mesh, harmonic convention
     * and truncation are fixed. This primitive neither enables a workflow nor
     * differentiates a material law, boundary topography, or self-gravity.
     *
     * Covectors include volume JxW and use the native density-geoid quadrature.
     * Sampling/pullback into Q1, P0 or another validated control space belongs
     * to the consumer. In particular, P0 cell averages are not Q1 derivatives.
     */
    template <int dim>
    class DensityGeoidOperator : public SimulatorAccess<dim>
    {
      public:
        explicit DensityGeoidOperator(const Simulator<dim> &simulator);

        using Consumer = std::function<void(
                          const typename DoFHandler<dim>::active_cell_iterator &,
                          const std::vector<Point<dim>> &,
                          const std::vector<double> &)>;

        /** Stream one cell at a time; the consumer must not retain references
         * to the points or sample covectors beyond this callback. The seed
         * uses the native replicated coefficient layout. No projection,
         * normalization, control-space mass inverse, or additional JxW is
         * applied by this operation.
         */
        void for_each_density_covector(
          const Postprocess::SphericalHarmonicCoefficients &coefficient_seed,
          const double reference_radius,
          const double surface_gravity,
          const Consumer &consume) const;
    };
  }
}
#endif
