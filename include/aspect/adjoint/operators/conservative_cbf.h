/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_operators_conservative_cbf_h
#define _aspect_adjoint_operators_conservative_cbf_h
#include <aspect/simulator_access.h>
#include <aspect/postprocess/forward_boundary_reduced_stress.h>
namespace aspect
{
  namespace Adjoint
  {
    /** Weighted physical material-output covectors. Iterator lifetime is the
     * current fixed mesh. Volume and boundary paths stay separate until the
     * chosen control-space pullback. Never reinterpret support rho as P0. */
    template<int dim> struct CBFMaterialCovectors
    {
      typename DoFHandler<dim>::active_cell_iterator cell;
      std::vector<Point<dim>> volume_points,support_points;
      std::vector<double> viscosity,volume_density,support_density;
    };
    template<int dim> struct ConservativeCBFResult
    {
      /** Owned, unconstrained positive physical-state dual. Apply E^T and
       * physical-to-algebraic pressure scaling exactly once at solve entry. */
      LinearAlgebra::BlockVector physical_state_dual;
      std::vector<CBFMaterialCovectors<dim>> material;
      double exterior_density_dual=0;
      double maximum_total_density_trace_range=0;
      double minimum_active_mass=0;
      /** Maximum native nodal replay discrepancy (shell write-map audit). */
      double native_replay_error=0;
      unsigned int unique_support_nodes=0;
    };
    template<int dim> class ConservativeCBF : public SimulatorAccess<dim>
    {
      public:
        explicit ConservativeCBF(const Simulator<dim> &simulator);
        /** bar_h is an owned full-system nodal dual in temperature components.
         * Reads the actual native CBF cache. Rejects inconsistent total density
         * traces; P0/DG density-denominator controls are not supplied by this API.
         * Native Box keeps its validated Cartesian path. Uniform native shells
         * replay the actual insert writer map at a fixed MPI partition; no
         * cross-partition invariance is promised. Top/bottom cell layers must
         * be distinct. Mesh, mapping, material dependencies and gravity are
         * frozen; the native postprocessor cache must match the current state.
         * No projection or forward/cache mutation is performed. */
        ConservativeCBFResult<dim> apply(const LinearAlgebra::BlockVector &bar_h,
                                         Postprocess::DynamicTopographyBoundary boundary) const;
        /** Transpose the Gauss-face projection of -t_CBF.n - mean(p).
         * This path uses no height interpolation or density denominator. */
        ConservativeCBFResult<dim>
        apply_reduced_stress(const Postprocess::SphericalHarmonicCoefficients &seed,
                             Postprocess::DynamicTopographyBoundary boundary,
                             double radius) const;
      private:
        ConservativeCBFResult<dim> apply_native_shell(const LinearAlgebra::BlockVector *bar_h,
                                                      Postprocess::DynamicTopographyBoundary boundary,
                                                      const Postprocess::SphericalHarmonicCoefficients *stress,
                                                      double radius) const;
    };
  }
}
#endif
