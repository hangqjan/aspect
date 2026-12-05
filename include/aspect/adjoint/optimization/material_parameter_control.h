/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_optimization_material_parameter_control_h
#define _aspect_adjoint_optimization_material_parameter_control_h

#include <aspect/adjoint/operators/conservative_cbf_controls.h>
#include <string>
#include <vector>

namespace aspect
{
  namespace Adjoint
  {
    /** Optional material-model capability for fixed-mesh instantaneous controls.
     * Parameters are finite Euclidean coordinates, with names/units defined by
     * the provider. They are NOT an FE L2 Riesz gradient. set_parameters must
     * validate the entire input before updating any material state, and must
     * not change the mesh, reference-density profile, pressure scaling, or
     * pressure/strain dependencies. Sampling at volume quadrature and boundary
     * support points must use the same physical field with a unique trace.
     *
     * pullback receives total physical coefficient DUALS (including direct
     * observation paths and the validated representative term). Return dJ/dm;
     * do not apply quadrature weights, N^T, or Riesz inversion again. The Q1
     * numbering belongs to density_space: explicitly sample/map a provider's
     * parameter basis onto that space, never assume a separate DoFHandler has
     * identical numbering. Providers own any nonlinear parameter chain rule.
     * This interface does not imply support for arbitrary material models.
     */
    template <int dim>
    class MaterialParameterControl
    {
      public:
        virtual ~MaterialParameterControl() = default;
        virtual std::vector<std::string> parameter_names() const = 0;
        virtual std::vector<double> parameters() const = 0;
        virtual void set_parameters(const std::vector<double> &parameters) = 0;
        virtual std::vector<double> pullback(
          const ConservativeCBFControlGradients &physical_duals,
          const Q1DensityControl<dim> &density_space) const = 0;
    };
  }
}
#endif
