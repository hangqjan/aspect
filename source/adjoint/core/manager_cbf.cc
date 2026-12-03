/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/objective/conservative_cbf_misfit.h>
namespace aspect
{
  namespace Adjoint
  {
    template<int dim> const ConservativeCBFControlGradients &Manager<dim>::get_conservative_cbf_gradients() const
    {
      return objective_manager.template get_matching_active_plugin<ConservativeCBFMisfit<dim>>().gradients();
    }
    template<int dim> const Q1DensityControl<dim> &Manager<dim>::get_conservative_cbf_density_space() const
    {
      return objective_manager.template get_matching_active_plugin<ConservativeCBFMisfit<dim>>().density_space();
    }
#define INSTANTIATE(dim) \
  template const ConservativeCBFControlGradients &Manager<dim>::get_conservative_cbf_gradients() const; \
  template const Q1DensityControl<dim> &Manager<dim>::get_conservative_cbf_density_space() const;
    ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
  }
}
