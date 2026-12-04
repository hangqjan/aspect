/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/core/instantaneous_stokes_workflow.h>
#include <aspect/adjoint/objective/conservative_cbf_misfit.h>
namespace aspect
{
  namespace Adjoint
  {
    template<int dim> std::vector<std::string> Manager<dim>::get_native_conservative_objective_names() const
    {std::vector<std::string> names;for(const auto &entry:native_conservative_results)names.push_back(entry.first);return names;}
    template<int dim> const PreparedConservativeAdjointResult &Manager<dim>::get_native_conservative_result(const std::string &name) const
    {
      const auto entry=native_conservative_results.find(name);
      AssertThrow(entry!=native_conservative_results.end(),ExcMessage("No accepted native conservative result for objective: "+name));
      return *entry->second;
    }
    template<int dim> const Q1DensityControl<dim> &Manager<dim>::get_native_conservative_density_space() const
    {
      AssertThrow(!native_conservative_results.empty(),ExcMessage("No accepted native conservative density space is available."));
      if(!native_conservative_density_space)native_conservative_density_space=std::make_shared<Q1DensityControl<dim>>(*simulator);
      return *native_conservative_density_space;
    }
    template<int dim> const ConservativeCBFControlGradients &Manager<dim>::get_conservative_cbf_gradients() const
    {
      const auto native=native_conservative_results.find("conservative CBF misfit");
      if(native!=native_conservative_results.end())return native->second->gradients;
      return objective_manager.template get_matching_active_plugin<ConservativeCBFMisfit<dim>>().gradients();
    }
    template<int dim> const Q1DensityControl<dim> &Manager<dim>::get_conservative_cbf_density_space() const
    {
      if(native_conservative_results.count("conservative CBF misfit"))return get_native_conservative_density_space();
      return objective_manager.template get_matching_active_plugin<ConservativeCBFMisfit<dim>>().density_space();
    }
#define INSTANTIATE(dim) \
  template std::vector<std::string> Manager<dim>::get_native_conservative_objective_names() const; \
  template const PreparedConservativeAdjointResult &Manager<dim>::get_native_conservative_result(const std::string &) const; \
  template const Q1DensityControl<dim> &Manager<dim>::get_native_conservative_density_space() const; \
  template const ConservativeCBFControlGradients &Manager<dim>::get_conservative_cbf_gradients() const; \
  template const Q1DensityControl<dim> &Manager<dim>::get_conservative_cbf_density_space() const;
    ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
  }
}
