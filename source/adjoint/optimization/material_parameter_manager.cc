/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/core/instantaneous_stokes_workflow.h>
#include <aspect/adjoint/core/simulator_state.h>
#include <aspect/adjoint/optimization/material_parameter_control.h>
#include <aspect/simulator.h>
#include <cmath>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    std::pair<double,std::vector<double>>
    Manager<dim>::evaluate_native_material_parameters(const std::vector<double> &parameters,
                                                      const bool keep_state)
    {
      if (nonlinear_material_control_enabled())
        {
          // Apply the prior once, after combining all observation paths.
          // Trial evaluations and the final fresh evaluation share this map.
          auto result=evaluate_visco_plastic_parameters(parameters,keep_state);
          const double alpha=material_parameter_optimization.vp_control_penalty;
          if (alpha>0.)
            for (unsigned int i=0;i<parameters.size();++i)
              {
                result.first+=.5*alpha*parameters[i]*parameters[i];
                result.second.at(i)+=alpha*parameters[i];
              }
          return result;
        }
      AssertThrow(use_serial_native_stokes && frozen_native_material_state,
                  ExcMessage("Material parameter evaluation requires the frozen serial native backend."));
      auto *control = dynamic_cast<MaterialParameterControl<dim> *>(simulator->material_model.get());
      AssertThrow(control != nullptr, ExcMessage("Material model lacks MaterialParameterControl capability."));
      const auto previous = control->parameters();
      AssertThrow(parameters.size() == previous.size() && !parameters.empty(),
                  ExcMessage("Material parameter dimension mismatch."));
      for (const double value : parameters)
        AssertThrow(std::isfinite(value), ExcMessage("Material parameters must be finite."));
      ScopedSimulatorState restore(*simulator);
      try
        {
          control->set_parameters(parameters);
          // Material coefficients changed independently of Stokes state. Native
          // dependence flags therefore cannot infer the need for reassembly.
          simulator->rebuild_stokes_matrix = true;
          simulator->rebuild_stokes_preconditioner = true;
          native_conservative_results.clear();
          native_conservative_density_space.reset();
          InstantaneousStokesWorkflow<dim>(*simulator,objective_manager,true,true,native_pressure_scaling)
            .run(objective_results,adjoint_states,kernels,&native_conservative_results);
          AssertThrow(native_conservative_results.size() == 1 && objective_results.size() == 1,
                      ExcMessage("Material parameter optimization requires exactly one scalar objective."));
          const auto &result = *native_conservative_results.begin()->second;
          auto gradient = control->pullback(result.gradients,get_native_conservative_density_space());
          AssertThrow(gradient.size() == parameters.size() && std::isfinite(objective_results.front()->value),
                      ExcMessage("Material pullback dimension or objective is invalid."));
          for (const double value : gradient)
            AssertThrow(std::isfinite(value), ExcMessage("Material pullback must be finite."));
          const double value = objective_results.front()->value;
          if (keep_state)
            restore.release();
          else
            control->set_parameters(previous);
          return {value,std::move(gradient)};
        }
      catch (...)
        {
          control->set_parameters(previous);
          native_conservative_results.clear();
          native_conservative_density_space.reset();
          objective_results.clear();adjoint_states.clear();kernels=KernelRepository<dim>();
          throw;
        }
    }
  }
#define INSTANTIATE(dim) template std::pair<double,std::vector<double>> Adjoint::Manager<dim>::evaluate_native_material_parameters(const std::vector<double> &,bool);
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}
