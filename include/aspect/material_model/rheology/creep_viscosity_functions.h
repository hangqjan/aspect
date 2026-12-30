/*
  Copyright (C) 2026 by the ASPECT authors.
  Licensed under the GNU GPL version 2 or later.
*/
#ifndef _aspect_creep_viscosity_functions_h
#define _aspect_creep_viscosity_functions_h

#include <aspect/material_model/rheology/diffusion_creep.h>
#include <aspect/material_model/rheology/dislocation_creep.h>

namespace aspect
{
  namespace MaterialModel
  {
    namespace Rheology
    {
      // Uncapped creep viscosities, shared by the double and AD paths.
      template <typename Number, typename Temperature, typename Parameters>
      Number diffusion_viscosity(const Number &pressure, const Temperature &temperature,
                                  const double grain_size, const Parameters &p)
      {
        using std::exp;
        return 0.5 / p.prefactor *
               exp((p.activation_energy + pressure*p.activation_volume)/(constants::gas_constant*temperature)) *
               std::pow(grain_size, p.grain_size_exponent);
      }

      template <typename Number, typename Temperature, typename Parameters>
      Number dislocation_viscosity(const Number &strain_rate, const Number &pressure,
                                    const Temperature &temperature, const Parameters &p)
      {
        using std::exp;
        using std::pow;
        return 0.5 * pow(p.prefactor,-1/p.stress_exponent) *
               exp((p.activation_energy + pressure*p.activation_volume)/(constants::gas_constant*temperature*p.stress_exponent)) *
               pow(strain_rate,(1. - p.stress_exponent)/p.stress_exponent);
      }
    }
  }
}

#endif
