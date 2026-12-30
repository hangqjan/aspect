/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#ifndef _aspect_drucker_prager_functions_h
#define _aspect_drucker_prager_functions_h

#include <aspect/material_model/rheology/drucker_prager.h>
#include <algorithm>
#include <cmath>

namespace aspect
{
  namespace MaterialModel
  {
    namespace DruckerPragerFunctions
    {
      // Preserve the argument order of min/max: at equality the first
      // argument carries the derivative of the selected branch.
      template <typename Number>
      Number positive_pressure(const Number &pressure)
      {
        return std::max(pressure, Number(0.0));
      }

      template <int dim, typename Number, typename Parameters>
      Number yield_strength(const Number &pressure, const Parameters &p)
      {
        using std::sin;
        using std::cos;
        using Angle = decltype(p.angle_internal_friction);
        const Angle sin_phi = sin(p.angle_internal_friction);
        const Angle cos_phi = cos(p.angle_internal_friction);

        // The expression below differs from Eq. 9 of Glerum et al, 2018.
        // There are actually three different ways of choosing this parameter, which
        // correspond to the Drucker-Prager yield surface either
        // circumscribing (Glerum et al 2018), middle circumscribing or
        // inscribing the Mohr-Coulomb yield surface.
        // See for instance Owen & Hinton, Finite Elements in Plasticity, 1980.
        // Here the middle circumscribing approach is taken.
        const Angle stress_inv_part = 1. / (std::sqrt(3.0) * (3.0 + sin_phi));

        // Initial yield stress (no stabilization terms)
        Number yield_stress;
        if constexpr (dim == 3)
          yield_stress = ((6.0 * p.cohesion * cos_phi + 6.0 * pressure * sin_phi) * stress_inv_part) * p.yield_stress_prefactor;
        else
          yield_stress = (p.cohesion * cos_phi + pressure * sin_phi) * p.yield_stress_prefactor;

        return std::min(yield_stress, Number(p.max_yield_stress));
      }

      template <typename Number>
      Number plastic_viscosity(const Number &strength, const Number &rate)
      {
        return strength / (2. * rate);
      }

      // The standalone Drucker Prager model regularizes viscosity smoothly.
      template <typename Number>
      Number regularize(const Number &plastic, const double minimum, const double maximum)
      {
        return 1.0 / ((1.0 / (plastic + minimum)) + (1.0 / maximum));
      }

      // The visco-plastic model instead switches branches and clips each phase.
      template <typename Number>
      bool yielding(const Number &stress, const Number &strength)
      {
        return stress >= strength;
      }

      template <typename Number>
      Number clip(const Number &viscosity, const double minimum, const double maximum)
      {
        return std::min(std::max(viscosity, Number(minimum)), Number(maximum));
      }
    }
  }
}

#endif
