/*
  Copyright (C) 2026 by the ASPECT authors.
  Licensed under the GNU GPL version 2 or later.
*/
#ifndef _aspect_visco_plastic_vjp_h
#define _aspect_visco_plastic_vjp_h

#include <aspect/newton.h>
#include <array>

namespace aspect
{
  namespace MaterialModel
  {
    /** Request this instead of MaterialModelDerivatives for a pointwise
     * viscosity pullback at fixed composition and weakening history.
     * Each entry represents one composition, starting with background.
     * Units follow the input file (in particular degrees, not radians).
     */
    template <int dim>
    class ViscoPlasticDerivatives : public MaterialModelDerivatives<dim>
    {
      public:
        enum Parameter {cohesion, friction_degrees, diffusion_A, diffusion_E, diffusion_V,
                        dislocation_A, dislocation_E, dislocation_V, count};
        using Parameters = std::array<double,count>;
        struct Dual
        {
          double pressure;
          SymmetricTensor<2,dim> strain_rate;
          double temperature;
          std::vector<Parameters> parameters;
        };

        explicit ViscoPlasticDerivatives(const unsigned int n)
          : MaterialModelDerivatives<dim>(n), temperature(n), parameters(n)
        {}

        // The caller includes the integration weight and sign in seed.
        Dual pullback(const unsigned int q, const double seed) const
        {
          AssertThrow(!parameters.at(q).empty() && std::isfinite(seed),
                      ExcMessage("Missing viscosity derivatives or invalid seed."));
          Dual result{seed*this->viscosity_derivative_wrt_pressure[q],
                      seed*this->viscosity_derivative_wrt_strain_rate[q],
                      seed*temperature[q],parameters[q]};
          for (auto &composition : result.parameters)
            for (double &value : composition)
              value *= seed;
          return result;
        }

        std::vector<double> temperature;
        std::vector<std::vector<Parameters>> parameters;
    };
  }
}
#endif
