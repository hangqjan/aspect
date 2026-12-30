/*
  Copyright (C) 2015 - 2023 by the authors of the ASPECT code.

  This file is part of ASPECT.

  ASPECT is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2, or (at your option)
  any later version.

  ASPECT is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with ASPECT; see the file LICENSE.  If not see
  <http://www.gnu.org/licenses/>.
*/


#include <aspect/material_model/drucker_prager.h>
#include <aspect/material_model/rheology/drucker_prager_functions.h>
#include <aspect/utilities.h>
#include <aspect/newton.h>
#ifdef DEAL_II_TRILINOS_WITH_SACADO
#  include <aspect/material_model/rheology/viscosity_ad.h>
#endif


namespace aspect
{
  namespace MaterialModel
  {

#ifdef DEAL_II_TRILINOS_WITH_SACADO
    namespace
    {
      // One forward sweep for pressure and all independent strain entries.
      // Return the primal value as well, so SFad can skip the double evaluation.
      template <typename Number, int dim>
      double sacado_viscosity_derivatives(const double pressure,
                                        const SymmetricTensor<2,dim> &strain,
                                        const Rheology::DruckerPragerParameters &parameters,
                                        const double minimum, const double maximum,
                                        const bool use_reference_rate, const double reference_rate,
                                        double &dp, SymmetricTensor<2,dim> &de)
      {
        namespace DP = DruckerPragerFunctions;
        const Number p(ViscosityAD::directions<dim>,0,pressure);
        Number rate(reference_rate);
        if (!use_reference_rate)
          {
            const Number invariant = ViscosityAD::invariant<Number>(strain);
            if (invariant.val() == 0.0)
              {
                dp = 0.0;
                de = 0.0;
                return maximum;
              }
            rate = sqrt(abs(invariant));
          }
        const Number strength = DP::yield_strength<dim>(DP::positive_pressure(p),parameters);
        const Number eta = DP::regularize(DP::plastic_viscosity(strength,rate),minimum,maximum);
        ViscosityAD::extract(eta,dp,de);
        return eta.val();
      }
    }
#endif

    template <int dim>
    void
    DruckerPrager<dim>::
    evaluate(const MaterialModel::MaterialModelInputs<dim> &in,
             MaterialModel::MaterialModelOutputs<dim> &out) const
    {
      // set up additional output for the derivatives
      const std::shared_ptr<MaterialModel::MaterialModelDerivatives<dim>> derivatives
        = out.template get_additional_output_object<MaterialModel::MaterialModelDerivatives<dim>>();

      EquationOfStateOutputs<dim> eos_outputs (1);

      for (unsigned int i=0; i < in.n_evaluation_points(); ++i)
        {
          // To avoid negative yield strengths and eventually viscosities,
          // we make sure the pressure is not negative
          const double pressure = DruckerPragerFunctions::positive_pressure(in.pressure[i]);

          // calculate effective viscosity
          if (in.requests_property(MaterialProperties::viscosity))
            {
              Assert(std::isfinite(in.strain_rate[i].norm()),
                     ExcMessage("Invalid strain_rate in the MaterialModelInputs. This is likely because it was "
                                "not filled by the caller."));


              // For the very first time this function is called
              // (the first iteration of the first timestep), this function is called
              // with a zero input strain rate. We provide a representative reference
              // strain rate for this case, which avoids division by zero and produces
              // a representative first guess of the viscosities.
              //
              // In later iterations and timesteps we calculate the second moment
              // invariant of the deviatoric strain rate tensor.
              // This is equal to the negative of the second principle
              // invariant of the deviatoric strain rate, as shown in Appendix A of
              // Zienkiewicz and Taylor (Solid Mechanics, 2000).
              //
              // The negative of the second principle invariant is equal to 0.5 e_dot_dev_ij e_dot_dev_ji,
              // where e_dot_dev is the deviatoric strain rate tensor. The square root of this quantity
              // gives the common definition of effective strain rate.
              const bool use_reference_rate = this->simulator_is_past_initialization()
                                              && this->get_timestep_number() == 0
                                              && in.strain_rate[i].norm() <= std::numeric_limits<double>::min();
              MaterialModel::Rheology::DruckerPragerParameters drucker_prager_parameters;
              drucker_prager_parameters.cohesion = cohesion;
              drucker_prager_parameters.angle_internal_friction = angle_of_internal_friction;
              drucker_prager_parameters.max_yield_stress = std::numeric_limits<double>::infinity();

#ifdef DEAL_II_TRILINOS_WITH_SACADO
              if (derivative_backend == DerivativeBackend::sfad && derivatives != nullptr &&
                  in.requests_property(MaterialProperties::additional_outputs) &&
                  (!use_reference_rate || reference_strain_rate > std::numeric_limits<double>::min()))
                {
                  out.viscosities[i] = sacado_viscosity_derivatives<ViscosityAD::Fixed<dim>>(
                                         in.pressure[i], in.strain_rate[i], drucker_prager_parameters,
                                         minimum_viscosity, maximum_viscosity, use_reference_rate, reference_strain_rate,
                                         derivatives->viscosity_derivative_wrt_pressure[i],
                                         derivatives->viscosity_derivative_wrt_strain_rate[i]);
                  Assert(std::isfinite(out.viscosities[i]), ExcMessage("Nonfinite SFad viscosity."));
                }
              else
#endif
                {
                  const auto strain_rate_deviator = Utilities::Tensors::consistent_deviator(in.strain_rate[i]);
                  const double edot_ii_strict = use_reference_rate
                                                ? reference_strain_rate * reference_strain_rate
                                                : std::fabs(Utilities::Tensors::consistent_second_invariant_of_deviatoric_tensor(strain_rate_deviator));

                  const double strain_rate_effective = edot_ii_strict;

                  // In later time steps, we still need to care about cases of very small
                  // strain rates. We expect the viscosity to approach the maximum_viscosity
                  // in these cases. This check prevents a division-by-zero.
                  if (std::sqrt(strain_rate_effective) <= std::numeric_limits<double>::min())
                    {
                      out.viscosities[i] = maximum_viscosity;

                      if (derivatives != nullptr)
                        {
                          derivatives->viscosity_derivative_wrt_strain_rate[i] = 0.0;
                          derivatives->viscosity_derivative_wrt_pressure[i] = 0.0;
                        }
                    }
                  else
                    {
                      // plasticity
                      const double eta_plastic = drucker_prager_plasticity.compute_viscosity(pressure,
                                                                                             std::sqrt(strain_rate_effective),
                                                                                             drucker_prager_parameters);

                      // Cut off the viscosity between a minimum and maximum value to avoid
                      // a numerically unfavourable large viscosity range.
                      const double effective_viscosity = DruckerPragerFunctions::regularize(eta_plastic, minimum_viscosity, maximum_viscosity);

                      Assert(dealii::numbers::is_finite(effective_viscosity), ExcMessage ("Error: Viscosity is not finite."));

                      out.viscosities[i] = effective_viscosity;

                      Assert(dealii::numbers::is_finite(out.viscosities[i]),
                             ExcMessage ("Error: Averaged viscosity is not finite."));

                      if (derivatives != nullptr && in.requests_property(MaterialProperties::additional_outputs))
                        {
                          auto &de = derivatives->viscosity_derivative_wrt_strain_rate[i];
                          auto &dp = derivatives->viscosity_derivative_wrt_pressure[i];
#ifdef DEAL_II_TRILINOS_WITH_SACADO
                          if (derivative_backend == DerivativeBackend::sacado)
                            {
                              namespace AD = dealii::Differentiation::AD;
                              using Dynamic = typename AD::ScalarFunction<dim,AD::NumberTypes::sacado_dfad,double>::ad_type;
                              sacado_viscosity_derivatives<Dynamic>(in.pressure[i], in.strain_rate[i], drucker_prager_parameters,
                                                         minimum_viscosity, maximum_viscosity, use_reference_rate,
                                                         reference_strain_rate, dp, de);
                            }
                          else
#endif
                            {
                              const double sum = eta_plastic + minimum_viscosity + maximum_viscosity;
                              const double averaging_factor = maximum_viscosity * maximum_viscosity / (sum * sum);
                              // For plane strain the full 3D deviator is traceless.
                              // Its in-plane slice need not be traceless.
                              de = -0.5 * averaging_factor * (eta_plastic / edot_ii_strict) * strain_rate_deviator;
                              dp = averaging_factor * drucker_prager_plasticity.compute_derivative(angle_of_internal_friction,
                                                                                                  std::sqrt(strain_rate_effective));
                              if (derivative_backend == DerivativeBackend::legacy)
                                de = deviator_tensor<dim>() * de;
                              else
                                {
                                  if (use_reference_rate)
                                    de = 0.0;
                                  // max(p,0) selects p at equality, as in the AD path.
                                  if (in.pressure[i] < 0.0)
                                    dp = 0.0;
                                }
                            }

                          Assert(dealii::numbers::is_finite(derivatives->viscosity_derivative_wrt_pressure[i]),
                                 ExcMessage ("Error: Averaged viscosity_derivative_wrt_pressure is not finite."));
                          for (int x = 0; x < dim; ++x)
                            for (int y = 0; y < dim; ++y)
                              Assert(dealii::numbers::is_finite(derivatives->viscosity_derivative_wrt_strain_rate[i][x][y]),
                                     ExcMessage ("Error: Averaged viscosity_derivative_wrt_strain_rate is not finite."));

                        }
                    }
                }
            }

          equation_of_state.evaluate(in, i, eos_outputs);

          out.densities[i] = eos_outputs.densities[0];
          out.thermal_expansion_coefficients[i] = eos_outputs.thermal_expansion_coefficients[0];
          out.specific_heat[i] = eos_outputs.specific_heat_capacities[0];
          out.thermal_conductivities[i] = thermal_conductivities;
          out.compressibilities[i] = eos_outputs.compressibilities[0];
          out.entropy_derivative_pressure[i] = eos_outputs.entropy_derivative_pressure[0];
          out.entropy_derivative_temperature[i] = eos_outputs.entropy_derivative_temperature[0];

          for (unsigned int c=0; c < in.composition[i].size(); ++c)
            out.reaction_terms[i][c] = 0.0;
        }
    }



    template <int dim>
    bool
    DruckerPrager<dim>::
    is_compressible () const
    {
      return false;
    }



    template <int dim>
    void
    DruckerPrager<dim>::declare_parameters (ParameterHandler &prm)
    {
      prm.enter_subsection("Material model");
      {
        prm.enter_subsection("Drucker Prager");
        {
          EquationOfState::LinearizedIncompressible<dim>::declare_parameters (prm);

          prm.declare_entry ("Reference temperature", "293.",
                             Patterns::Double (0.),
                             "The reference temperature $T_0$. The reference temperature is used "
                             "in the density calculation. Units: \\si{\\kelvin}.");
          prm.declare_entry ("Thermal conductivity", "4.7",
                             Patterns::Double (0.),
                             "The value of the thermal conductivity $k$. "
                             "Units: \\si{\\watt\\per\\meter\\per\\kelvin}.");
          prm.enter_subsection ("Viscosity");
          {

            prm.declare_entry ("Viscosity derivative backend", "legacy",
                               Patterns::Selection("legacy|analytic|sacado|sacado sfad"),
                               "Derivatives supplied to Newton. Legacy preserves the historical projection "
                               "and pressure derivative. Analytic differentiates the plane strain invariant "
                               "and pressure floor. Sacado computes the same derivatives by forward AD "
                               "with DFad. Sacado sfad computes viscosity and derivatives together with fixed-size AD. Both require Sacado. At zero pressure both use the right derivative.");
            prm.declare_entry ("Minimum viscosity", "1e19",
                               Patterns::Double (0.),
                               "The value of the minimum viscosity cutoff $\\eta_min$. Units: \\si{\\pascal\\second}.");
            prm.declare_entry ("Maximum viscosity", "1e24",
                               Patterns::Double (0.),
                               "The value of the maximum viscosity cutoff $\\eta_max$. Units: \\si{\\pascal\\second}.");
            prm.declare_entry ("Reference strain rate", "1e-15",
                               Patterns::Double (0.),
                               "The value of the initial strain rate prescribed during the "
                               "first nonlinear iteration $\\dot{\\epsilon}_ref$. Units: \\si{\\per\\second}.");
            prm.declare_entry ("Angle of internal friction", "0.",
                               Patterns::Double (0.),
                               "The value of the angle of internal friction $\\phi$. "
                               "For a value of zero, in 2d the von Mises "
                               "criterion is retrieved. Angles higher than 30 degrees are "
                               "harder to solve numerically. Units: \\si{\\degree}.");
            prm.declare_entry ("Cohesion", "2e7",
                               Patterns::Double (0.),
                               "The value of the cohesion $C$. Units: \\si{\\pascal}.");
          }
          prm.leave_subsection();
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();
    }



    template <int dim>
    void
    DruckerPrager<dim>::parse_parameters (ParameterHandler &prm)
    {
      prm.enter_subsection("Material model");
      {
        prm.enter_subsection("Drucker Prager");
        {
          equation_of_state.parse_parameters (prm);

          reference_T                = prm.get_double ("Reference temperature");
          thermal_conductivities     = prm.get_double ("Thermal conductivity");
          prm.enter_subsection ("Viscosity");
          {
            const std::string backend = prm.get("Viscosity derivative backend");
            derivative_backend = backend == "legacy" ? DerivativeBackend::legacy :
                                 backend == "analytic" ? DerivativeBackend::analytic :
                                 backend == "sacado" ? DerivativeBackend::sacado : DerivativeBackend::sfad;
#ifndef DEAL_II_TRILINOS_WITH_SACADO
            AssertThrow(derivative_backend != DerivativeBackend::sacado && derivative_backend != DerivativeBackend::sfad,
                        ExcMessage("The sacado viscosity derivative backend requires deal.II with Sacado."));
#endif
            minimum_viscosity          = prm.get_double ("Minimum viscosity");
            maximum_viscosity          = prm.get_double ("Maximum viscosity");
            reference_strain_rate      = prm.get_double ("Reference strain rate");
            // Convert degrees to radians
            angle_of_internal_friction = prm.get_double ("Angle of internal friction") * constants::degree_to_radians;
            cohesion                   = prm.get_double ("Cohesion");
          }
          prm.leave_subsection();
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();

      // Declare dependencies on solution variables
      this->model_dependence.compressibility = NonlinearDependence::none;
      this->model_dependence.specific_heat = NonlinearDependence::none;
      this->model_dependence.thermal_conductivity = NonlinearDependence::none;
      this->model_dependence.viscosity = NonlinearDependence::strain_rate;
      this->model_dependence.density = NonlinearDependence::temperature;

      if (angle_of_internal_friction==0.0)
        this->model_dependence.viscosity |= NonlinearDependence::pressure;
    }
  }
}


// explicit instantiations
namespace aspect
{
  namespace MaterialModel
  {
    ASPECT_REGISTER_MATERIAL_MODEL(DruckerPrager,
                                   "drucker prager",
                                   "A material model that has constant values "
                                   "for all coefficients but the density and viscosity. The defaults for all "
                                   "coefficients are chosen to be similar to what is believed to be correct "
                                   "for Earth's mantle. All of the values that define this model are read "
                                   "from a section ``Material model/Drucker Prager'' in the input file, see "
                                   "Section~\\ref{parameters:Material_20model/Drucker_20Prager}. "
                                   "Note that the model does not take into account any dependencies of "
                                   "material properties on compositional fields. "
                                   "\n\n"
                                   "The viscosity is computed according to the Drucker Prager frictional "
                                   "plasticity criterion (non-associative) based on a user-defined "
                                   "internal friction angle $\\phi$ and cohesion $C$. In 3d: "
                                   " $\\sigma_y = \\frac{6 C \\cos(\\phi)}{\\sqrt{3} (3+\\sin(\\phi))} + "
                                   "\\frac{6 P \\sin(\\phi)}{\\sqrt{3} (3+\\sin(\\phi))}$, "
                                   "where $P$ is the pressure. "
                                   "See for example Zienkiewicz, O. C., Humpheson, C. and Lewis, R. W. (1975), "
                                   "G\\'{e}otechnique 25, No. 4, 671-689. "
                                   "With this formulation we circumscribe instead of inscribe the Mohr Coulomb "
                                   "yield surface. "
                                   "In 2d the Drucker Prager yield surface is the same "
                                   "as the Mohr Coulomb surface: "
                                   " $\\sigma_y = P \\sin(\\phi) + C \\cos(\\phi)$. "
                                   "Note that in 2d for $\\phi=0$, these criteria "
                                   "revert to the von Mises criterion (no pressure dependence). "
                                   "See for example \\cite{thieulot:2011}. "
                                   "\n\n"
                                   "Note that we enforce the pressure to be positive to prevent negative "
                                   "yield strengths and viscosities. "
                                   "\n\n"
                                   "We then use the computed yield strength to scale back the viscosity on "
                                   "to the yield surface using the Viscosity Rescaling Method described in "
                                   "Kachanov, L. M. (2004), Fundamentals of the Theory of Plasticity, "
                                   "Dover Publications, Inc. (Not Radial Return.)"
                                   "A similar implementation can be found in GALE "
                                   "(<https://geodynamics.org/resources/gale>). "
                                   "\n\n"
                                   "To avoid numerically unfavourably large (or even negative) viscosity ranges, "
                                   "we cut off the viscosity with a user-defined minimum and maximum viscosity: "
                                   "$\\eta_{eff} = \\frac{1}{\\frac{1}{\\eta_{min} + \\eta}+ "
                                   "\\frac{1}{\\eta_{max}}}$. "
                                   "\n\n"
                                   "Note that this model uses the formulation that assumes an incompressible "
                                   "medium despite the fact that the density follows the law "
                                   "$\\rho(T)=\\rho_0(1-\\beta(T-T_{\\text{ref}}))$. ")
  }
}
