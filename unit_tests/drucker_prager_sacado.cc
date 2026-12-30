/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#include "common.h"

#ifdef DEAL_II_TRILINOS_WITH_SACADO
#include <aspect/material_model/drucker_prager.h>
#include <aspect/material_model/rheology/drucker_prager_functions.h>
#include <aspect/consistent_strain.h>
#include <aspect/newton.h>
#include <aspect/utilities.h>
#include <deal.II/differentiation/ad.h>

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>

namespace
{
  namespace MM = aspect::MaterialModel;
  namespace DP = MM::DruckerPragerFunctions;
  namespace AD = dealii::Differentiation::AD;
  using Active = AD::ScalarFunction<3,AD::NumberTypes::sacado_dfad,double>::ad_type;

  MM::Rheology::DruckerPragerParameters parameters()
  {
    MM::Rheology::DruckerPragerParameters p;
    p.cohesion = 2.e7;
    p.angle_internal_friction = 30.0 * aspect::constants::degree_to_radians;
    p.max_yield_stress = std::numeric_limits<double>::infinity();
    return p;
  }

  // Seed a single dimensionless direction. A constant branch may have
  // no Sacado derivative storage, in which case its tangent is zero.
  double tangent(const Active &x)
  {
    return x.size() ? x.dx(0) : 0.0;
  }

  void record(const int dim, const std::string &name, const std::string &variable,
              const double location, const double value, const double ad, const double hand, const double h,
              const double left, const double right, const std::string &status)
  {
    if (std::getenv("ASPECT_DP_CSV"))
      {
        std::ostringstream row;
        row << std::setprecision(17) << dim << ',' << name << ',' << variable << ','
            << location << ',' << value << ',' << ad << ',' << hand << ',' << h << ',' << left << ','
            << right << ',' << (left+right)/2 << ',' << status << '\n';
        std::cout << row.str();
      }
  }

  template <int dim>
  Active viscosity(const Active &pressure, const dealii::SymmetricTensor<2,dim,Active> &strain)
  {
    using namespace aspect::Utilities::Tensors;
    const auto deviator = consistent_deviator(strain);
    const Active invariant = -consistent_second_invariant_of_deviatoric_tensor(deviator);
    // Avoid differentiating sqrt(0) before the constant branch is selected.
    if (std::sqrt(std::abs(invariant.val())) <= std::numeric_limits<double>::min())
      return Active(1.e24);
    const Active rate = sqrt(abs(invariant));
    const auto strength = DP::yield_strength<dim>(DP::positive_pressure(pressure), parameters());
    return DP::regularize(DP::plastic_viscosity(strength, rate), 1.e19, 1.e24);
  }

  template <int dim>
  void configure_dp(MM::DruckerPrager<dim> &model, const std::string &backend)
  {
    dealii::ParameterHandler prm;
    model.declare_parameters(prm);
    prm.enter_subsection("Material model");
    prm.enter_subsection("Drucker Prager");
    prm.enter_subsection("Viscosity");
    prm.set("Angle of internal friction","30");
    if (!backend.empty())
      prm.set("Viscosity derivative backend",backend);
    prm.leave_subsection();
    prm.leave_subsection();
    prm.leave_subsection();
    model.parse_parameters(prm);
  }

  template <int dim>
  void standalone()
  {
    using Tensor = dealii::SymmetricTensor<2,dim>;
    MM::DruckerPrager<dim> model, analytic, sacado, sfad;
    configure_dp(model,"");
    configure_dp(analytic,"analytic");
    configure_dp(sacado,"sacado");
    configure_dp(sfad,"sacado sfad");

    MM::MaterialModelInputs<dim> in(1,0);
    MM::MaterialModelOutputs<dim> out(1,0);
    in.temperature[0] = 1600;
    out.additional_outputs.push_back(std::make_unique<MM::MaterialModelDerivatives<dim>>(1));
    const auto deriv = out.template get_additional_output_object<MM::MaterialModelDerivatives<dim>>();
    const auto evaluate = [&](double pressure, const Tensor &strain)
    {
      in.pressure[0] = pressure;
      in.strain_rate[0] = strain;
      model.evaluate(in,out);
      return out.viscosities[0];
    };
    for (const std::string name : {"smooth","trace_free","negative_p","zero_p","near_max","near_min","zero_rate"})
      {
        const double pressure = name=="negative_p" ? -1.e8 : name=="zero_p" ? 0.0 : 1.e8;
        const double scale = name=="near_max" ? 1.e-19 : name=="near_min" ? 1.e-10 : 1.e-14;
        Tensor strain;
        strain[0][0] = scale;
        strain[1][1] = (name=="trace_free" ? -1.0 : -0.25)*scale;
        strain[0][1] = 0.6*scale;
        if (dim==3)
          {
            strain[0][2] = 0.3*scale;
            strain[1][2] = -0.4*scale;
          }
        if (name=="zero_rate")
          strain = 0.0;
        const double base = evaluate(pressure,strain);
        const auto de = deriv->viscosity_derivative_wrt_strain_rate[0];
        const double dp = deriv->viscosity_derivative_wrt_pressure[0];
        analytic.evaluate(in,out);
        REQUIRE(out.viscosities[0] == base);
        const auto exact_de = deriv->viscosity_derivative_wrt_strain_rate[0];
        const double exact_dp = deriv->viscosity_derivative_wrt_pressure[0];
        sacado.evaluate(in,out);
        REQUIRE(out.viscosities[0] == base);
        const auto active_de = deriv->viscosity_derivative_wrt_strain_rate[0];
        const double active_dp = deriv->viscosity_derivative_wrt_pressure[0];
        sfad.evaluate(in,out);
        REQUIRE(out.viscosities[0] == Approx(base).epsilon(2.e-14));
        const auto fixed_de = deriv->viscosity_derivative_wrt_strain_rate[0];
        const double fixed_dp = deriv->viscosity_derivative_wrt_pressure[0];
        for (unsigned int k=0; k<=Tensor::n_independent_components; ++k)
          {
            Tensor direction;
            std::string variable = "p";
            if (k>0)
              {
                const auto ij = Tensor::unrolled_to_component_indices(k-1);
                direction[ij[0]][ij[1]] = scale;
                variable = "e"+std::to_string(ij[0])+std::to_string(ij[1]);
              }
            const double dpressure = k==0 ? 1.e8 : 0.0;
            const Active x(1,0,0.0);
            dealii::SymmetricTensor<2,dim,Active> active_strain;
            for (unsigned int i=0; i<dim; ++i)
              for (unsigned int j=i; j<dim; ++j)
                active_strain[i][j] = strain[i][j]+x*direction[i][j];
            const Active eta = viscosity<dim>(Active(pressure+x*dpressure),active_strain);
            const double ad = tangent(eta)/base;
            const double hand = (dp*dpressure + de*direction)/base;
            INFO(dim << "D " << name << " " << variable);
            // Check the production outputs independently against directional
            // seeding, including the factor of two for shear components.
            REQUIRE((exact_dp*dpressure + exact_de*direction)/base == Approx(ad).epsilon(1.e-11).margin(1.e-13));
            REQUIRE((fixed_dp*dpressure + fixed_de*direction)/base == Approx(ad).epsilon(1.e-11).margin(1.e-13));
            REQUIRE((active_dp*dpressure + active_de*direction)/base == Approx(ad).epsilon(1.e-11).margin(1.e-13));
            REQUIRE(eta.val() == Approx(base).epsilon(2.e-14));
            const bool negative = name=="negative_p" && k==0;
            const bool plane = dim==2 && trace(strain)!=0 && trace(direction)!=0;
            const bool corner = (name=="zero_p" && k==0) || (name=="zero_rate" && k!=0);
            // Compare against the actual Newton output, retaining known
            // differences separately from the forward derivative checks.
            if (negative)
              {
                REQUIRE(ad == 0.0);
                REQUIRE(hand > 0.0);
              }
            else if (plane)
              {
                // In-plane trace removal suppresses the volumetric component.
                const Tensor projected = dealii::deviator(direction);
                REQUIRE((de*projected)/base == Approx(hand).margin(1.e-13));
                // Reconstruct the derivative without the final 2D projection.
                const Tensor dev = aspect::Utilities::Tensors::consistent_deviator(strain);
                const double ii = -aspect::Utilities::Tensors::consistent_second_invariant_of_deviatoric_tensor(dev);
                MM::Rheology::DruckerPrager<dim> law;
                const double plastic = law.compute_viscosity(std::max(pressure,0.0),std::sqrt(ii),parameters());
                const double factor = 1.e24/(plastic+1.e19+1.e24);
                const double full = -0.5*factor*factor*plastic*(dev*direction)/(ii*base);
                REQUIRE(ad == Approx(full).epsilon(1.e-11).margin(1.e-13));
              }
            else
              REQUIRE(ad == Approx(hand).epsilon(1.e-11).margin(1.e-13));

            for (const double h : {1.e-4,1.e-5,1.e-6})
              {
                const double left = (base-evaluate(pressure-h*dpressure,strain-h*direction))/(base*h);
                const double right = (evaluate(pressure+h*dpressure,strain+h*direction)-base)/(base*h);
                record(dim,name,variable,0.0,base,ad,hand,h,left,right,
                       corner ? "kink" : (negative || plane) ? "hand_difference" : "smooth");
                if (!corner)
                  REQUIRE((left+right)/2 == Approx(ad).epsilon(2.e-6).margin(2.e-8));
                else if (k==0)
                  {
                    REQUIRE(left == 0.0);
                    REQUIRE(right == Approx(ad).epsilon(5.e-4));
                  }
                else
                  {
                    REQUIRE(ad == 0.0);
                    REQUIRE(left > 0.0);
                    REQUIRE(right == Approx(-left).epsilon(1.e-10));
                  }
              }
          }
      }
  }

  // Optional timing of the actual evaluate() call, with all outputs
  // allocated before timing. No timing threshold is used for correctness.
  template <int dim>
  void time_dp()
  {
    constexpr unsigned int count = 256;
    constexpr unsigned int repeats = 300;
    MM::MaterialModelInputs<dim> in(count,0);
    MM::MaterialModelOutputs<dim> out(count,0);
    out.additional_outputs.push_back(std::make_unique<MM::MaterialModelDerivatives<dim>>(count));
    for (unsigned int i=0; i<count; ++i)
      {
        in.temperature[i] = 1600;
        in.pressure[i] = (static_cast<double>(i)-64.0)*1.e6;
        in.strain_rate[i] = 0.0;
        in.strain_rate[i][0][0] = 1.e-14;
        in.strain_rate[i][0][1] = (1+i)*1.e-16;
        in.strain_rate[i][1][1] = -0.75e-14;
      }
    const std::string names[] = {"legacy","analytic","sacado","sacado sfad"};
    MM::DruckerPrager<dim> models[4];
    for (unsigned int i=0; i<4; ++i)
      configure_dp(models[i],names[i]);
    for (unsigned int round=0; round<13; ++round)
      for (unsigned int j=0; j<4; ++j)
        {
          const unsigned int i = (j+round)%4;
          const auto start = std::chrono::steady_clock::now();
          for (unsigned int k=0; k<repeats; ++k)
            models[i].evaluate(in,out);
          const std::chrono::duration<double,std::nano> elapsed = std::chrono::steady_clock::now()-start;
          if (round>0)
            std::cout << "DPtime," << dim << ',' << round << ',' << names[i] << ','
                      << elapsed.count()/(repeats*count) << '\n';
        }
  }

  // Single-phase Drucker-Prager portion of ViscoPlastic, without a damper.
  // Use rate = 1 at each switch so equality is exact in binary arithmetic.
  template <int dim>
  void switches()
  {
    MM::Rheology::DruckerPrager<dim> law;
    auto p = parameters();
    const double strength = law.compute_yield_stress(1.e8,p);
    const double reference = strength/2;
    for (const std::string name : {"yield","lower_clip","upper_clip","stress_cap"})
      {
        const bool cap = name=="stress_cap";
        p.max_yield_stress = cap ? strength : std::numeric_limits<double>::infinity();
        const double creep = name=="yield" ? reference : 4*reference;
        const double lower = name=="lower_clip" ? reference : 0.1*reference;
        const double upper = name=="upper_clip" ? reference : 8*reference;
        const auto forward = [&](double x)
        {
          const double pressure = cap ? 1.e8*x : 1.e8;
          const double rate = cap ? 1.0 : x;
          const double tau = law.compute_yield_stress(pressure,p);
          const double raw = 2*creep*rate >= tau ? law.compute_viscosity(pressure,rate,p,creep) : creep;
          return std::min(std::max(raw,lower),upper)/reference;
        };
        for (const double location : {0.99,1.0,1.01})
          {
            INFO(dim << "D " << name << " x=" << location);
            const Active x(1,0,location);
            const Active pressure = cap ? Active(1.e8*x) : Active(1.e8);
            const Active rate = cap ? Active(1.0) : x;
            const Active tau = DP::yield_strength<dim>(pressure,p);
            const Active stress = 2*creep*rate;
            const Active raw = DP::yielding(stress,tau) ? DP::plastic_viscosity(tau,rate) : Active(creep);
            const Active result = DP::clip(raw,lower,upper)/reference;
            const double ad = tangent(result);
            const double value = forward(location);
            REQUIRE(result.val() == Approx(value).epsilon(2.e-14));
            // Independent, dimensionless piecewise derivative, with the
            // existing rheology pressure derivative on the uncapped side.
            const double slope = cap ? law.compute_derivative(p.angle_internal_friction,1.0)*1.e8/reference
                                 : -1.0/(location*location);
            const bool left_active = cap || name=="lower_clip";
            const double hand = (left_active ? location<=1 : location>=1) ? slope : 0.0;
            REQUIRE(ad == Approx(hand).epsilon(1.e-12).margin(1.e-13));
            for (const double h : {1.e-4,1.e-5,1.e-6})
              {
                const double left = (value-forward(location-h))/h;
                const double right = (forward(location+h)-value)/h;
                record(dim,name,cap ? "pressure_ratio" : "rate_ratio",location,value,ad,hand,h,left,right,
                       location==1.0 ? "kink" : "smooth");
                if (location==1.0)
                  {
                    REQUIRE((left_active ? left : right) == Approx(ad).epsilon(2.e-4));
                    REQUIRE(std::abs(left_active ? right : left) < 1.e-9);
                    REQUIRE((left+right)/2 == Approx(0.5*ad).epsilon(2.e-4));
                  }
                else
                  REQUIRE((left+right)/2 == Approx(ad).epsilon(2.e-6).margin(2.e-8));
              }
          }
      }
  }
}

TEST_CASE("Drucker Prager viscosity and Newton derivatives with Sacado", "[dp-sacado]")
{
  standalone<2>();
  standalone<3>();
  if (std::getenv("ASPECT_DP_TIMING"))
    {
      time_dp<2>();
      time_dp<3>();
    }
}

TEST_CASE("Drucker Prager yield and clipping branches with Sacado", "[dp-sacado]")
{
  switches<2>();
  switches<3>();
}
#endif
