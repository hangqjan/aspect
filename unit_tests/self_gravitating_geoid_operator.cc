/*
  Copyright (C) 2011 - 2024 by the authors of the ASPECT code.

  This file is part of ASPECT.
*/

#include "common.h"

#include <aspect/adjoint/objective/observation_graph.h>
#include <aspect/postprocess/self_gravitating_geoid_operator.h>
#include <aspect/utilities.h>

#include <chrono>
#include <cmath>
#include <sstream>

namespace
{
  aspect::Postprocess::SphericalHarmonicCoefficients
  coefficients()
  {
    return aspect::Postprocess::SphericalHarmonicCoefficients(2, 3);
  }

  aspect::Postprocess::SelfGravitatingGeoidOperatorInputs
  inputs()
  {
    using namespace aspect::Postprocess;
    SelfGravitatingGeoidOperatorInputs result
    {
      {coefficients(), coefficients()}, coefficients(), coefficients(),
      6.371e6, 3.480e6, 9.81, 3300., 5500., 0., 9900.
    };
    // Exercise l=2,m=0; l=2,m=1; and l=3,m=2 in both real components.
    for (const auto degree_order :
    {
      std::pair<unsigned int, unsigned int>(2, 0),
            std::pair<unsigned int, unsigned int>(2, 1),
            std::pair<unsigned int, unsigned int>(3, 2)
      })
    {
      const unsigned int i = result.surface_reduced_stress.coefficient_index(
                               degree_order.first, degree_order.second);
      result.surface_reduced_stress.cosine(i) = 1.3e5 + i;
      result.surface_reduced_stress.sine(i) = -2.1e5 - i;
      result.cmb_reduced_stress.cosine(i) = -0.7e5 - i;
      result.cmb_reduced_stress.sine(i) = 0.9e5 + i;
      result.density_moments.at_surface.cosine(i) = 4.0e15 + i;
      result.density_moments.at_surface.sine(i) = -5.0e15 - i;
      result.density_moments.at_cmb.cosine(i) = -6.0e15 - i;
      result.density_moments.at_cmb.sine(i) = 7.0e15 + i;
    }
    return result;
  }
}

TEST_CASE("Self-gravitating geoid 4x4 residual and real components")
{
  using namespace aspect;
  using namespace aspect::Postprocess;
  const SelfGravitatingGeoidOperatorInputs in = inputs();
  const SelfGravitatingGeoidCoefficients out = SelfGravitatingGeoidOperator().apply(in);
  REQUIRE(out.maximum_normalized_residual < 1e-10);

  // Independent audit of the documented l=2 and l=3 matrix, evaluated with
  // the returned x rather than with the operator's cached inverse.
  for (const unsigned int degree :
  {
    2u, 3u
  })
  {
    const double gamma = 4.0 * numbers::PI * constants::big_g /
                         (in.surface_gravity * (2.0 * degree + 1.0));
    const double ratio = in.inner_radius / in.outer_radius;
    const double top_contrast = in.top_boundary_density - in.density_above;
    const double bottom_contrast = in.density_below - in.bottom_boundary_density;
    const std::array<std::array<double, 4>, 4> a = {{
        {{top_contrast * in.surface_gravity, 0., -in.top_boundary_density * in.surface_gravity, 0.}},
        {{0., bottom_contrast * in.surface_gravity, 0., -bottom_contrast * in.surface_gravity}},
        { {
            -gamma *in.outer_radius * top_contrast,
            -gamma *in.inner_radius *std::pow(ratio, degree + 1) *bottom_contrast, 1., 0.
          }
        },
        { {
            -gamma *in.outer_radius *std::pow(ratio, degree) *top_contrast,
            -gamma *in.inner_radius * bottom_contrast, 0., 1.
          }
        }
      }
    };
    for (const unsigned int order :
    {
      0u, degree == 2 ? 1u : 2u
    })
    {
      const unsigned int i = out.surface_geoid.coefficient_index(degree, order);
      for (const bool sine :
      {
        false, true
      })
      {
        const auto value = [sine, i](const SphericalHarmonicCoefficients &c)
        {
          return sine ? c.sine(i) : c.cosine(i);
        };
        const std::array<double, 4> x = {{
            value(out.surface_topography), value(out.cmb_topography),
            value(out.surface_geoid), value(out.cmb_geoid)
          }
        };
        const std::array<double, 4> rhs = {{
            value(in.surface_reduced_stress),
            -value(in.cmb_reduced_stress),
            gamma * value(in.density_moments.at_surface),
            gamma * value(in.density_moments.at_cmb)
          }
        };
        for (unsigned int row = 0; row < 4; ++row)
          {
            double residual = -rhs[row];
            for (unsigned int column = 0; column < 4; ++column)
              residual += a[row][column] * x[column];
            REQUIRE(std::abs(residual) < 1e-10 * std::max(1.0, std::abs(rhs[row])));
          }
      }
    }
  }
}

TEST_CASE("Spherical-harmonic coefficient layout and evaluation")
{
  using aspect::Postprocess::SphericalHarmonicCoefficients;

  SphericalHarmonicCoefficients coefficients(2, 3);
  REQUIRE(coefficients.minimum_degree() == 2);
  REQUIRE(coefficients.maximum_degree() == 3);
  REQUIRE(coefficients.size() == 7);
  REQUIRE(coefficients.coefficient_index(2, 0) == 0);
  REQUIRE(coefficients.coefficient_index(2, 2) == 2);
  REQUIRE(coefficients.coefficient_index(3, 0) == 3);
  REQUIRE(coefficients.coefficient_index(3, 3) == 6);
  REQUIRE_THROWS(coefficients.coefficient_index(1, 0));
  REQUIRE_THROWS(coefficients.coefficient_index(3, 4));
  REQUIRE_THROWS(SphericalHarmonicCoefficients(3, 2));

  const unsigned int index = coefficients.coefficient_index(3, 2);
  coefficients.cosine(index) = 1.25;
  coefficients.sine(index) = -0.75;
  const double theta = 0.7;
  const double phi = 1.1;
  const auto harmonic =
    aspect::Utilities::real_spherical_harmonic(3, 2, theta, phi);
  REQUIRE(coefficients.evaluate(theta, phi)
          == Approx(1.25 * harmonic.first - 0.75 * harmonic.second));
}



TEST_CASE("Spherical-harmonic coefficient writer follows invariant layout")
{
  using namespace aspect::Postprocess;

  SphericalHarmonicCoefficients coefficients(1, 2);
  for (unsigned int index = 0; index < coefficients.size(); ++index)
    {
      coefficients.cosine(index) = 10.0 + index;
      coefficients.sine(index) = -20.0 - index;
    }

  std::ostringstream output;
  write_spherical_harmonic_coefficients(output, coefficients);
  CHECK(output.str() ==
        "1 0 10 -20\n"
        "1 1 11 -21\n"
        "2 0 12 -22\n"
        "2 1 13 -23\n"
        "2 2 14 -24\n");
}



TEST_CASE("Conventional topography geoid forward-transpose identity")
{
  using namespace aspect::Postprocess;

  SphericalHarmonicCoefficients topography(2, 4);
  SphericalHarmonicCoefficients coefficient_seed(2, 4);
  for (unsigned int index = 0; index < topography.size(); ++index)
    {
      topography.cosine(index) = 0.3 + 0.07 * index;
      topography.sine(index) = -0.2 + 0.03 * index;
      coefficient_seed.cosine(index) = -0.4 + 0.05 * index;
      coefficient_seed.sine(index) = 0.6 - 0.02 * index;
    }

  const double surface_radius = 6.371e6;
  const double cmb_radius = 3.480e6;
  const double gravity = 9.81;
  const double surface_density_contrast = 3300.0;
  const double cmb_density_contrast = 4400.0;

  const SphericalHarmonicCoefficients surface_forward =
    scale_surface_topography_geoid_harmonics(topography,
                                             surface_radius,
                                             gravity,
                                             surface_density_contrast);
  const SphericalHarmonicCoefficients surface_transpose =
    compute_surface_topography_geoid_transpose(coefficient_seed,
                                               surface_radius,
                                               gravity,
                                               surface_density_contrast);
  const SphericalHarmonicCoefficients cmb_forward =
    scale_cmb_topography_geoid_harmonics(topography,
                                         surface_radius,
                                         cmb_radius,
                                         gravity,
                                         cmb_density_contrast);
  const SphericalHarmonicCoefficients cmb_transpose =
    compute_cmb_topography_geoid_transpose(coefficient_seed,
                                           surface_radius,
                                           cmb_radius,
                                           gravity,
                                           cmb_density_contrast);

  const auto dot = [](const SphericalHarmonicCoefficients &left,
                      const SphericalHarmonicCoefficients &right)
  {
    double value = 0.0;
    for (unsigned int index = 0; index < left.size(); ++index)
      value += left.cosine(index) * right.cosine(index)
               + left.sine(index) * right.sine(index);
    return value;
  };

  // The transpose returns the physical boundary L2 seed. Harmonic projection
  // uses dOmega=dA/R_boundary^2, hence the boundary-area factors below.
  REQUIRE(dot(coefficient_seed, surface_forward)
          == Approx(surface_radius * surface_radius
                    * dot(surface_transpose, topography)).epsilon(1e-13));
  REQUIRE(dot(coefficient_seed, cmb_forward)
          == Approx(cmb_radius * cmb_radius
                    * dot(cmb_transpose, topography)).epsilon(1e-13));
}



TEST_CASE("Self-gravitating geoid limiting inputs")
{
  using namespace aspect::Postprocess;
  SelfGravitatingGeoidOperatorInputs in = inputs();
  in.density_moments = {coefficients(), coefficients()};
  in.surface_reduced_stress = coefficients();
  in.cmb_reduced_stress = coefficients();
  const SelfGravitatingGeoidCoefficients zero = SelfGravitatingGeoidOperator().apply(in);
  REQUIRE(zero.maximum_normalized_residual == Approx(0.0));
  for (const double value : zero.surface_geoid.cosine_coefficients())
    REQUIRE(value == Approx(0.0));

  const unsigned int i = in.surface_reduced_stress.coefficient_index(2, 1);
  in.surface_reduced_stress.cosine(i) = 1.0e5; // top-only loading
  const SelfGravitatingGeoidCoefficients top = SelfGravitatingGeoidOperator().apply(in);
  REQUIRE(std::abs(top.surface_topography.cosine(i)) > 0.0);
  in.surface_reduced_stress = coefficients();
  in.cmb_reduced_stress.sine(i) = 1.0e5; // bottom-only loading
  const SelfGravitatingGeoidCoefficients bottom = SelfGravitatingGeoidOperator().apply(in);
  REQUIRE(std::abs(bottom.cmb_topography.sine(i)) > 0.0);
  for (const double value : bottom.surface_topography.cosine_coefficients())
    REQUIRE(value == Approx(0.0));
  for (const double value : bottom.cmb_topography.cosine_coefficients())
    REQUIRE(value == Approx(0.0));
  for (const double value : bottom.surface_geoid.cosine_coefficients())
    REQUIRE(value == Approx(0.0));
  for (const double value : bottom.cmb_geoid.cosine_coefficients())
    REQUIRE(value == Approx(0.0));

  in.cmb_reduced_stress = coefficients();
  in.density_moments.at_surface.cosine(i) = 3.0e15; // density-only loading
  const SelfGravitatingGeoidCoefficients density = SelfGravitatingGeoidOperator().apply(in);
  REQUIRE(std::abs(density.surface_geoid.cosine(i)) > 0.0);
}

TEST_CASE("Self-gravitating reduced-stress signs recover dynamic topography")
{
  using namespace aspect::Postprocess;

  // Make the radii artificially small so the Newtonian-potential rows are
  // negligible. The two normal-stress rows must then reproduce ASPECT's
  // DynamicTopography convention exactly: h_s=tau_s/(Delta-rho_s*g) and
  // h_c=tau_c/((rho_m-rho_below)*g).
  SelfGravitatingGeoidOperatorInputs in
  {
    {coefficients(), coefficients()}, coefficients(), coefficients(),
    1.e-6, 0.5e-6, 10., 3300., 5500., 0., 9900.
  };
  const unsigned int index = in.surface_reduced_stress.coefficient_index(2, 1);
  in.surface_reduced_stress.cosine(index) = 132000.;
  in.cmb_reduced_stress.cosine(index) = -176000.;

  const SelfGravitatingGeoidCoefficients out =
    SelfGravitatingGeoidOperator().apply(in);
  const double expected_surface = 132000. / ((3300. - 0.) * 10.);
  const double expected_cmb = -176000. / ((5500. - 9900.) * 10.);

  REQUIRE(out.surface_topography.cosine(index)
          == Approx(expected_surface).epsilon(1.e-12));
  REQUIRE(out.cmb_topography.cosine(index)
          == Approx(expected_cmb).epsilon(1.e-12));
}

TEST_CASE("Self-gravitating geoid spectral transpose identity")
{
  using namespace aspect;
  using namespace aspect::Postprocess;
  const SelfGravitatingGeoidOperatorInputs physical_inputs = inputs();
  SelfGravitatingGeoidCoefficients q;
  for (auto *field :
       {
         &q.surface_topography, &q.cmb_topography,
         &q.surface_geoid, &q.cmb_geoid
       })
    *field = coefficients();

  SelfGravitatingGeoidOperatorInputs perturbation = physical_inputs;
  perturbation.density_moments = {coefficients(), coefficients()};
  perturbation.surface_reduced_stress = coefficients();
  perturbation.cmb_reduced_stress = coefficients();
  for (unsigned int degree = 2; degree <= 3; ++degree)
    for (unsigned int order = 0; order <= degree; ++order)
      {
        const unsigned int i = q.surface_geoid.coefficient_index(degree, order);
        for (const bool sine :
        {
          false, true
        })
        {
          const double sign = sine ? -1.0 : 1.0;
          const double scale = 1.0 + i;
          auto assign = [sine, i](SphericalHarmonicCoefficients &field, const double value)
          {
            if (sine) field.sine(i) = value;
            else field.cosine(i) = value;
          };
          assign(q.surface_topography, sign * 0.13 * scale);
          assign(q.cmb_topography, -sign * 0.17 * scale);
          assign(q.surface_geoid, sign * 0.19 * scale);
          assign(q.cmb_geoid, -sign * 0.23 * scale);
          assign(perturbation.surface_reduced_stress, sign * 1.1e5 * scale);
          assign(perturbation.cmb_reduced_stress, -sign * 0.7e5 * scale);
          assign(perturbation.density_moments.at_surface, sign * 2.3e15 * scale);
          assign(perturbation.density_moments.at_cmb, -sign * 1.7e15 * scale);
        }
      }

  const SelfGravitatingGeoidOperator operator_;
  const SelfGravitatingGeoidCoefficients delta_x = operator_.apply(perturbation);
  const SelfGravitatingGeoidTransposeCoefficients transpose =
    operator_.apply_transpose(physical_inputs, q);
  REQUIRE(transpose.maximum_normalized_residual < 1e-10);

  for (unsigned int degree = 2; degree <= 3; ++degree)
    {
      const double gamma = 4.0 * numbers::PI * constants::big_g /
                           (physical_inputs.surface_gravity * (2.0 * degree + 1.0));
      const double ratio = physical_inputs.inner_radius / physical_inputs.outer_radius;
      const double top_contrast = physical_inputs.top_boundary_density - physical_inputs.density_above;
      const double bottom_contrast = physical_inputs.density_below - physical_inputs.bottom_boundary_density;
      const std::array<std::array<double, 4>, 4> a = {{
          { {
              top_contrast * physical_inputs.surface_gravity, 0.,
              -physical_inputs.top_boundary_density * physical_inputs.surface_gravity, 0.
            }
          },
          { {
              0., bottom_contrast * physical_inputs.surface_gravity, 0.,
              -bottom_contrast *physical_inputs.surface_gravity
            }
          },
          { {
              -gamma *physical_inputs.outer_radius * top_contrast,
              -gamma *physical_inputs.inner_radius *std::pow(ratio, degree + 1) *bottom_contrast, 1., 0.
            }
          },
          { {
              -gamma *physical_inputs.outer_radius *std::pow(ratio, degree) *top_contrast,
              -gamma *physical_inputs.inner_radius * bottom_contrast, 0., 1.
            }
          }
        }
      };
      for (unsigned int order = 0; order <= degree; ++order)
        {
          const unsigned int i = q.surface_geoid.coefficient_index(degree, order);
          for (const bool sine :
          {
            false, true
          })
          {
            const auto value = [sine, i](const SphericalHarmonicCoefficients &field)
            {
              return sine ? field.sine(i) : field.cosine(i);
            };
            const std::array<double, 4> q_component = {{
                value(q.surface_topography),
                value(q.cmb_topography),
                value(q.surface_geoid),
                value(q.cmb_geoid)
              }
            };
            const std::array<double, 4> dx = {{
                value(delta_x.surface_topography),
                value(delta_x.cmb_topography),
                value(delta_x.surface_geoid),
                value(delta_x.cmb_geoid)
              }
            };
            const std::array<double, 4> z = {{
                value(transpose.surface_topography),
                value(transpose.cmb_topography),
                value(transpose.surface_geoid),
                value(transpose.cmb_geoid)
              }
            };
            double lhs = 0.0;
            double rhs = 0.0;
            for (unsigned int component = 0; component < 4; ++component)
              {
                lhs += q_component[component] * dx[component];
                double residual = -q_component[component];
                for (unsigned int row = 0; row < 4; ++row)
                  residual += a[row][component] * z[row];
                REQUIRE(std::abs(residual) < 1e-10 * std::max(1.0, std::abs(q_component[component])));
              }
            rhs += value(transpose.rhs_seeds.surface_reduced_stress)
                   * value(perturbation.surface_reduced_stress);
            rhs += value(transpose.rhs_seeds.cmb_reduced_stress)
                   * value(perturbation.cmb_reduced_stress);
            rhs += value(transpose.rhs_seeds.surface_density_moment)
                   * value(perturbation.density_moments.at_surface);
            rhs += value(transpose.rhs_seeds.cmb_density_moment)
                   * value(perturbation.density_moments.at_cmb);
            REQUIRE(std::abs(lhs - rhs) < 1e-10 * std::max({1.0, std::abs(lhs), std::abs(rhs)}));
            REQUIRE(value(transpose.rhs_seeds.surface_reduced_stress) == Approx(z[0]));
            REQUIRE(value(transpose.rhs_seeds.cmb_reduced_stress) == Approx(-z[1]));
            REQUIRE(value(transpose.rhs_seeds.surface_density_moment) == Approx(gamma * z[2]));
            REQUIRE(value(transpose.rhs_seeds.cmb_density_moment) == Approx(gamma * z[3]));
          }
        }
    }
}

TEST_CASE("Self-gravitating geoid matrix density derivative")
{
  using namespace aspect;
  using namespace aspect::Postprocess;
  const SelfGravitatingGeoidOperatorInputs physical_inputs = inputs();
  const SelfGravitatingGeoidOperator operator_;
  const SelfGravitatingGeoidCoefficients forward = operator_.apply(physical_inputs);
  const double ratio = physical_inputs.inner_radius / physical_inputs.outer_radius;

  for (const unsigned int degree :
  {
    2u, 3u
  })
  {
    const double gamma = 4.0 * numbers::PI * constants::big_g /
                         (physical_inputs.surface_gravity * (2.0 * degree + 1.0));
    const std::array<std::array<std::array<double, 4>, 4>, 2> expected = {{{{
            {{physical_inputs.surface_gravity, 0., -physical_inputs.surface_gravity, 0.}},
            {{0., 0., 0., 0.}},
            {{-gamma * physical_inputs.outer_radius, 0., 0., 0.}},
            {{-gamma *physical_inputs.outer_radius *std::pow(ratio, degree), 0., 0., 0.}}
          }
        }, {{
            {{0., 0., 0., 0.}},
            {{0., -physical_inputs.surface_gravity, 0., physical_inputs.surface_gravity}},
            {{0., gamma *physical_inputs.inner_radius *std::pow(ratio, degree + 1), 0., 0.}},
            {{0., gamma * physical_inputs.inner_radius, 0., 0.}}
          }
        }
      }
    };
    for (const auto parameter :
    {
      SelfGravitatingMatrixDensityParameter::top_boundary_density,
                                            SelfGravitatingMatrixDensityParameter::bottom_boundary_density
    })
    {
      const auto derivative = SelfGravitatingGeoidOperator::matrix_density_derivative_for_degree(
                                physical_inputs, degree, parameter);
      const unsigned int parameter_index = parameter == SelfGravitatingMatrixDensityParameter::top_boundary_density ? 0 : 1;
      for (unsigned int row = 0; row < 4; ++row)
        for (unsigned int column = 0; column < 4; ++column)
          REQUIRE(derivative[row][column] == Approx(expected[parameter_index][row][column]));
    }

    SelfGravitatingGeoidCoefficients q;
    for (auto *field :
         {
           &q.surface_topography, &q.cmb_topography,
           &q.surface_geoid, &q.cmb_geoid
         })
      *field = coefficients();
    for (unsigned int order = 0; order <= degree; ++order)
      {
        const unsigned int index = q.surface_geoid.coefficient_index(degree, order);
        const double scale = 1.0 + index;
        q.surface_topography.cosine(index) = 0.11 * scale;
        q.cmb_topography.cosine(index) = -0.13 * scale;
        q.surface_geoid.cosine(index) = 0.17 * scale;
        q.cmb_geoid.cosine(index) = -0.19 * scale;
        q.surface_topography.sine(index) = -0.23 * scale;
        q.cmb_topography.sine(index) = 0.29 * scale;
        q.surface_geoid.sine(index) = -0.31 * scale;
        q.cmb_geoid.sine(index) = 0.37 * scale;
      }
    const SelfGravitatingGeoidTransposeCoefficients transpose =
      operator_.apply_transpose(physical_inputs, q);
    const SelfGravitatingMatrixDensitySensitivity sensitivity =
      operator_.matrix_density_sensitivity(physical_inputs, forward, transpose);

    const auto objective = [&q](const SelfGravitatingGeoidCoefficients &solution)
    {
      double value = 0.0;
      for (unsigned int index = 0; index < q.surface_geoid.cosine_coefficients().size(); ++index)
        value += q.surface_topography.cosine(index) * solution.surface_topography.cosine(index)
                 + q.cmb_topography.cosine(index) * solution.cmb_topography.cosine(index)
                 + q.surface_geoid.cosine(index) * solution.surface_geoid.cosine(index)
                 + q.cmb_geoid.cosine(index) * solution.cmb_geoid.cosine(index)
                 + q.surface_topography.sine(index) * solution.surface_topography.sine(index)
                 + q.cmb_topography.sine(index) * solution.cmb_topography.sine(index)
                 + q.surface_geoid.sine(index) * solution.surface_geoid.sine(index)
                 + q.cmb_geoid.sine(index) * solution.cmb_geoid.sine(index);
      return value;
    };
    for (const auto parameter :
    {
      SelfGravitatingMatrixDensityParameter::top_boundary_density,
                                            SelfGravitatingMatrixDensityParameter::bottom_boundary_density
    })
    {
      const double epsilon = 1.e-2;
      SelfGravitatingGeoidOperatorInputs plus = physical_inputs;
      SelfGravitatingGeoidOperatorInputs minus = physical_inputs;
      if (parameter == SelfGravitatingMatrixDensityParameter::top_boundary_density)
        {
          plus.top_boundary_density += epsilon;
          minus.top_boundary_density -= epsilon;
        }
      else
        {
          plus.bottom_boundary_density += epsilon;
          minus.bottom_boundary_density -= epsilon;
        }
      const double finite_difference =
        (objective(operator_.apply(plus)) - objective(operator_.apply(minus))) / (2.0 * epsilon);
      const double analytical = parameter == SelfGravitatingMatrixDensityParameter::top_boundary_density
                                ? sensitivity.top_boundary_density : sensitivity.bottom_boundary_density;
      REQUIRE(std::abs(finite_difference - analytical)
              < 1.e-8 * std::max({1.0, std::abs(finite_difference), std::abs(analytical)}));
    }
  }
}

TEST_CASE("Self-gravitating geoid matrix-density superposition")
{
  using namespace aspect::Postprocess;
  const SelfGravitatingGeoidOperatorInputs in = inputs();
  const SelfGravitatingGeoidOperator operator_;
  const SelfGravitatingGeoidCoefficients forward = operator_.apply(in);
  SelfGravitatingGeoidCoefficients top_seed;
  SelfGravitatingGeoidCoefficients bottom_seed;
  for (auto *field :
       {
         &top_seed.surface_topography, &top_seed.cmb_topography,
         &top_seed.surface_geoid, &top_seed.cmb_geoid,
         &bottom_seed.surface_topography, &bottom_seed.cmb_topography,
         &bottom_seed.surface_geoid, &bottom_seed.cmb_geoid
       })
    *field = coefficients();
  const unsigned int index = top_seed.surface_geoid.coefficient_index(2, 1);
  top_seed.surface_topography.cosine(index) = 0.7;
  top_seed.surface_geoid.sine(index) = -0.4;
  bottom_seed.cmb_topography.cosine(index) = -0.6;
  bottom_seed.cmb_geoid.sine(index) = 0.9;
  SelfGravitatingGeoidCoefficients combined_seed = top_seed;
  for (const auto fields :
  {
    std::make_pair(&combined_seed.surface_topography, &bottom_seed.surface_topography),
          std::make_pair(&combined_seed.cmb_topography, &bottom_seed.cmb_topography),
          std::make_pair(&combined_seed.surface_geoid, &bottom_seed.surface_geoid),
          std::make_pair(&combined_seed.cmb_geoid, &bottom_seed.cmb_geoid)
    })
  for (unsigned int i = 0; i < fields.first->size(); ++i)
    {
      fields.first->cosine(i) += fields.second->cosine(i);
      fields.first->sine(i) += fields.second->sine(i);
    }
  const SelfGravitatingMatrixDensitySensitivity top = operator_.matrix_density_sensitivity(
                                                        in, forward, operator_.apply_transpose(in, top_seed));
  const SelfGravitatingMatrixDensitySensitivity bottom = operator_.matrix_density_sensitivity(
                                                           in, forward, operator_.apply_transpose(in, bottom_seed));
  const SelfGravitatingMatrixDensitySensitivity combined = operator_.matrix_density_sensitivity(
                                                             in, forward, operator_.apply_transpose(in, combined_seed));
  REQUIRE(combined.top_boundary_density == Approx(top.top_boundary_density + bottom.top_boundary_density));
  REQUIRE(combined.bottom_boundary_density == Approx(top.bottom_boundary_density + bottom.bottom_boundary_density));
}

#ifdef DEAL_II_TRILINOS_WITH_SACADO
TEST_CASE("Self-gravitating geoid Sacado implicit pullback", "[self-gravity-ad]")
{
  using namespace aspect::Postprocess;
  using Input = SelfGravitatingGeoidOperatorInputs;
  using Output = SelfGravitatingGeoidCoefficients;
  const SelfGravitatingGeoidOperator op;
  auto in = inputs();
  in.density_above = 1000.;
  const auto x = op.apply(in);
  const std::array<SphericalHarmonicCoefficients Output::*,4> outputs =
  {{&Output::surface_topography, &Output::cmb_topography, &Output::surface_geoid, &Output::cmb_geoid}};
  const auto coefficient = [](auto &v, const unsigned int k, const unsigned int i,
                              const bool sine) -> decltype(auto)
  {
    auto &c = k==0 ? v.surface_reduced_stress : k==1 ? v.cmb_reduced_stress :
              k==2 ? v.density_moments.at_surface : v.density_moments.at_cmb;
    return sine ? c.sine(i) : c.cosine(i);
  };
  const auto size = x.surface_geoid.size();
  double max_hand = 0., max_rhs = 0., max_scalar = 0.;
  unsigned int hand_count = 0, fd_count = 0;
  // Four independent output fields and one mixed seed. Include every stored
  // sine and cosine slot, even the algebraically redundant sine at m=0.
  for (unsigned int test=0; test<5; ++test)
    {
      Output q = x;
      for (unsigned int k=0; k<4; ++k)
        for (unsigned int i=0; i<size; ++i)
          {
            const double w = (test==4 || test==k) ? (k+1.)*(i+1.)/17. : 0.;
            (q.*outputs[k]).cosine(i) = w;
            (q.*outputs[k]).sine(i) = -0.61*w;
          }
      const auto ad = op.sacado_pullback(in,x,q);
      const auto z = op.apply_transpose(in,q);
      const auto hand = op.matrix_density_sensitivity(in,x,z);
      const auto compare = [&](const double a, const double b, double &maximum, const double tolerance)
      {
        const double error = std::abs(a-b)/std::max({std::abs(a),std::abs(b),1.e-30});
        maximum = std::max(maximum,error);
        CAPTURE(test,a,b,error);
        REQUIRE(error<tolerance);
      };
      const auto analytic = [&](const double a, const double b)
      {
        ++hand_count;
        compare(a,b,max_hand,1.e-11);
      };
      analytic(ad.top_boundary_density,hand.top_boundary_density);
      analytic(ad.bottom_boundary_density,hand.bottom_boundary_density);
      // Difference outputs before pairing with q to reduce cancellation.
      const auto fd = [&](const auto &access, const double h)
      {
        auto plus = in, minus = in;
        access(plus) += h;
        access(minus) -= h;
        const auto a = op.apply(plus);
        const auto b = op.apply(minus);
        double sum = 0.;
        for (const auto field : outputs)
          for (unsigned int i=0; i<size; ++i)
            sum += (q.*field).cosine(i)*((a.*field).cosine(i)-(b.*field).cosine(i))
                   +(q.*field).sine(i)*((a.*field).sine(i)-(b.*field).sine(i));
        ++fd_count;
        return sum/(2.*h);
      };
      for (const auto parameter : {&Input::outer_radius, &Input::inner_radius, &Input::surface_gravity,
                                   &Input::top_boundary_density, &Input::bottom_boundary_density,
                                   &Input::density_above, &Input::density_below})
        {
          const auto access = [parameter](Input &v) -> double & { return v.*parameter; };
          // Eliminating h_s leaves Delta_rho_s*h_s = rho_s*N_s + tau_s/g.
          // Only h_s depends on density_above at fixed spectral inputs.
          if (parameter==&Input::density_above && test>=1 && test<=3)
            {
              const double difference = fd(access,100.);
              std::cout << "SG_ZERO test=" << test << " ad=" << ad.*parameter
                        << " fd=" << difference << std::endl;
              REQUIRE(std::abs(ad.*parameter)<1.e-12);
              REQUIRE(std::abs(difference)<1.e-12);
            }
          else
            compare(ad.*parameter,fd(access,1.e-5*(in.*parameter)),max_scalar,1.e-6);
        }
      const auto &r = z.rhs_seeds;
      const std::array<const SphericalHarmonicCoefficients *,4> reference =
      {{&r.surface_reduced_stress,&r.cmb_reduced_stress,&r.surface_density_moment,&r.cmb_density_moment}};
      for (unsigned int k=0; k<4; ++k)
        for (unsigned int i=0; i<size; ++i)
          for (const bool sine : {false,true})
            {
              const auto access = [=](Input &v) -> double &
              {
                return coefficient(v,k,i,sine);
              };
              const auto read = [=](const SphericalHarmonicCoefficients *c)
              {
                return sine ? c->sine(i) : c->cosine(i);
              };
              const double result = coefficient(ad,k,i,sine);
              analytic(result,read(reference[k]));
              // b is linear at fixed A. Use resolvable perturbations.
              compare(result,fd(access,k<2 ? 1.e4 : 1.e12),max_rhs,1.e-6);
            }
    }
  std::cout << "SG_AD hand_count=" << hand_count << " fd_count=" << fd_count
            << " hand=" << max_hand << " rhs_fd=" << max_rhs << " scalar_fd=" << max_scalar << std::endl;
}

// Timings are opt-in. Exclude the common forward solution and seed generation.
TEST_CASE("Benchmark self-gravity spectral pullback", "[.sg-timing]")
{
  using namespace aspect::Postprocess;
  const SelfGravitatingGeoidOperator op;
  for (const unsigned int last : {3u,16u,64u})
    {
      auto in = inputs();
      for (auto *c : {&in.surface_reduced_stress, &in.cmb_reduced_stress,
                      &in.density_moments.at_surface, &in.density_moments.at_cmb})
        c->reinit(2,last);
      const auto count = in.surface_reduced_stress.size();
      for (unsigned int i=0; i<count; ++i)
        {
          const double t = 1.+(i%7)*0.1;
          in.surface_reduced_stress.cosine(i) = 1.e5*t;
          in.cmb_reduced_stress.sine(i) = -2.e5*t;
          in.density_moments.at_surface.sine(i) = 3.e14*t;
          in.density_moments.at_cmb.cosine(i) = -4.e14*t;
        }
      const auto x = op.apply(in);
      const auto q = x; // J = 1/2 ||x||^2
      const auto hand = [&]()
      {
        const auto z = op.apply_transpose(in,q);
        return op.matrix_density_sensitivity(in,x,z).top_boundary_density;
      };
      const auto automatic = [&]()
      {
        return op.sacado_pullback(in,x,q).top_boundary_density;
      };
      REQUIRE(automatic()==Approx(hand()));
      const unsigned int repeats = 30000/count;
      volatile double sink = 0.;
      const auto measure = [&](const auto &run)
      {
        const auto start = std::chrono::steady_clock::now();
        for (unsigned int r=0; r<repeats; ++r)
          sink = run();
        return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/repeats;
      };
      std::array<double,9> a,b;
      for (unsigned int round=0; round<a.size(); ++round)
        {
          if (round%2==0) a[round] = measure(hand);
          b[round] = measure(automatic);
          if (round%2==1) a[round] = measure(hand);
        }
      std::sort(a.begin(),a.end());
      std::sort(b.begin(),b.end());
      REQUIRE(std::isfinite(sink));
      std::cout << "SG_TIMING degree=" << last << " real_slots=" << 2*count
                << " repeats=" << repeats << " analytic_us=" << a[4]
                << " ad_us=" << b[4] << " ratio=" << b[4]/a[4] << std::endl;
    }
}
#endif

TEST_CASE("Observation graph accumulates shared seeds before a single pullback", "[observation-graph]")
{
  using Graph = aspect::Adjoint::Objective::ObservationGraph<std::vector<double>>;
  Graph graph;
  std::vector<double> gradient;
  unsigned int calls = 0;
  const auto collect = [](double, double seed, auto &out) { out.push_back(seed); };
  const auto x = graph.input(2.,collect);
  const auto y = graph.input(3.,collect);
  graph.input(9.,collect); // Not reachable from this loss.
  const auto square = graph.map(x,[](double a) { return a*a; },
                                [&calls](double a,double,double q)
  {
    ++calls;
    return 2.*a*q;
  });
  const auto cube = graph.map(square,[](double a) { return a*a*a; },
                              [](double a,double,double q) { return 3.*a*a*q; });
  const auto product = graph.combine(x,y,[](double a,double b) { return a*b; },
                                     [](double a,double b,double,double q)
  {
    return std::make_pair(q*b,q*a);
  });
  // J = xy + x^6 + 2 x^2. The same parent occurs twice in one sum and
  // once through a different path. Leaf order must remain x, y.
  const auto loss = graph.sum(product,graph.sum(cube,graph.sum(square,square)));
  REQUIRE(loss.value()==78.);
  graph.reverse(loss,gradient);
  REQUIRE(calls==1);
  REQUIRE(gradient.size()==2);
  REQUIRE(gradient[0]==203.);
  REQUIRE(gradient[1]==2.);
  REQUIRE_THROWS_AS(graph.reverse(loss,gradient),std::logic_error);
  Graph other;
  REQUIRE_THROWS_AS(other.reverse(loss,gradient),std::logic_error);
}

TEST_CASE("Self-gravitating geoid with potential feedback disabled", "[sg-feedback]")
{
  using namespace aspect::Postprocess;
  auto in = inputs();
  in.density_above = 1000.;
  const SelfGravitatingGeoidOperator op;
  const auto coupled = op.apply(in);
  in.include_potential_feedback = false;
  const auto x = op.apply(in);
  const double top = in.top_boundary_density - in.density_above;
  const double bottom = in.density_below - in.bottom_boundary_density;
  for (unsigned int i=0; i<x.surface_geoid.size(); ++i)
    for (const bool sine : {false,true})
      {
        const auto read = [i,sine](const SphericalHarmonicCoefficients &c)
        {
          return sine ? c.sine(i) : c.cosine(i);
        };
        REQUIRE(read(x.surface_topography)==Approx(read(in.surface_reduced_stress)/(top*in.surface_gravity)));
        REQUIRE(read(x.cmb_topography)==Approx(-read(in.cmb_reduced_stress)/(bottom*in.surface_gravity)));
        REQUIRE(read(coupled.surface_topography)-read(x.surface_topography)
                ==Approx(in.top_boundary_density/top*read(coupled.surface_geoid)));
        REQUIRE(read(coupled.cmb_topography)-read(x.cmb_topography)==Approx(read(coupled.cmb_geoid)));
      }

  // With feedback off, (density contrast)*h is independent of the
  // boundary densities. Only the two height fields contribute to dJ/d rho.
  const auto z = op.apply_transpose(in,x);
  const auto hand = op.matrix_density_sensitivity(in,x,z);
  const auto norm_square = [](const SphericalHarmonicCoefficients &c)
  {
    double sum = 0.;
    for (unsigned int i=0; i<c.size(); ++i)
      sum += c.cosine(i)*c.cosine(i)+c.sine(i)*c.sine(i);
    return sum;
  };
  REQUIRE(hand.top_boundary_density==Approx(-norm_square(x.surface_topography)/top).margin(1.e-9));
  REQUIRE(hand.bottom_boundary_density==Approx(norm_square(x.cmb_topography)/bottom).margin(1.e-9));
#ifdef DEAL_II_TRILINOS_WITH_SACADO
  const auto dual = op.sacado_pullback(in,x,x);
  REQUIRE(dual.top_boundary_density==Approx(hand.top_boundary_density).margin(1.e-9));
  REQUIRE(dual.bottom_boundary_density==Approx(hand.bottom_boundary_density).margin(1.e-9));
#endif
}

TEST_CASE("Self-gravitating geoid single harmonic compressive loads")
{
  using namespace aspect;
  using namespace aspect::Postprocess;
  auto in = inputs();
  in.density_moments = {coefficients(), coefficients()};
  const double g = in.surface_gravity;
  const double R = in.outer_radius, r = in.inner_radius;
  const double dt = in.top_boundary_density - in.density_above;
  const double db = in.density_below - in.bottom_boundary_density;
  for (const unsigned int l : {2u, 3u})
    for (const bool surface : {true, false})
      for (const bool feedback : {true, false})
        {
          in.include_potential_feedback = feedback;
          in.surface_reduced_stress = in.cmb_reduced_stress = coefficients();
          const auto i = in.surface_reduced_stress.coefficient_index(l, l-1);
          const auto component = [i,l](auto &field) -> decltype(auto)
          {
            return l == 2 ? field.cosine(i) : field.sine(i);
          };
          const double load = 1.e5;
          component(surface ? in.surface_reduced_stress : in.cmb_reduced_stress) = load;
          const auto x = SelfGravitatingGeoidOperator().apply(in);

          // Pressure lifts the surface and depresses the CMB. For vacuum
          // above the surface the feedback adds N to each unloaded height.
          const double ht0 = surface ? load/(dt*g) : 0.;
          const double hb0 = surface ? 0. : -load/(db*g);
          const double gamma = 4.*numbers::PI*constants::big_g/((2*l+1)*g);
          const double a = gamma*R*dt, b = gamma*r*db*std::pow(r/R,l+1);
          const double c = gamma*R*dt*std::pow(r/R,l), d = gamma*r*db;
          const double det = (1.-a)*(1.-d)-b*c;
          const double ht = feedback ? ((1.-d)*ht0+b*hb0)/det : ht0;
          const double hb = feedback ? (c*ht0+(1.-a)*hb0)/det : hb0;
          REQUIRE(component(x.surface_topography) == Approx(ht).margin(1.e-12));
          REQUIRE(component(x.cmb_topography) == Approx(hb).margin(1.e-12));
          REQUIRE(component(x.surface_geoid) == Approx(a*ht+b*hb));
          REQUIRE(component(x.cmb_geoid) == Approx(c*ht+d*hb));
          const auto top = scale_surface_topography_geoid_harmonics(x.surface_topography,R,g,dt);
          const auto bottom = scale_cmb_topography_geoid_harmonics(x.cmb_topography,R,r,g,db);
          REQUIRE(component(x.surface_geoid) == Approx(component(top)+component(bottom)));
        }
}
