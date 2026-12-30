/*
  Copyright (C) 2011 - 2024 by the authors of ASPECT.
  This file is part of ASPECT.
*/

#include <aspect/postprocess/self_gravitating_geoid_operator.h>

#include <aspect/material_model/interface.h>
#include <aspect/gravity_model/interface.h>
#include <aspect/geometry_model/spherical_shell.h>
#include <aspect/postprocess/boundary_densities.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/postprocess/forward_boundary_reduced_stress.h>
#include <aspect/utilities.h>

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>

#ifdef DEAL_II_TRILINOS_WITH_SACADO
#  include <deal.II/differentiation/ad.h>
#  include <Sacado_Fad_SFad.hpp>
#endif
#include <cmath>
#include <limits>

namespace aspect
{
  namespace Postprocess
  {
    namespace
    {
      void check_layout(const SphericalHarmonicCoefficients &c,
                        const unsigned int minimum_degree,
                        const unsigned int maximum_degree,
                        const std::string &name)
      {
        AssertThrow(c.minimum_degree() == minimum_degree && c.maximum_degree() == maximum_degree
                    && c.cosine_coefficients().size() == c.size()
                    && c.sine_coefficients().size() == c.size(),
                    ExcMessage("Self-gravitating geoid operator received an invalid " + name
                               + " harmonic layout."));
      }

      void check_operator_inputs(const SelfGravitatingGeoidOperatorInputs &in)
      {
        const unsigned int min_degree = in.density_moments.at_surface.minimum_degree();
        const unsigned int max_degree = in.density_moments.at_surface.maximum_degree();
        AssertThrow(min_degree >= 2,
                    ExcMessage("The coupled self-gravity operator requires l_min >= 2."));
        AssertThrow(in.outer_radius > 0.0 && in.inner_radius > 0.0 && in.inner_radius < in.outer_radius
                    && in.surface_gravity > 0.0,
                    ExcMessage("The coupled self-gravity operator requires positive ordered radii and gravity."));
        check_layout(in.density_moments.at_surface, min_degree, max_degree, "surface density moment");
        check_layout(in.density_moments.at_cmb, min_degree, max_degree, "CMB density moment");
        check_layout(in.surface_reduced_stress, min_degree, max_degree, "surface reduced stress");
        check_layout(in.cmb_reduced_stress, min_degree, max_degree, "CMB reduced stress");
        const double top_contrast = in.top_boundary_density - in.density_above;
        const double bottom_contrast = in.density_below - in.bottom_boundary_density;
        AssertThrow(std::abs(top_contrast) > std::numeric_limits<double>::min()
                    && std::abs(bottom_contrast) > std::numeric_limits<double>::min(),
                    ExcMessage("The coupled self-gravity operator encountered zero boundary density contrast."));
      }

      void set_layout(SphericalHarmonicCoefficients &coefficients,
                      const unsigned int minimum_degree,
                      const unsigned int maximum_degree)
      {
        coefficients.reinit(minimum_degree, maximum_degree);
      }

      template <typename Number>
      struct SpectralParameters
      {
        Number outer_radius, inner_radius, surface_gravity;
        Number top_boundary_density, bottom_boundary_density, density_above, density_below;
        bool include_potential_feedback;
      };

      template <typename Number>
      Number gravity_factor(const Number &gravity, const unsigned int degree)
      {
        return 4.0 * numbers::PI * constants::big_g / (gravity * (2.0 * degree + 1.0));
      }

      template <typename Number>
      std::array<Number,4>
      spectral_rhs(const Number &gamma, const Number &surface_stress, const Number &cmb_stress,
                   const Number &surface_moment, const Number &cmb_moment)
      {
        // CBF supplies compression-positive stress. Both heights increase radially outward.
        return {{surface_stress, -cmb_stress, gamma * surface_moment, gamma * cmb_moment}};
      }

      template <typename Number>
      std::array<std::array<Number,4>,4>
      spectral_matrix(const SpectralParameters<Number> &in, const unsigned int degree)
      {
        // For each (l,m) cosine or sine coefficient we solve A_l x_lm=b_lm
        // with
        //   x = [h_s, h_c, N_s, N_c]^T,
        // where h denotes boundary deflection and N the geoid perturbation at
        // the surface (s) and CMB (c). The first two rows are the linearized
        // normal-stress conditions. The last two rows evaluate the potential of
        // both displaced density interfaces at the two observation radii.
        const Number top_contrast = in.top_boundary_density - in.density_above;
        const Number bottom_contrast = in.density_below - in.bottom_boundary_density;

        // A degree-l surface density harmonic produces a potential proportional
        // to 4*pi*G/(g_s*(2l+1)). Radial continuation contributes powers of
        // r_c/r_s. These factors are independent of m, so one matrix is reused
        // for every order and for both real-harmonic components of a degree.
        using std::pow;
        const Number gamma = gravity_factor(in.surface_gravity, degree);
        const Number radius_ratio = in.inner_radius / in.outer_radius;
        // Hold both forcing moments and the potential rows fixed when
        // isolating the feedback of geoid height on boundary deflection.
        const double feedback = in.include_potential_feedback ? 1.0 : 0.0;
        return {{
            {{top_contrast * in.surface_gravity, 0.0, -feedback * in.top_boundary_density * in.surface_gravity, 0.0}},
            {{0.0, bottom_contrast * in.surface_gravity, 0.0, -feedback * bottom_contrast * in.surface_gravity}},
            { {
                -gamma *in.outer_radius * top_contrast,
                -gamma *in.inner_radius *pow(radius_ratio, degree + 1.0) *bottom_contrast, 1.0, 0.0
              }
            },
            { {
                -gamma *in.outer_radius *pow(radius_ratio, static_cast<double>(degree)) *top_contrast,
                -gamma *in.inner_radius * bottom_contrast, 0.0, 1.0
              }
            }
          }
        };
      }
    }

    std::array<std::array<double, 4>, 4>
    SelfGravitatingGeoidOperator::matrix_for_degree(
      const SelfGravitatingGeoidOperatorInputs &in,
      const unsigned int degree)
    {
      return spectral_matrix<double>({in.outer_radius, in.inner_radius, in.surface_gravity,
                                      in.top_boundary_density, in.bottom_boundary_density,
                                      in.density_above, in.density_below, in.include_potential_feedback}, degree);
    }



    std::array<std::array<double, 4>, 4>
    SelfGravitatingGeoidOperator::matrix_density_derivative_for_degree(
      const SelfGravitatingGeoidOperatorInputs &in,
      const unsigned int degree,
      const SelfGravitatingMatrixDensityParameter parameter)
    {
      check_operator_inputs(in);
      // This routine differentiates A_l only. RHS density moments are handled
      // separately by their volume-integral transpose. Keeping the two paths
      // separate is essential for the implicit-system derivative
      //   dJ/dp = z^T db/dp - z^T (dA/dp) x,
      // with A_l^T z=q.
      const double gamma = 4.0 * numbers::PI * constants::big_g
                           / (in.surface_gravity * (2.0 * degree + 1.0));
      const double radius_ratio = in.inner_radius / in.outer_radius;
      const double feedback = in.include_potential_feedback ? 1.0 : 0.0;
      if (parameter == SelfGravitatingMatrixDensityParameter::top_boundary_density)
        // d Delta_rho_t / d rho_bar_t = +1, while rho_bar_t also appears
        // explicitly in A(0,2).
        return {{
            {{in.surface_gravity, 0.0, -feedback * in.surface_gravity, 0.0}},
            {{0.0, 0.0, 0.0, 0.0}},
            {{-gamma * in.outer_radius, 0.0, 0.0, 0.0}},
            {{-gamma *in.outer_radius *std::pow(radius_ratio, degree), 0.0, 0.0, 0.0}}
          }
        };
      // Delta_rho_b = rho_below-rho_bar_b, so its derivative is -1.
      return {{
          {{0.0, 0.0, 0.0, 0.0}},
          {{0.0, -in.surface_gravity, 0.0, feedback * in.surface_gravity}},
          {{0.0, gamma *in.inner_radius *std::pow(radius_ratio, degree + 1), 0.0, 0.0}},
          {{0.0, gamma * in.inner_radius, 0.0, 0.0}}
        }
      };
    }

    std::array<std::array<double, 4>, 4>
    SelfGravitatingGeoidOperator::inverse(const std::array<std::array<double, 4>, 4> &matrix)
    {
      // Form [A|I] and use partial-pivoted Gauss-Jordan elimination. The
      // spectral block is only 4x4, so an explicit dense inverse keeps this
      // operator independent of Simulator and of a particular linear-algebra
      // backend. Partial pivoting is nevertheless required because stress and
      // potential rows have very different physical units and magnitudes.
      std::array<std::array<double, 8>, 4> augmented = {{}};
      for (unsigned int row = 0; row < 4; ++row)
        for (unsigned int column = 0; column < 4; ++column)
          {
            augmented[row][column] = matrix[row][column];
            augmented[row][column + 4] = (row == column ? 1.0 : 0.0);
          }
      for (unsigned int column = 0; column < 4; ++column)
        {
          // Select the largest remaining entry in this column before
          // normalizing the pivot row. This is the only row permutation; the
          // physical ordering of x is restored automatically in the inverse.
          unsigned int pivot = column;
          for (unsigned int row = column + 1; row < 4; ++row)
            if (std::abs(augmented[row][column]) > std::abs(augmented[pivot][column]))
              pivot = row;
          AssertThrow(std::abs(augmented[pivot][column]) > 1e-30,
                      ExcMessage("The coupled self-gravity 4x4 matrix is singular."));
          std::swap(augmented[column], augmented[pivot]);
          const double diagonal = augmented[column][column];
          for (double &entry : augmented[column]) entry /= diagonal;

          // Eliminate the pivot column from the other three rows. After the
          // fourth column, the left block is I and the right block is A^{-1}.
          for (unsigned int row = 0; row < 4; ++row)
            if (row != column)
              {
                const double factor = augmented[row][column];
                for (unsigned int entry = 0; entry < 8; ++entry)
                  augmented[row][entry] -= factor * augmented[column][entry];
              }
        }
      std::array<std::array<double, 4>, 4> result = {{}};
      for (unsigned int row = 0; row < 4; ++row)
        for (unsigned int column = 0; column < 4; ++column)
          result[row][column] = augmented[row][column + 4];
      return result;
    }

    SelfGravitatingGeoidCoefficients
    SelfGravitatingGeoidOperator::apply(const SelfGravitatingGeoidOperatorInputs &in) const
    {
      const unsigned int min_degree = in.density_moments.at_surface.minimum_degree();
      const unsigned int max_degree = in.density_moments.at_surface.maximum_degree();
      check_operator_inputs(in);

      // All output fields use exactly the density-moment harmonic layout. A
      // shared invariant layout prevents accidental mixing of degrees or of
      // triangular (l,m) indices between the four coupled unknowns.
      SelfGravitatingGeoidCoefficients out;
      for (SphericalHarmonicCoefficients *field :
           {
             &out.surface_topography, &out.cmb_topography,
             &out.surface_geoid, &out.cmb_geoid
           })
        set_layout(*field, min_degree, max_degree);
      for (unsigned int degree = min_degree; degree <= max_degree; ++degree)
        {
          // Spherical symmetry decouples different degrees and orders. Build
          // and invert A_l once, then apply it to every m and to the cosine and
          // sine systems. No MPI communication is needed in this spectral
          // solve because its input coefficients have already been reduced.
          const double gamma = gravity_factor(in.surface_gravity, degree);
          const std::array<std::array<double, 4>, 4> matrix = matrix_for_degree(in, degree);
          const auto inverse_matrix = inverse(matrix); // One factorization/inverse per degree.
          for (unsigned int order = 0; order <= degree; ++order)
            {
              const unsigned int index = in.density_moments.at_surface.coefficient_index(degree, order);
              for (const bool sine :
              {
                false, true
              })
              {
                const auto component = [sine, index](const SphericalHarmonicCoefficients &c)
                {
                  return sine ? c.sine(index) : c.cosine(index);
                };
                const auto rhs = spectral_rhs(gamma, component(in.surface_reduced_stress),
                                              component(in.cmb_reduced_stress),
                                              component(in.density_moments.at_surface),
                                              component(in.density_moments.at_cmb));

                // Compute x=A_l^{-1}b. The explicit residual is retained as a
                // scale-independent health metric; it catches singular or
                // badly scaled physical configurations without changing the
                // computed coefficients.
                std::array<double, 4> x = {{}};
                std::array<double, 4> residual = {{}};
                double rhs_norm = 0.0, residual_norm = 0.0;
                for (unsigned int row = 0; row < 4; ++row)
                  {
                    for (unsigned int col = 0; col < 4; ++col) x[row] += inverse_matrix[row][col] * rhs[col];
                    rhs_norm += rhs[row] * rhs[row];
                  }
                for (unsigned int row = 0; row < 4; ++row)
                  {
                    for (unsigned int col = 0; col < 4; ++col) residual[row] += matrix[row][col] * x[col];
                    residual[row] -= rhs[row];
                    residual_norm += residual[row] * residual[row];
                  }
                out.maximum_normalized_residual = std::max(out.maximum_normalized_residual,
                                                           std::sqrt(residual_norm) / std::max(std::sqrt(rhs_norm), 1e-30));
                const auto store = [sine, index](SphericalHarmonicCoefficients &c,
                                                 const double value)
                {
                  if (sine) c.sine(index) = value;
                  else c.cosine(index) = value;
                };

                // Store all four components at the same invariant (l,m)
                // index. The sine branch at m=0 is harmless and remains zero
                // for a consistent real-spherical-harmonic projection.
                store(out.surface_topography, x[0]);
                store(out.cmb_topography, x[1]);
                store(out.surface_geoid, x[2]);
                store(out.cmb_geoid, x[3]);
              }
            }
        }
      return out;
    }

    SelfGravitatingGeoidTransposeCoefficients
    SelfGravitatingGeoidOperator::apply_transpose(
      const SelfGravitatingGeoidOperatorInputs &in,
      const SelfGravitatingGeoidCoefficients &solution_seed) const
    {
      return solve_transpose(in, solution_seed, true);
    }

    SelfGravitatingGeoidTransposeCoefficients
    SelfGravitatingGeoidOperator::solve_transpose(
      const SelfGravitatingGeoidOperatorInputs &in,
      const SelfGravitatingGeoidCoefficients &solution_seed,
      const bool hand_rhs) const
    {
      const unsigned int min_degree = in.density_moments.at_surface.minimum_degree();
      const unsigned int max_degree = in.density_moments.at_surface.maximum_degree();
      check_operator_inputs(in);
      // If the forward solve is x=A^{-1}b and q=dJ/dx, reverse mode first
      // solves
      //   A^T z = q.
      // It then sends z to the RHS dependencies, including the signs and
      // gamma factors used when b was assembled. The z coefficients are also
      // retained because parameter derivatives of A require -z^T(dA)x.
      for (const auto field :
      {
        std::make_pair(&solution_seed.surface_topography, "surface topography seed"),
              std::make_pair(&solution_seed.cmb_topography, "CMB topography seed"),
              std::make_pair(&solution_seed.surface_geoid, "surface geoid seed"),
              std::make_pair(&solution_seed.cmb_geoid, "CMB geoid seed")
        })
      check_layout(*field.first, min_degree, max_degree, field.second);

      SelfGravitatingGeoidTransposeCoefficients out;
      for (SphericalHarmonicCoefficients *field :
           {
             &out.surface_topography, &out.cmb_topography,
             &out.surface_geoid, &out.cmb_geoid,
             &out.rhs_seeds.surface_reduced_stress,
             &out.rhs_seeds.cmb_reduced_stress,
             &out.rhs_seeds.surface_density_moment,
             &out.rhs_seeds.cmb_density_moment
           })
        set_layout(*field, min_degree, max_degree);

      for (unsigned int degree = min_degree; degree <= max_degree; ++degree)
        {
          const double gamma = 4.0 * numbers::PI * constants::big_g
                               / (in.surface_gravity * (2.0 * degree + 1.0));
          const std::array<std::array<double, 4>, 4> matrix = matrix_for_degree(in, degree);
          std::array<std::array<double, 4>, 4> transpose = {{}};
          for (unsigned int row = 0; row < 4; ++row)
            for (unsigned int column = 0; column < 4; ++column)
              transpose[row][column] = matrix[column][row];
          const auto inverse_transpose = inverse(transpose); // One factorization per degree.

          // As in the forward operator, one degree block serves every order
          // and both real components. This ordering must match apply() so the
          // discrete identity <q,A^{-1}b>=<A^{-T}q,b> holds coefficient-wise.
          for (unsigned int order = 0; order <= degree; ++order)
            {
              const unsigned int index = solution_seed.surface_topography.coefficient_index(degree, order);
              for (const bool sine :
              {
                false, true
              })
              {
                const auto component = [sine, index](const SphericalHarmonicCoefficients &c)
                {
                  return sine ? c.sine(index) : c.cosine(index);
                };
                const std::array<double, 4> q = {{
                    component(solution_seed.surface_topography),
                    component(solution_seed.cmb_topography),
                    component(solution_seed.surface_geoid),
                    component(solution_seed.cmb_geoid)
                  }
                };
                // z=A^{-T}q is both the solution adjoint and the unscaled RHS
                // adjoint. Compute a transpose residual independently of the
                // forward residual to diagnose errors in matrix orientation.
                std::array<double, 4> z = {{}};
                std::array<double, 4> residual = {{}};
                double q_norm = 0.0, residual_norm = 0.0;
                for (unsigned int row = 0; row < 4; ++row)
                  {
                    for (unsigned int column = 0; column < 4; ++column)
                      z[row] += inverse_transpose[row][column] * q[column];
                    q_norm += q[row] * q[row];
                  }
                for (unsigned int row = 0; row < 4; ++row)
                  {
                    for (unsigned int column = 0; column < 4; ++column)
                      residual[row] += transpose[row][column] * z[column];
                    residual[row] -= q[row];
                    residual_norm += residual[row] * residual[row];
                  }
                out.maximum_normalized_residual = std::max(out.maximum_normalized_residual,
                                                           std::sqrt(residual_norm) / std::max(std::sqrt(q_norm), 1e-30));
                const auto store = [sine, index](SphericalHarmonicCoefficients &c,
                                                 const double value)
                {
                  if (sine) c.sine(index) = value;
                  else c.cosine(index) = value;
                };
                store(out.surface_topography, z[0]);
                store(out.cmb_topography, z[1]);
                store(out.surface_geoid, z[2]);
                store(out.cmb_geoid, z[3]);

                if (!hand_rhs)
                  continue;
                // Reverse the exact forward RHS construction. This uses the
                // same convention as DynamicTopography: tau_s/(Delta_rho_s g)
                // and tau_c/((rho_m-rho_below) g) are the outward surface
                // and CMB deflections, respectively:
                // b=[tau_s, -tau_c, gamma*M_s, gamma*M_c]^T.
                store(out.rhs_seeds.surface_reduced_stress, z[0]);
                store(out.rhs_seeds.cmb_reduced_stress, -z[1]);
                store(out.rhs_seeds.surface_density_moment, gamma * z[2]);
                store(out.rhs_seeds.cmb_density_moment, gamma * z[3]);
              }
            }
        }
      return out;
    }



#ifdef DEAL_II_TRILINOS_WITH_SACADO
    SelfGravitatingGeoidOperatorInputs
    SelfGravitatingGeoidOperator::sacado_pullback(
      const SelfGravitatingGeoidOperatorInputs &in,
      const SelfGravitatingGeoidCoefficients &x,
      const SelfGravitatingGeoidCoefficients &solution_seed) const
    {
      auto z = solve_transpose(in, solution_seed, false);
      const unsigned int first = in.surface_reduced_stress.minimum_degree();
      const unsigned int last = in.surface_reduced_stress.maximum_degree();
      for (const auto *field : {&x.surface_topography, &x.cmb_topography, &x.surface_geoid, &x.cmb_geoid})
        check_layout(*field, first, last, "forward solution");

      // Seven shared parameters and four independent inputs per real mode.
      // Reuse the local directions across modes, keeping memory independent
      // of the number of global differentiation directions.
      constexpr int n = 11;
      using AD = Sacado::Fad::SFad<double,n>;
      const SpectralParameters<AD> parameters =
      {
        AD(n,0,in.outer_radius), AD(n,1,in.inner_radius), AD(n,2,in.surface_gravity),
        AD(n,3,in.top_boundary_density), AD(n,4,in.bottom_boundary_density),
        AD(n,5,in.density_above), AD(n,6,in.density_below), in.include_potential_feedback
      };
      SelfGravitatingGeoidOperatorInputs dual{};
      // The solve allocated coefficient storage but skipped the hand RHS map.
      dual.surface_reduced_stress = std::move(z.rhs_seeds.surface_reduced_stress);
      dual.cmb_reduced_stress = std::move(z.rhs_seeds.cmb_reduced_stress);
      dual.density_moments.at_surface = std::move(z.rhs_seeds.surface_density_moment);
      dual.density_moments.at_cmb = std::move(z.rhs_seeds.cmb_density_moment);

      for (unsigned int degree = first; degree <= last; ++degree)
        {
          const auto matrix = spectral_matrix(parameters, degree);
          const AD gamma = gravity_factor(parameters.surface_gravity, degree);
          for (unsigned int order = 0; order <= degree; ++order)
            {
              const auto i = in.surface_reduced_stress.coefficient_index(degree, order);
              for (const bool sine : {false,true})
                {
                  const auto read = [i,sine](const SphericalHarmonicCoefficients &c)
                  {
                    return sine ? c.sine(i) : c.cosine(i);
                  };
                  const auto write = [i,sine](SphericalHarmonicCoefficients &c, const double v)
                  {
                    if (sine) c.sine(i) = v;
                    else c.cosine(i) = v;
                  };
                  const auto rhs = spectral_rhs(gamma, AD(n,7,read(in.surface_reduced_stress)),
                                                AD(n,8,read(in.cmb_reduced_stress)),
                                                AD(n,9,read(in.density_moments.at_surface)),
                                                AD(n,10,read(in.density_moments.at_cmb)));
                  const auto values = [&read](const auto &fields)
                  {
                    return std::array<double,4>{{read(fields.surface_topography), read(fields.cmb_topography),
                                                 read(fields.surface_geoid), read(fields.cmb_geoid)}};
                  };
                  const auto primal = values(x);
                  const auto adjoint = values(z);
                  // Freeze x and z. Only b and A are active in z^T (b - A x).
                  AD contraction = 0.;
                  for (unsigned int row = 0; row < 4; ++row)
                    {
                      AD residual = rhs[row];
                      for (unsigned int col = 0; col < 4; ++col)
                        residual -= matrix[row][col] * primal[col];
                      contraction += adjoint[row] * residual;
                    }
                  dual.outer_radius += contraction.dx(0);
                  dual.inner_radius += contraction.dx(1);
                  dual.surface_gravity += contraction.dx(2);
                  dual.top_boundary_density += contraction.dx(3);
                  dual.bottom_boundary_density += contraction.dx(4);
                  dual.density_above += contraction.dx(5);
                  dual.density_below += contraction.dx(6);
                  write(dual.surface_reduced_stress, contraction.dx(7));
                  write(dual.cmb_reduced_stress, contraction.dx(8));
                  write(dual.density_moments.at_surface, contraction.dx(9));
                  write(dual.density_moments.at_cmb, contraction.dx(10));
                }
            }
        }
      return dual;
    }
#endif

    SelfGravitatingMatrixDensitySensitivity
    SelfGravitatingGeoidOperator::matrix_density_sensitivity(
      const SelfGravitatingGeoidOperatorInputs &in,
      const SelfGravitatingGeoidCoefficients &forward_solution,
      const SelfGravitatingGeoidTransposeCoefficients &transpose_solution) const
    {
      check_operator_inputs(in);
      const unsigned int min_degree = in.density_moments.at_surface.minimum_degree();
      const unsigned int max_degree = in.density_moments.at_surface.maximum_degree();
      for (const auto field :
      {
        std::make_pair(&forward_solution.surface_topography, "forward surface topography"),
              std::make_pair(&forward_solution.cmb_topography, "forward CMB topography"),
              std::make_pair(&forward_solution.surface_geoid, "forward surface geoid"),
              std::make_pair(&forward_solution.cmb_geoid, "forward CMB geoid"),
              std::make_pair(&transpose_solution.surface_topography, "transpose surface topography"),
              std::make_pair(&transpose_solution.cmb_topography, "transpose CMB topography"),
              std::make_pair(&transpose_solution.surface_geoid, "transpose surface geoid"),
              std::make_pair(&transpose_solution.cmb_geoid, "transpose CMB geoid")
        })
      check_layout(*field.first, min_degree, max_degree, field.second);

      SelfGravitatingMatrixDensitySensitivity result;
      // Boundary mean densities enter the implicit matrix as well as other
      // forward quantities. For a matrix-only parameter p, differentiating
      // A(p)x=b gives dx/dp=-A^{-1}A_p x and therefore
      //   dJ/dp = -z^T A_p x,  A^T z=dJ/dx.
      // Sum this scalar contraction over every independent harmonic system.
      for (unsigned int degree = min_degree; degree <= max_degree; ++degree)
        {
          const auto top_derivative = matrix_density_derivative_for_degree(
                                        in, degree,
                                        SelfGravitatingMatrixDensityParameter::top_boundary_density);
          const auto bottom_derivative = matrix_density_derivative_for_degree(
                                           in, degree,
                                           SelfGravitatingMatrixDensityParameter::bottom_boundary_density);
          for (unsigned int order = 0; order <= degree; ++order)
            {
              const unsigned int index = forward_solution.surface_topography.coefficient_index(degree, order);
              for (const bool sine :
              {
                false, true
              })
              {
                const auto component = [sine, index](const SphericalHarmonicCoefficients &field)
                {
                  return sine ? field.sine(index) : field.cosine(index);
                };
                const std::array<double, 4> x = {{
                    component(forward_solution.surface_topography),
                    component(forward_solution.cmb_topography),
                    component(forward_solution.surface_geoid),
                    component(forward_solution.cmb_geoid)
                  }
                };
                const std::array<double, 4> z = {{
                    component(transpose_solution.surface_topography),
                    component(transpose_solution.cmb_topography),
                    component(transpose_solution.surface_geoid),
                    component(transpose_solution.cmb_geoid)
                  }
                };
                for (unsigned int row = 0; row < 4; ++row)
                  for (unsigned int column = 0; column < 4; ++column)
                    {
                      result.top_boundary_density -= z[row] * top_derivative[row][column] * x[column];
                      result.bottom_boundary_density -= z[row] * bottom_derivative[row][column] * x[column];
                    }
              }
            }
        }
      return result;
    }

    template <int dim>
    SelfGravitatingDensityMoments
    compute_self_gravitating_density_moments(const SimulatorAccess<dim> &access,
                                             const unsigned int min_degree, const unsigned int max_degree,
                                             const double outer_radius, const double inner_radius)
    {
      TimerOutput::Scope timer(access.get_computing_timer(),
                               "Self-gravity: volume density-moment projection");
      AssertThrow(dim == 3 && min_degree >= 2 && min_degree <= max_degree,
                  ExcMessage("Self-gravity density moments require 3D and l_min >= 2."));
      SelfGravitatingDensityMoments result;
      for (auto *c :
           {
             &result.at_surface, &result.at_cmb
           })
        c->reinit(min_degree, max_degree);
      const QGauss<dim> quadrature(access.introspection().polynomial_degree.temperature);
      FEValues<dim> values(access.get_mapping(), access.get_fe(), quadrature,
                           update_values | update_quadrature_points | update_JxW_values | update_gradients);
      MaterialModel::MaterialModelInputs<dim> material_input(quadrature.size(), access.n_compositional_fields());
      MaterialModel::MaterialModelOutputs<dim> material_output(quadrature.size(), access.n_compositional_fields());
      material_input.requested_properties = MaterialModel::MaterialProperties::density;

      // Project rho onto two solid-harmonic kernels. At the surface,
      //   M^s_lm = integral rho r^l/r_s^(l+1) Y_lm dV,
      // while at the CMB,
      //   M^c_lm = integral rho r_c^l/r^(l+1) Y_lm dV.
      // The real and imaginary parts returned by the utility are stored as
      // cosine and sine coefficients. Keep the local coefficient arrays and
      // make cells the outer loop: geometry, material inputs, and density are
      // independent of (l,m), whereas the prior mode-first ordering evaluated
      // the material model once per harmonic mode on every cell.
      std::vector<double> top_cosine(result.at_surface.size(), 0.0);
      std::vector<double> top_sine(result.at_surface.size(), 0.0);
      std::vector<double> bottom_cosine(result.at_cmb.size(), 0.0);
      std::vector<double> bottom_sine(result.at_cmb.size(), 0.0);
      const RealSphericalHarmonicEvaluator harmonic_evaluator(max_degree);
      std::vector<double> cos_y, sin_y;
      const double inv_outer = 1.0 / outer_radius;
      const unsigned int min_flat = RealSphericalHarmonicEvaluator::flat_index(min_degree, 0);
      for (const auto &cell : access.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            values.reinit(cell);
            material_input.reinit(values, cell, access.introspection(), access.get_solution());
            access.get_material_model().evaluate(material_input, material_output);
            for (unsigned int q = 0; q < quadrature.size(); ++q)
              {
                const Point<dim> &pos = material_input.position[q];
                const double radius = pos.norm();
                harmonic_evaluator.evaluate_cartesian(pos[0], pos[1], pos[2],
                                                      radius, cos_y, sin_y);
                const double density_weight = material_output.densities[q] * values.JxW(q);
                const double inv_r = 1.0 / radius;
                const double r_over_outer = radius * inv_outer;
                const double inner_over_r = inner_radius * inv_r;
                double w_surface = density_weight * std::pow(r_over_outer, static_cast<int>(min_degree)) * inv_outer;
                double w_cmb = density_weight * std::pow(inner_over_r, static_cast<int>(min_degree)) * inv_r;
                for (unsigned int degree = min_degree; degree <= max_degree; ++degree)
                  {
                    const unsigned int flat_base = RealSphericalHarmonicEvaluator::flat_index(degree, 0);
                    const unsigned int out_base = flat_base - min_flat;
                    for (unsigned int order = 0; order <= degree; ++order)
                      {
                        const double yc = cos_y[flat_base + order];
                        const double ys = sin_y[flat_base + order];
                        top_cosine[out_base + order] += w_surface * yc;
                        top_sine[out_base + order] += w_surface * ys;
                        bottom_cosine[out_base + order] += w_cmb * yc;
                        bottom_sine[out_base + order] += w_cmb * ys;
                      }
                    w_surface *= r_over_outer;
                    w_cmb *= inner_over_r;
                  }
              }
          }
      std::vector<double> surface_cosine(result.at_surface.size());
      std::vector<double> surface_sine(result.at_surface.size());
      std::vector<double> cmb_cosine(result.at_cmb.size());
      std::vector<double> cmb_sine(result.at_cmb.size());

      // Convert the rank-local cell integrals into replicated spectral input
      // for the small dense operator. All ranks then execute identical 4x4
      // solves, avoiding ownership-dependent coefficient values.
      Utilities::MPI::sum(top_cosine,
                          access.get_mpi_communicator(), surface_cosine);
      Utilities::MPI::sum(top_sine,
                          access.get_mpi_communicator(), surface_sine);
      Utilities::MPI::sum(bottom_cosine,
                          access.get_mpi_communicator(), cmb_cosine);
      Utilities::MPI::sum(bottom_sine,
                          access.get_mpi_communicator(), cmb_sine);
      result.at_surface.set_coefficients(surface_cosine, surface_sine);
      result.at_cmb.set_coefficients(cmb_cosine, cmb_sine);
      return result;
    }

    template <int dim>
    SelfGravitatingGeoidOperatorInputs
    compute_self_gravitating_geoid_inputs(const SimulatorAccess<dim> &access,
                                          const unsigned int minimum_degree,
                                          const unsigned int maximum_degree)
    {
      AssertThrow(dim == 3,
                  ExcMessage("The coupled self-gravity operator currently only works in 3D."));
      const auto *geometry = dynamic_cast<const GeometryModel::SphericalShell<dim> *>(
                               &access.get_geometry_model());
      AssertThrow(geometry != nullptr,
                  ExcMessage("The coupled self-gravity operator requires a spherical shell geometry."));
      const double outer_radius = geometry->outer_radius();
      const double inner_radius = geometry->inner_radius();
      Point<dim> surface_point;
      surface_point[0] = outer_radius;
      const double surface_gravity = access.get_gravity_model().gravity_vector(surface_point).norm();

      // Gather the three independent parts of the coupled model: mean density
      // contrasts from the boundary-density postprocessor, reduced normal
      // stresses from the forward Stokes state, and volume density moments.
      // This function performs Simulator-dependent data collection; the
      // spectral operator above remains a pure, independently testable map.
      const BoundaryDensities<dim> &boundary_densities =
        access.get_postprocess_manager().template get_matching_active_plugin<BoundaryDensities<dim>>();
      const DynamicTopography<dim> &dynamic_topography =
        access.get_postprocess_manager().template get_matching_active_plugin<DynamicTopography<dim>>();
      const BoundaryReducedStressHarmonics reduced_stress =
        ForwardBoundaryReducedStressProvider<dim>::compute(access, minimum_degree, maximum_degree,
                                                           outer_radius, inner_radius);
      return
      {
        compute_self_gravitating_density_moments(access, minimum_degree, maximum_degree,
        outer_radius, inner_radius),
        reduced_stress.surface, reduced_stress.cmb, outer_radius, inner_radius,
        surface_gravity, boundary_densities.density_at_top(), boundary_densities.density_at_bottom(),
        dynamic_topography.get_density_above(), dynamic_topography.get_density_below()
      };
    }

    template <int dim>
    SelfGravitatingGeoidCoefficients
    compute_self_gravitating_geoid_harmonics(const SimulatorAccess<dim> &access,
                                             const unsigned int minimum_degree,
                                             const unsigned int maximum_degree)
    {
      return SelfGravitatingGeoidOperator().apply(
               compute_self_gravitating_geoid_inputs(access, minimum_degree, maximum_degree));
    }
    template SelfGravitatingDensityMoments compute_self_gravitating_density_moments<2>(const SimulatorAccess<2> &, unsigned int, unsigned int, double, double);
    template SelfGravitatingDensityMoments compute_self_gravitating_density_moments<3>(const SimulatorAccess<3> &, unsigned int, unsigned int, double, double);
    template SelfGravitatingGeoidOperatorInputs compute_self_gravitating_geoid_inputs<2>(const SimulatorAccess<2> &, unsigned int, unsigned int);
    template SelfGravitatingGeoidOperatorInputs compute_self_gravitating_geoid_inputs<3>(const SimulatorAccess<3> &, unsigned int, unsigned int);
    template SelfGravitatingGeoidCoefficients compute_self_gravitating_geoid_harmonics<2>(const SimulatorAccess<2> &, unsigned int, unsigned int);
    template SelfGravitatingGeoidCoefficients compute_self_gravitating_geoid_harmonics<3>(const SimulatorAccess<3> &, unsigned int, unsigned int);
  }
}
