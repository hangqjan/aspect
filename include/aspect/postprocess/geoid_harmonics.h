/*
  Copyright (C) 2011 - 2024 by the authors of the ASPECT code.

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

#ifndef _aspect_postprocess_geoid_harmonics_h
#define _aspect_postprocess_geoid_harmonics_h

#include <aspect/global.h>
#include <aspect/simulator_access.h>

#include <deal.II/lac/vector.h>

#include <iosfwd>
#include <vector>

namespace aspect
{
  namespace Postprocess
  {
    /**
     * Real spherical-harmonic coefficients in degree-major order. For every
     * degree l=l_min,...,l_max, orders m=0,...,l are stored consecutively;
     * cosine and sine components use the same index. The index is
     * (l*(l+1)-l_min*(l_min+1))/2+m. Harmonics are evaluated with ASPECT's
     * fully normalized real convention (Dahlen and Tromp, Appendix B.6),
     * including the Condon--Shortley phase.
     */
    class SphericalHarmonicCoefficients
    {
      public:
        /** Construct the valid degree-zero layout. */
        SphericalHarmonicCoefficients();

        /** Construct a zero-initialized coefficient set for [l_min,l_max]. */
        SphericalHarmonicCoefficients(const unsigned int minimum_degree,
                                      const unsigned int maximum_degree);

        /** Reset the degree range and zero all coefficient components. */
        void
        reinit(const unsigned int minimum_degree,
               const unsigned int maximum_degree);

        unsigned int minimum_degree() const;
        unsigned int maximum_degree() const;
        unsigned int size() const;

        double &cosine(const unsigned int index);
        double cosine(const unsigned int index) const;
        double &sine(const unsigned int index);
        double sine(const unsigned int index) const;

        const std::vector<double> &cosine_coefficients() const;
        const std::vector<double> &sine_coefficients() const;

        /** Replace both components after validating their common layout. */
        void
        set_coefficients(const std::vector<double> &cosine,
                         const std::vector<double> &sine);

        /** Return the shared storage index for a degree/order pair. */
        unsigned int
        coefficient_index (const unsigned int degree,
                           const unsigned int order) const;

        /** Evaluate the real spherical-harmonic expansion at (theta,phi). */
        double
        evaluate (const double theta,
                  const double phi) const;

      private:
        static unsigned int
        coefficient_count(const unsigned int minimum_degree,
                          const unsigned int maximum_degree);

        unsigned int stored_minimum_degree;
        unsigned int stored_maximum_degree;
        std::vector<double> cosine_values;
        std::vector<double> sine_values;
    };



    /**
     * Write one coefficient set as degree, order, cosine, and sine columns.
     *
     * Iteration follows the invariant degree-major layout owned by
     * SphericalHarmonicCoefficients, so callers never maintain a parallel
     * manual coefficient index.
     */
    void
    write_spherical_harmonic_coefficients(
      std::ostream &output,
      const SphericalHarmonicCoefficients &coefficients);



    /**
     * Compute the density-only contribution to the geoid at @p reference_radius.
     * The result is the forward operator A_rho applied to the current material
     * density field, including the r^{-1}(r/R)^{l+1} radial weighting,
     * 4*pi*G/(g_s*(2*l+1)) scaling, and MPI reduction.
     */
    template <int dim>
    SphericalHarmonicCoefficients
    compute_density_geoid_harmonics (const SimulatorAccess<dim> &simulator_access,
                                     const unsigned int minimum_degree,
                                     const unsigned int maximum_degree,
                                     const double reference_radius,
                                     const double surface_gravity);

    /**
     * Apply the discrete transpose of compute_density_geoid_harmonics() to
     * @p coefficient_seed. The returned values are cell averages, indexed by
     * active-cell index, and use the same volume quadrature as the forward
     * density integral. Only locally owned cell entries are populated.
     */
    template <int dim>
    Vector<double>
    compute_density_geoid_transpose (const SimulatorAccess<dim> &simulator_access,
                                     const SphericalHarmonicCoefficients &coefficient_seed,
                                     const double reference_radius,
                                     const double surface_gravity);

    /**
     * Fast $O(l_{\max}^2)$ evaluator for orthonormal real spherical harmonics
     * matching Utilities::real_spherical_harmonic(l, m, theta, phi) to
     * machine precision using precomputed three-term Associated Legendre
     * recurrence coefficients and azimuthal angle-addition recurrences.
     */
    class RealSphericalHarmonicEvaluator
    {
      public:
        explicit RealSphericalHarmonicEvaluator(const unsigned int max_degree);

        /**
         * Evaluate all real spherical harmonics for 0 <= m <= l <= max_degree
         * at colatitude @p theta and longitude @p phi. Results are stored in
         * cosine_values[idx(l, m)] and sine_values[idx(l, m)] where
         * idx(l, m) = l * (l + 1) / 2 + m.
         */
        void
        evaluate(const double theta,
                 const double phi,
                 std::vector<double> &cosine_values,
                 std::vector<double> &sine_values) const;

        /**
         * Evaluate directly from a 3D Cartesian point (x, y, z) without
         * calling transcendental trigonometric functions.
         */
        void
        evaluate_cartesian(const double x,
                           const double y,
                           const double z,
                           const double radius,
                           std::vector<double> &cosine_values,
                           std::vector<double> &sine_values) const;

        static unsigned int
        flat_index(const unsigned int degree,
                   const unsigned int order)
        {
          return (degree * (degree + 1)) / 2 + order;
        }

        unsigned int
        maximum_degree() const
        {
          return max_degree_value;
        }

        unsigned int
        total_modes() const
        {
          return total_mode_count;
        }

      private:
        void
        evaluate_from_trig(const double cos_theta,
                           const double sin_theta,
                           const double cos_phi,
                           const double sin_phi,
                           std::vector<double> &cosine_values,
                           std::vector<double> &sine_values) const;

        unsigned int max_degree_value;
        unsigned int total_mode_count;
        std::vector<double> diag_factor;
        std::vector<double> subdiag_factor;
        std::vector<double> rec_a;
        std::vector<double> rec_b;
    };

    /**
     * Apply the discrete density transpose of one of the two raw volume
     * moments used by the coupled self-gravitating geoid operator.  The
     * surface moment uses r^l/R^(l+1), whereas the CMB moment uses
     * R_c^l/r^(l+1).  Returned values are locally owned cell averages,
     * consistent with compute_density_geoid_transpose().
     */
    enum class SelfGravitatingDensityMoment
    {
      surface,
      cmb
    };

    template <int dim>
    Vector<double>
    compute_self_gravitating_density_moment_transpose(
      const SimulatorAccess<dim> &simulator_access,
      const SphericalHarmonicCoefficients &coefficient_seed,
      const double outer_radius,
      const double inner_radius,
      const SelfGravitatingDensityMoment moment);

    /**
     * Fused single-pass transpose of both surface and CMB volume density
     * moments. Evaluates the real spherical-harmonic basis once per
     * quadrature point and returns {surface_kernel, cmb_kernel} matching two
     * separate calls to compute_self_gravitating_density_moment_transpose().
     */
    template <int dim>
    std::pair<Vector<double>, Vector<double>>
    compute_self_gravitating_density_moment_transposes(
      const SimulatorAccess<dim> &simulator_access,
      const SphericalHarmonicCoefficients &surface_seed,
      const SphericalHarmonicCoefficients &cmb_seed,
      const double outer_radius,
      const double inner_radius);

    /** Compute the surface dynamic-topography contribution to the geoid. */
    SphericalHarmonicCoefficients
    scale_surface_topography_geoid_harmonics(
      const SphericalHarmonicCoefficients &topography_coefficients,
      const double reference_radius,
      const double surface_gravity,
      const double surface_density_contrast);

    /** Compute the CMB topography contribution from projected coefficients. */
    SphericalHarmonicCoefficients
    scale_cmb_topography_geoid_harmonics(
      const SphericalHarmonicCoefficients &topography_coefficients,
      const double reference_radius,
      const double cmb_radius,
      const double surface_gravity,
      const double cmb_density_contrast);

    /** Compute the surface dynamic-topography contribution to the geoid. */
    template <int dim>
    SphericalHarmonicCoefficients
    compute_surface_topography_geoid_harmonics(
      const SimulatorAccess<dim> &simulator_access,
      const LinearAlgebra::BlockVector &topography,
      const unsigned int minimum_degree,
      const unsigned int maximum_degree,
      const double reference_radius,
      const double surface_gravity,
      const double surface_density_contrast);

    /** Apply the coefficient-space transpose of the surface geoid operator. */
    SphericalHarmonicCoefficients
    compute_surface_topography_geoid_transpose(
      const SphericalHarmonicCoefficients &coefficient_seed,
      const double reference_radius,
      const double surface_gravity,
      const double surface_density_contrast);

    /** Compute the CMB dynamic-topography contribution to the geoid. */
    template <int dim>
    SphericalHarmonicCoefficients
    compute_cmb_topography_geoid_harmonics(
      const SimulatorAccess<dim> &simulator_access,
      const LinearAlgebra::BlockVector &topography,
      const unsigned int minimum_degree,
      const unsigned int maximum_degree,
      const double reference_radius,
      const double cmb_radius,
      const double surface_gravity,
      const double cmb_density_contrast);

    /** Apply the coefficient-space transpose of the CMB geoid operator. */
    SphericalHarmonicCoefficients
    compute_cmb_topography_geoid_transpose(
      const SphericalHarmonicCoefficients &coefficient_seed,
      const double reference_radius,
      const double cmb_radius,
      const double surface_gravity,
      const double cmb_density_contrast);
  }
}

#endif
