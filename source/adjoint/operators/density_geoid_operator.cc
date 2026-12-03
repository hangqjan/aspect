/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/density_geoid_operator.h>
#include <aspect/geometry_model/spherical_shell.h>
#include <aspect/utilities.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>
#include <cmath>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    DensityGeoidOperator<dim>::DensityGeoidOperator(const Simulator<dim> &simulator)
    {
      this->initialize_simulator(simulator);
    }

    template <int dim>
    void DensityGeoidOperator<dim>::for_each_density_covector(
      const Postprocess::SphericalHarmonicCoefficients &seed,
      const double reference_radius,
      const double surface_gravity,
      const Consumer &consume) const
    {
      AssertThrow(dim == 3 && typeid(this->get_geometry_model()) == typeid(GeometryModel::SphericalShell<dim>),
                  ExcMessage("Density geoid sample pullback requires the native 3D spherical shell."));
      AssertThrow(std::isfinite(reference_radius) && reference_radius > 0 &&
                  std::isfinite(surface_gravity) && surface_gravity > 0 && consume,
                  ExcMessage("Density geoid pullback requires fixed positive finite radius/gravity and a consumer."));
      for (unsigned int i = 0; i < seed.size(); ++i)
        AssertThrow(std::isfinite(seed.cosine(i)) && std::isfinite(seed.sine(i)),
                    ExcMessage("Density geoid coefficient seeds must be finite."));

      const QGauss<dim> quadrature(this->introspection().polynomial_degree.temperature);
      FEValues<dim> values(this->get_mapping(), this->get_fe(), quadrature,
                           update_quadrature_points | update_JxW_values);
      std::vector<double> weighted_dual(quadrature.size());
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            values.reinit(cell);
            std::fill(weighted_dual.begin(), weighted_dual.end(), 0.0);
            for (unsigned int q = 0; q < quadrature.size(); ++q)
              {
                const auto &point = values.quadrature_point(q);
                const auto spherical = Utilities::Coordinates::cartesian_to_spherical_coordinates(point);
                const double radius = point.norm();
                AssertThrow(std::isfinite(radius) && radius > 0,
                            ExcMessage("Density geoid sample radius must be positive and finite."));
                for (unsigned int degree = seed.minimum_degree(); degree <= seed.maximum_degree(); ++degree)
                  {
                    const double scale = 4 * numbers::PI * constants::big_g /
                                         (surface_gravity * (2 * degree + 1) * radius) *
                                         std::pow(radius / reference_radius, degree + 1);
                    for (unsigned int order = 0; order <= degree; ++order)
                      {
                        const auto harmonic = Utilities::real_spherical_harmonic(degree, order, spherical[2], spherical[1]);
                        const auto index = seed.coefficient_index(degree, order);
                        weighted_dual[q] += scale * (seed.cosine(index) * harmonic.first + seed.sine(index) * harmonic.second);
                      }
                  }
                weighted_dual[q] *= values.JxW(q);
                AssertThrow(std::isfinite(weighted_dual[q]), ExcMessage("Nonfinite density geoid sample covector."));
              }
            consume(cell, values.get_quadrature_points(), weighted_dual);
          }
    }

    template class DensityGeoidOperator<2>;
    template class DensityGeoidOperator<3>;
  }
}
