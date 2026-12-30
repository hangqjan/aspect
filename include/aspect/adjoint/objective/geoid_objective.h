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

#ifndef _aspect_adjoint_objective_geoid_objective_h
#define _aspect_adjoint_objective_geoid_objective_h

#include <aspect/adjoint/objective/graph_objective.h>
#include <aspect/postprocess/geoid_harmonics.h>

namespace aspect
{
  namespace Adjoint
  {
    /**
     * A coefficient-space geoid objective for the non-self-gravitating
     * mantle-density, surface-dynamic-topography, and CMB-dynamic-topography
     * contributions. The topography branches contribute to one shared
     * physical Stokes adjoint; the mantle-density branch is a direct
     * observation-operator transpose.
     */
    template <int dim>
    class GeoidObjective : public Objective::GraphObjective<dim>, public Objective::NativeConservativeInterface<dim>
    {
      public:
        static
        void
        declare_parameters (ParameterHandler &prm);

        void
        parse_parameters (ParameterHandler &prm) override;
        std::set<std::string> required_forward_postprocessors() const override;
        Objective::NativeConservativeSeed<dim> native_conservative_seed() const override;

      private:
        using Base = Objective::GraphObjective<dim>;
        using Graph = typename Base::Graph;
        using Result = typename Base::Result;
        using Scalar = typename Base::Scalar;
        Scalar build(Graph &, bool evaluating) const override;
        /** Return the spherical-shell radius and the surface gravity magnitude. */
        std::pair<double, double>
        operator_context() const;

        using Spectrum = typename Base::Spectrum;
        Spectrum prediction(Graph &) const;

        /** Assemble the G0-compatible seed for the surface topography branch. */
        void
        assemble_surface_topography_seed(const Objective::Harmonics &seed,
                                         LinearAlgebra::BlockVector &topography_adjoint,
                                         double &top_area,
                                         double &surface_pressure_weight) const;

        /** Assemble the G0-compatible seed for the CMB topography branch. */
        void
        assemble_cmb_topography_seed(const Objective::Harmonics &seed,
                                         LinearAlgebra::BlockVector &topography_adjoint,
                                     double &bottom_area,
                                     double &bottom_pressure_weight) const;

        /** Construct q_N=W(N-N_obs) in the shared coefficient layout. */
        Postprocess::SphericalHarmonicCoefficients
        coefficient_seed() const;

        bool write_coefficients=false;
        bool automatic_loss=false;
        double coefficient_residual_scale=1;
        unsigned int minimum_degree;
        unsigned int maximum_degree;
        Postprocess::SphericalHarmonicCoefficients observed_coefficients;
        /** One nonnegative diagonal weight per degree/order, shared by cos/sin. */
        std::vector<double> weights;
        bool include_surface_topography;
        bool include_cmb_topography;
        double density_above;
        double density_below;
    };
  }
}

#endif
