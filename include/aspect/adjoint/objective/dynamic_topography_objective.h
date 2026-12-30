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

#ifndef _aspect_adjoint_objective_dynamic_topography_objective_h
#define _aspect_adjoint_objective_dynamic_topography_objective_h

#include <aspect/adjoint/objective/objective_functional.h>
#include <aspect/utilities.h>

#include <deal.II/base/parsed_function.h>
#include <deal.II/dofs/dof_handler.h>

#include <string>
#include <vector>

namespace aspect
{
  namespace Adjoint
  {
    /**
     * A class that implements the instantaneous dynamic topography objective
     * functional. It evaluates a surface dynamic topography misfit, assembles
     * the corresponding top-boundary adjoint right hand side, and contributes
     * direct density and viscosity kernel terms associated with the objective.
     *
     * @ingroup Adjoint
     */
    template <int dim>
    class DynamicTopographyObjective : public Objective::Interface<dim>,
      public Objective::InstantaneousInterface<dim>
    {
      public:
        /**
         * Constructor.
         */
        DynamicTopographyObjective ();

        /**
         * Declare the parameters used by this objective functional.
         */
        static
        void
        declare_parameters (ParameterHandler &prm);

        /**
         * Read the parameters used by this objective functional.
         */
        void
        parse_parameters (ParameterHandler &prm) override;

        /**
         * Evaluate one half of the squared surface dynamic topography misfit.
         *
         * @return The scalar value of the objective functional.
         */
        double
        evaluate() const override;

        /**
         * Assemble the top-boundary adjoint right hand side associated with
         * the dynamic topography objective.
         *
         * @param[in,out] rhs The adjoint right hand side vector to which this
         * objective adds its contribution.
         */
        void
        assemble_adjoint_right_hand_side(LinearAlgebra::BlockVector &right_hand_side) const override;

        /**
         * Add direct density and viscosity kernel terms associated with the
         * dynamic topography objective.
         *
         * @param objective_name The objective functional name used to identify
         * the contributions in @p kernels.
         * @param[in,out] kernels The repository to which this objective adds
         * direct kernel contributions.
         */
        void
        add_direct_kernel_contributions(const std::string &objective_name,
                                        KernelRepository<dim> &kernels) const override;

        /**
         * Return the forward postprocessors required by this objective.
         *
         * @return A set containing the dynamic topography postprocessor name.
         */
        std::set<std::string>
        required_forward_postprocessors() const override;

      private:
        /**
         * Assemble the dynamic-topography seed in the existing temperature
         * support-point DoF representation. The two scalar outputs retain the
         * quadrature-space contraction required by the mean-pressure
         * transpose.
         */
        void
        assemble_surface_topography_seed(LinearAlgebra::BlockVector &topography_adjoint,
                                         double &top_area,
                                         double &surface_pressure_weight) const;

        /** Read and locate the configured discrete surface observations. */
        void
        initialize_point_data_observations() const;

        /** Return the locally owned point-observation predictions. */
        std::vector<double>
        point_data_predictions() const;

        /**
         * Compute the point-data objective value and exact per-observation
         * adjoint seeds (supporting diagonal or spatially correlated covariance
         * C = D R(L) D and independent per-domain datum removal).
         */
        double
        compute_point_data_misfit_and_seeds(const std::vector<double> &predictions,
                                            std::vector<double> &local_seeds) const;

        /** Evaluate the discrete point-data objective. */
        double
        evaluate_point_data() const;

        /** Assemble the exact point-interpolation transpose into the CBF field. */
        void
        assemble_point_data_seed(LinearAlgebra::BlockVector &topography_adjoint,
                                 double &top_area,
                                 double &surface_pressure_weight) const;

        /**
         * Return the prescribed target dynamic topography at @p position.
         */
        double
        target_topography (const Point<dim> &position) const;

        /**
         * The currently selected target topography model.
         */
        std::string target_topography_model;

        /**
         * A function object representing the target topography.
         */
        Functions::ParsedFunction<dim> target_topography_function;

        /**
         * The coordinate representation in which the target function is
         * evaluated.
         */
        Utilities::Coordinates::CoordinateSystem target_coordinate_system;

        struct PointDataRecord
        {
          double longitude_degrees;
          double latitude_degrees;
          double target;
          double uncertainty;
          unsigned int domain_id;
        };

        struct LocalPointDataRecord
        {
          typename DoFHandler<dim>::active_cell_iterator cell;
          Point<dim> unit_point;
          Point<dim> position;
          double target;
          double uncertainty;
          double area;
          unsigned int global_index;
          unsigned int domain_id;
        };

        struct PointDataDomain
        {
          unsigned int domain_id;
          double correlation_length_degrees;
          double weight;
          double observed_area;
          std::vector<unsigned int> global_indices;
          std::vector<double> inv_diag_scale;
          std::vector<double> cholesky_R;
          std::vector<double> c_inv_ones;
          double ones_c_inv_ones;
        };

        /** Parsed rows from a longitude/latitude/value/uncertainty point table. */
        std::vector<PointDataRecord> point_data_records;

        /** File and statistical policy for the point-data target model. */
        std::string point_data_file;
        double point_data_bin_width_degrees;
        double point_data_uncertainty_floor;
        bool remove_point_data_weighted_residual_mean;
        std::vector<double> point_data_correlation_lengths_degrees;
        std::vector<double> point_data_domain_weights;

        /** Lazily located records owned by this MPI rank. */
        mutable bool point_data_initialized;
        mutable std::vector<LocalPointDataRecord> local_point_data_records;
        mutable std::vector<PointDataDomain> point_data_domains;
        mutable double point_data_observed_area;
    };
  }
}

#endif
