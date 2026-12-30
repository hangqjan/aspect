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

#include <aspect/adjoint/operators/artificial_viscosity_adjoint.h>
#include <aspect/adjoint/operators/material_model_adjoint.h>
#include <aspect/advection_field.h>
#include <aspect/simulator.h>

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <set>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    ArtificialViscosityAdjoint<dim>::ArtificialViscosityAdjoint(Simulator<dim> &simulator_object)
      :
      simulator(&simulator_object)
    {
      this->initialize_simulator(simulator_object);
    }



    template <int dim>
    std::vector<double>
    ArtificialViscosityAdjoint<dim>::assemble_coefficient_seed(const AdvectionField &advection_field,
                                                               const ForwardStateView<dim> &snapshot,
                                                               const LinearAlgebra::BlockVector &transpose_solution) const
    {
      AssertThrow(this->get_parameters().advection_stabilization_method
                  == Parameters<dim>::AdvectionStabilizationMethod::entropy_viscosity,
                  ExcMessage("ArtificialViscosityAdjoint currently supports only entropy-viscosity stabilization."));

      const Vector<double> &artificial_viscosity_per_cell =
        simulator->last_advection_artificial_viscosity_per_cell;
      const Vector<double> &minimum_physical_diffusion_per_cell =
        simulator->last_advection_physical_diffusion_min_per_cell;
      const Vector<double> &maximum_physical_diffusion_per_cell =
        simulator->last_advection_physical_diffusion_max_per_cell;
      AssertThrow(artificial_viscosity_per_cell.size()
                  == this->get_dof_handler().get_triangulation().n_active_cells(),
                  ExcMessage("The artificial-viscosity adjoint seed requires the advection "
                             "system to be assembled first so that the cellwise stabilization "
                             "coefficients are available."));
      AssertThrow(minimum_physical_diffusion_per_cell.size() == artificial_viscosity_per_cell.size() &&
                  maximum_physical_diffusion_per_cell.size() == artificial_viscosity_per_cell.size(),
                  ExcMessage("The artificial-viscosity adjoint seed requires cached physical diffusion "
                             "bounds from the same temperature advection assembly."));

      std::vector<double> coefficient_seed(artificial_viscosity_per_cell.size(), 0.0);

      const unsigned int quadrature_degree =
        this->get_fe().base_element(advection_field.base_element(this->introspection())).degree + 1;
      const QGauss<dim> quadrature_formula(quadrature_degree);
      const FEValuesExtractors::Scalar field_extractor =
        advection_field.scalar_extractor(this->introspection());

      FEValues<dim> fe_values(this->get_mapping(),
                              this->get_fe(),
                              quadrature_formula,
                              update_gradients |
                              update_quadrature_points |
                              update_JxW_values);

      std::vector<Tensor<1, dim>> field_gradients(quadrature_formula.size());
      std::vector<Tensor<1, dim>> transpose_gradients(quadrature_formula.size());

      // Reverse the stabilized diffusion contribution on each cell K. In the
      // forward residual the artificial coefficient enters as
      //
      //   R_i^K += dt * integral_K nu_K grad(q_n) . grad(phi_i) dx,
      //
      // where nu_K=max(kappa,nu_art,K) is constant on K. Contracting its
      // derivative with the advection adjoint z gives
      //
      //   bar(nu_art,K) = -dt * integral_K grad(z) . grad(q_n) dx.
      //
      // The sign is the one induced by the residual convention used by the
      // reverse time step. Cells where physical diffusion wins the
      // max(kappa,nu_art,K) active set receive no artificial-viscosity seed.
      // A strict inequality is required here: differentiating through a tie
      // would require a separately specified generalized derivative.
      // Ensure FEValues reads a ghosted vector even when a caller supplies an
      // owned-only solver output vector directly.
      LinearAlgebra::BlockVector owned_to_ghosted_z;
      const LinearAlgebra::BlockVector *z_view = &transpose_solution;
      const unsigned int field_block_index =
        advection_field.block_index(this->introspection());
      if (!transpose_solution.block(field_block_index).has_ghost_elements())
        {
          owned_to_ghosted_z.reinit(this->introspection().index_sets.system_partitioning,
                                    this->introspection().index_sets.system_relevant_partitioning,
                                    this->get_mpi_communicator());
          owned_to_ghosted_z = transpose_solution;
          z_view = &owned_to_ghosted_z;
        }

      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            const unsigned int active_cell_index = cell->active_cell_index();
            const double artificial_viscosity =
              artificial_viscosity_per_cell[active_cell_index];
            const double minimum_physical_diffusion =
              minimum_physical_diffusion_per_cell[active_cell_index];
            const double maximum_physical_diffusion =
              maximum_physical_diffusion_per_cell[active_cell_index];

            if (artificial_viscosity <= minimum_physical_diffusion)
              continue;

            AssertThrow(artificial_viscosity > maximum_physical_diffusion,
                        ExcMessage("The artificial-viscosity adjoint seed currently supports only cells "
                                   "where max(k, nu_art) selects the same branch at every quadrature point. "
                                   "A cell with mixed physical/artificial diffusion branches needs a "
                                   "quadrature-point active-set cache."));

            fe_values.reinit(cell);

            fe_values[field_extractor]
            .get_function_gradients(this->get_solution(),
                                    field_gradients);
            fe_values[field_extractor]
            .get_function_gradients(*z_view,
                                    transpose_gradients);

            for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
              coefficient_seed[active_cell_index] -=
                snapshot.time_step
                * (transpose_gradients[q] * field_gradients[q])
                * fe_values.JxW(q);
          }

      return coefficient_seed;
    }







    template <int dim>
    void
    ArtificialViscosityAdjoint<dim>::add_global_entropy_variation_transpose(
      const AdvectionField &advection_field,
      const double bar_entropy_variation,
      double &bar_average_field,
      LinearAlgebra::BlockVector &previous_field_adjoint,
      LinearAlgebra::BlockVector *previous_previous_field_adjoint,
      const GlobalEntropyScalars *cached_scalars) const
    {
      if (bar_entropy_variation == 0.0)
        return;

      const Quadrature<dim> &quadrature_formula =
        advection_field.is_temperature()
        ? this->introspection().quadratures.temperature
        : this->introspection().quadratures.compositional_fields[advection_field.compositional_variable];
      const unsigned int dofs_per_cell = this->get_fe().dofs_per_cell;
      const FEValuesExtractors::Scalar field_extractor =
        advection_field.scalar_extractor(this->introspection());
      const unsigned int field_component_index =
        advection_field.component_index(this->introspection());

      const double average_field =
        (cached_scalars != nullptr)
        ? cached_scalars->average_field
        : [this, &advection_field]()
      {
        const std::pair<double, double> range =
          simulator->get_extrapolated_advection_field_range(advection_field);
        return 0.5 * (range.first + range.second);
      }();

      // Match Simulator::get_entropy_variation(), which constructs FEValues
      // with the default Q1 mapping. Using a different mapping here shifts
      // both global_area and the selected extremum active set on curved shells.
      FEValues<dim> fe_values(this->get_fe(),
                              quadrature_formula,
                              update_values |
                              update_JxW_values);

      std::vector<double> old_field_values(quadrature_formula.size());
      std::vector<double> old_old_field_values(quadrature_formula.size());
      std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

      double global_min_entropy = 0.0;
      double global_max_entropy = 0.0;
      double global_area = 0.0;
      double average_entropy = 0.0;

      if (cached_scalars != nullptr && cached_scalars->has_entropy_statistics)
        {
          global_min_entropy = cached_scalars->min_entropy;
          global_max_entropy = cached_scalars->max_entropy;
          global_area = cached_scalars->global_area;
          average_entropy = cached_scalars->average_entropy;
        }
      else
        {
          double local_min_entropy = std::numeric_limits<double>::max();
          double local_max_entropy = std::numeric_limits<double>::lowest();
          double local_entropy_integrated = 0.0;
          double local_area = 0.0;

          for (const auto &cell : this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                fe_values.reinit(cell);
                fe_values[field_extractor].get_function_values(simulator->old_solution,
                                                               old_field_values);
                fe_values[field_extractor].get_function_values(simulator->old_old_solution,
                                                               old_old_field_values);
                for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
                  {
                    const double field_history =
                      0.5 * (old_field_values[q] + old_old_field_values[q]);
                    const double entropy =
                      (field_history - average_field) * (field_history - average_field);
                    local_min_entropy = std::min(local_min_entropy, entropy);
                    local_max_entropy = std::max(local_max_entropy, entropy);
                    local_entropy_integrated += entropy * fe_values.JxW(q);
                    local_area += fe_values.JxW(q);
                  }
              }

          global_min_entropy =
            -Utilities::MPI::max(-local_min_entropy, this->get_mpi_communicator());
          global_max_entropy =
            Utilities::MPI::max(local_max_entropy, this->get_mpi_communicator());
          const double global_entropy_integrated =
            Utilities::MPI::sum(local_entropy_integrated, this->get_mpi_communicator());
          global_area =
            Utilities::MPI::sum(local_area, this->get_mpi_communicator());
          average_entropy = global_entropy_integrated / global_area;
        }

      const bool upper_branch =
        (global_max_entropy - average_entropy)
        >= (average_entropy - global_min_entropy);
      const double bar_max_entropy = upper_branch ? bar_entropy_variation : 0.0;
      const double bar_min_entropy = upper_branch ? 0.0 : -bar_entropy_variation;
      const double bar_average_entropy = upper_branch
                                         ? -bar_entropy_variation
                                         : bar_entropy_variation;
      const double target_extremum =
        upper_branch ? global_max_entropy : global_min_entropy;
      const double extremum_tolerance =
        1e-12 * std::max({1.0,
                          std::abs(global_min_entropy),
                          std::abs(global_max_entropy)
                         });

      // Single full-mesh pass: scatter the volume-average contribution on every
      // cell while simultaneously recording the sparse list of cells whose
      // quadrature points tie on the selected global extremum plateau.
      struct ExtremumHit
      {
        typename DoFHandler<dim>::active_cell_iterator cell;
        unsigned int q;
        double field_history_minus_avg;
      };
      std::vector<ExtremumHit> extremum_hits;

      Vector<double> local_previous(dofs_per_cell);
      Vector<double> local_previous_previous(dofs_per_cell);
      double local_bar_average_field = 0.0;

      AssertThrow(previous_previous_field_adjoint != nullptr,
                  ExcInternalError());

      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            fe_values.reinit(cell);
            cell->get_dof_indices(local_dof_indices);
            fe_values[field_extractor].get_function_values(simulator->old_solution,
                                                           old_field_values);
            fe_values[field_extractor].get_function_values(simulator->old_old_solution,
                                                           old_old_field_values);
            local_previous = 0.0;
            local_previous_previous = 0.0;

            for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
              {
                const double field_history =
                  0.5 * (old_field_values[q] + old_old_field_values[q]);
                const double delta_q = field_history - average_field;
                const double entropy = delta_q * delta_q;

                if (std::abs(entropy - target_extremum) <= extremum_tolerance)
                  extremum_hits.push_back({cell, q, delta_q});

                const double bar_entropy =
                  bar_average_entropy * fe_values.JxW(q) / global_area;
                const double bar_field_history = 2.0 * delta_q * bar_entropy;
                local_bar_average_field += -2.0 * delta_q * bar_entropy;

                for (unsigned int i = 0; i < dofs_per_cell; ++i)
                  if (this->get_fe().system_to_component_index(i).first
                      == field_component_index)
                    {
                      const double contribution =
                        0.5 * bar_field_history
                        * fe_values[field_extractor].value(i, q);
                      local_previous(i) += contribution;
                      local_previous_previous(i) += contribution;
                    }
              }

            this->get_current_constraints().distribute_local_to_global(local_previous,
                                                                       local_dof_indices,
                                                                       previous_field_adjoint);
            this->get_current_constraints().distribute_local_to_global(local_previous_previous,
                                                                       local_dof_indices,
                                                                       *previous_previous_field_adjoint);
          }

      const unsigned int global_extremum_count =
        Utilities::MPI::sum(static_cast<unsigned int>(extremum_hits.size()),
                            this->get_mpi_communicator());
      const double bar_extremum_per_point =
        (global_extremum_count > 0)
        ? (upper_branch ? bar_max_entropy : bar_min_entropy)
          / static_cast<double>(global_extremum_count)
        : 0.0;

      // Sparse touch of only the extremum-hit cells (typically a tiny subset).
      if (bar_extremum_per_point != 0.0 && !extremum_hits.empty())
        {
          typename DoFHandler<dim>::active_cell_iterator last_cell;
          bool has_last_cell = false;
          for (const auto &hit : extremum_hits)
            {
              if (!has_last_cell || hit.cell != last_cell)
                {
                  fe_values.reinit(hit.cell);
                  hit.cell->get_dof_indices(local_dof_indices);
                  last_cell = hit.cell;
                  has_last_cell = true;
                }
              local_previous = 0.0;
              local_previous_previous = 0.0;
              const double bar_field_history =
                2.0 * hit.field_history_minus_avg * bar_extremum_per_point;
              local_bar_average_field +=
                -2.0 * hit.field_history_minus_avg * bar_extremum_per_point;

              for (unsigned int i = 0; i < dofs_per_cell; ++i)
                if (this->get_fe().system_to_component_index(i).first
                    == field_component_index)
                  {
                    const double contribution =
                      0.5 * bar_field_history
                      * fe_values[field_extractor].value(i, hit.q);
                    local_previous(i) += contribution;
                    local_previous_previous(i) += contribution;
                  }

              this->get_current_constraints().distribute_local_to_global(local_previous,
                                                                         local_dof_indices,
                                                                         previous_field_adjoint);
              this->get_current_constraints().distribute_local_to_global(local_previous_previous,
                                                                         local_dof_indices,
                                                                         *previous_previous_field_adjoint);
            }
        }

      previous_field_adjoint.compress(VectorOperation::add);
      previous_previous_field_adjoint->compress(VectorOperation::add);
      bar_average_field +=
        Utilities::MPI::sum(local_bar_average_field, this->get_mpi_communicator());
    }



    template <int dim>
    void
    ArtificialViscosityAdjoint<dim>::add_extrapolated_field_average_transpose(
      const AdvectionField &advection_field,
      const ForwardStateView<dim> &snapshot,
      const double bar_average_field,
      LinearAlgebra::BlockVector &previous_field_adjoint,
      LinearAlgebra::BlockVector *previous_previous_field_adjoint,
      const GlobalEntropyScalars *cached_scalars) const
    {
      if (bar_average_field == 0.0)
        return;

      if (snapshot.timestep_number > 1)
        AssertThrow(previous_previous_field_adjoint != nullptr,
                    ExcInternalError());

      const QIterated<dim> quadrature_formula(QTrapezoid<1>(),
                                              advection_field.polynomial_degree(this->introspection()));
      const unsigned int dofs_per_cell = this->get_fe().dofs_per_cell;
      const FEValuesExtractors::Scalar field_extractor =
        advection_field.scalar_extractor(this->introspection());
      const unsigned int field_component_index =
        advection_field.component_index(this->introspection());

      const std::pair<double, double> global_field_range =
        (cached_scalars != nullptr)
        ? cached_scalars->field_range
        : simulator->get_extrapolated_advection_field_range(advection_field);
      const double global_min_field = global_field_range.first;
      const double global_max_field = global_field_range.second;
      const double extremum_tolerance =
        1e-12 * std::max({1.0,
                          std::abs(global_min_field),
                          std::abs(global_max_field)
                         });

      FEValues<dim> fe_values(this->get_mapping(),
                              this->get_fe(),
                              quadrature_formula,
                              update_values);

      std::vector<double> old_field_values(quadrature_formula.size());
      std::vector<double> old_old_field_values(quadrature_formula.size());
      std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

      const double old_factor =
        (snapshot.timestep_number > 1)
        ? 1.0 + snapshot.time_step / snapshot.old_time_step
        : 1.0;
      const double old_old_factor =
        (snapshot.timestep_number > 1)
        ? -snapshot.time_step / snapshot.old_time_step
        : 0.0;

      // Single full-mesh scan: count active min/max hits and record the sparse
      // list of hit (cell, q) pairs so the scatter touches only those cells.
      struct RangeHit
      {
        typename DoFHandler<dim>::active_cell_iterator cell;
        unsigned int q;
        bool is_min;
        bool is_max;
      };
      std::vector<RangeHit> range_hits;
      unsigned int local_min_count = 0;
      unsigned int local_max_count = 0;

      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            fe_values.reinit(cell);
            fe_values[field_extractor].get_function_values(simulator->old_solution,
                                                           old_field_values);
            if (snapshot.timestep_number > 1)
              fe_values[field_extractor].get_function_values(simulator->old_old_solution,
                                                             old_old_field_values);

            for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
              {
                const double extrapolated_field =
                  (snapshot.timestep_number > 1)
                  ? old_factor * old_field_values[q] + old_old_factor * old_old_field_values[q]
                  : old_field_values[q];
                const bool hit_min =
                  std::abs(extrapolated_field - global_min_field) <= extremum_tolerance;
                const bool hit_max =
                  std::abs(extrapolated_field - global_max_field) <= extremum_tolerance;
                if (hit_min)
                  ++local_min_count;
                if (hit_max)
                  ++local_max_count;
                if (hit_min || hit_max)
                  range_hits.push_back({cell, q, hit_min, hit_max});
              }
          }

      const unsigned int global_min_count =
        Utilities::MPI::sum(local_min_count, this->get_mpi_communicator());
      const unsigned int global_max_count =
        Utilities::MPI::sum(local_max_count, this->get_mpi_communicator());
      AssertThrow(global_min_count > 0 && global_max_count > 0,
                  ExcInternalError());

      this->get_pcout() << "   "
                        << (advection_field.is_temperature() ? "Temperature" : "Composition")
                        << "-advection extrapolated field range active min/max locations = "
                        << global_min_count << "/" << global_max_count
                        << std::endl;

      const double bar_min_extrapolated =
        0.5 * bar_average_field / static_cast<double>(global_min_count);
      const double bar_max_extrapolated =
        0.5 * bar_average_field / static_cast<double>(global_max_count);

      Vector<double> local_previous(dofs_per_cell);
      Vector<double> local_previous_previous(dofs_per_cell);

      // Sparse scatter touching ONLY cells that hit global min or max.
      if (!range_hits.empty())
        {
          typename DoFHandler<dim>::active_cell_iterator last_cell;
          bool has_last_cell = false;
          for (const auto &hit : range_hits)
            {
              if (!has_last_cell || hit.cell != last_cell)
                {
                  fe_values.reinit(hit.cell);
                  hit.cell->get_dof_indices(local_dof_indices);
                  last_cell = hit.cell;
                  has_last_cell = true;
                }
              local_previous = 0.0;
              local_previous_previous = 0.0;

              double bar_extrapolated_field = 0.0;
              if (hit.is_min)
                bar_extrapolated_field += bar_min_extrapolated;
              if (hit.is_max)
                bar_extrapolated_field += bar_max_extrapolated;

              for (unsigned int i = 0; i < dofs_per_cell; ++i)
                if (this->get_fe().system_to_component_index(i).first
                    == field_component_index)
                  {
                    const double phi_field =
                      fe_values[field_extractor].value(i, hit.q);
                    local_previous(i) +=
                      old_factor * bar_extrapolated_field * phi_field;
                    if (snapshot.timestep_number > 1)
                      local_previous_previous(i) +=
                        old_old_factor * bar_extrapolated_field * phi_field;
                  }

              this->get_current_constraints().distribute_local_to_global(local_previous,
                                                                         local_dof_indices,
                                                                         previous_field_adjoint);
              if (snapshot.timestep_number > 1)
                this->get_current_constraints().distribute_local_to_global(local_previous_previous,
                                                                           local_dof_indices,
                                                                           *previous_previous_field_adjoint);
            }
        }

      previous_field_adjoint.compress(VectorOperation::add);
      if (snapshot.timestep_number > 1)
        previous_previous_field_adjoint->compress(VectorOperation::add);
    }



















    template <int dim>
    void
    ArtificialViscosityAdjoint<dim>::add_estimator_transpose(
      const AdvectionField &advection_field,
      const ForwardStateView<dim> &snapshot,
      const std::vector<double> &coefficient_seed,
      LinearAlgebra::BlockVector &previous_field_adjoint,
      LinearAlgebra::BlockVector *previous_previous_field_adjoint,
      LinearAlgebra::BlockVector &previous_stokes_adjoint_rhs,
      LinearAlgebra::BlockVector *previous_previous_stokes_adjoint_rhs,
      std::vector<LinearAlgebra::BlockVector> *previous_composition_adjoints,
      std::vector<LinearAlgebra::BlockVector> *previous_previous_composition_adjoints) const
    {
      // The transpose of a zero coefficient seed is exactly zero. Returning
      // here also avoids calling compress(add) on untouched vectors, whose
      // preceding action may legitimately have been an insert from another
      // reverse contribution.
      const bool locally_active_seed =
        std::any_of(coefficient_seed.begin(), coefficient_seed.end(),
                    [](const double value)
      {
        return value != 0.0;
      });
      if (Utilities::MPI::max(locally_active_seed ? 1 : 0,
                              this->get_mpi_communicator()) == 0)
        return;

      // Keep the nonlocal assembly state of this operator separate from the
      // three persistent reverse-history slots. Those slots rotate between
      // reverse steps, while the entropy-viscosity active set (and hence the
      // set of off-processor constrained DoFs) can change at every step.
      // Reusing an Epetra_FEVector for both patterns can force Epetra to
      // rebuild its exporter during GlobalAssemble(). On large MPI runs that
      // rebuild has been observed to deadlock in ComputeRecvs_(). Assemble
      // this operator into fresh, owned-only accumulators instead, compress
      // each once, and merge their owned entries into the persistent slots
      // after all collective communication is complete.
      const auto initialize_accumulator = [](LinearAlgebra::BlockVector &vector,
                                             const LinearAlgebra::BlockVector &prototype)
      {
        // The diagnostics intentionally pass a locally-relevant vector,
        // whereas the production reverse sweep passes an owned-only one.
        // Copy the exact block maps from the destination rather than assuming
        // the system partitioning, so the subsequent owned-entry merge is
        // valid for both callers.
        vector = prototype;
        vector = 0.0;
      };

      LinearAlgebra::BlockVector estimator_previous_field_adjoint;
      LinearAlgebra::BlockVector estimator_previous_stokes_adjoint_rhs;
      initialize_accumulator(estimator_previous_field_adjoint, previous_field_adjoint);
      initialize_accumulator(estimator_previous_stokes_adjoint_rhs,
                             previous_stokes_adjoint_rhs);

      LinearAlgebra::BlockVector estimator_previous_previous_field_adjoint;
      LinearAlgebra::BlockVector estimator_previous_previous_stokes_adjoint_rhs;
      if (snapshot.timestep_number > 1)
        {
          AssertThrow(previous_previous_field_adjoint != nullptr
                      && previous_previous_stokes_adjoint_rhs != nullptr,
                      ExcInternalError());
          initialize_accumulator(estimator_previous_previous_field_adjoint,
                                 *previous_previous_field_adjoint);
          initialize_accumulator(estimator_previous_previous_stokes_adjoint_rhs,
                                 *previous_previous_stokes_adjoint_rhs);
        }

      std::vector<LinearAlgebra::BlockVector> estimator_previous_composition_adjoints;
      std::vector<LinearAlgebra::BlockVector> estimator_previous_previous_composition_adjoints;
      if (previous_composition_adjoints != nullptr)
        {
          estimator_previous_composition_adjoints.resize(previous_composition_adjoints->size());
          for (unsigned int c = 0; c < estimator_previous_composition_adjoints.size(); ++c)
            initialize_accumulator(estimator_previous_composition_adjoints[c],
                                   (*previous_composition_adjoints)[c]);
        }
      if (snapshot.timestep_number > 1
          && previous_previous_composition_adjoints != nullptr)
        {
          estimator_previous_previous_composition_adjoints.resize(
            previous_previous_composition_adjoints->size());
          for (unsigned int c = 0;
               c < estimator_previous_previous_composition_adjoints.size();
               ++c)
            initialize_accumulator(estimator_previous_previous_composition_adjoints[c],
                                   (*previous_previous_composition_adjoints)[c]);
        }

      std::vector<LinearAlgebra::BlockVector> *const estimator_previous_composition_ptr =
        previous_composition_adjoints == nullptr
        ? nullptr
        : &estimator_previous_composition_adjoints;
      std::vector<LinearAlgebra::BlockVector> *const estimator_previous_previous_composition_ptr =
        previous_previous_composition_adjoints == nullptr
        ? nullptr
        : &estimator_previous_previous_composition_adjoints;

      const unsigned int stabilization_alpha =
        this->get_parameters().stabilization_alpha;
      AssertThrow(stabilization_alpha == 1 || stabilization_alpha == 2,
                  ExcMessage("The strict artificial-viscosity estimator adjoint supports only alpha = 1 or alpha = 2."));
      const unsigned int quadrature_degree =
        this->get_fe().base_element(advection_field.base_element(this->introspection())).degree
        + (this->get_parameters().stokes_velocity_degree + 1) / 2;
      const QGauss<dim> quadrature_formula(quadrature_degree);
      const unsigned int dofs_per_cell = this->get_fe().dofs_per_cell;
      const FEValuesExtractors::Scalar field_extractor =
        advection_field.scalar_extractor(this->introspection());

      // Compute all global EV scalars ONCE per reverse step and reuse them
      // across the local estimator loop, add_global_entropy_variation_transpose,
      // and add_extrapolated_field_average_transpose.
      GlobalEntropyScalars cached_scalars;
      cached_scalars.field_range =
        simulator->get_extrapolated_advection_field_range(advection_field);
      cached_scalars.average_field =
        0.5 * (cached_scalars.field_range.first + cached_scalars.field_range.second);
      cached_scalars.global_field_variation =
        cached_scalars.field_range.second - cached_scalars.field_range.first;
      cached_scalars.global_max_velocity =
        simulator->get_maximal_velocity(simulator->old_solution);

      if (stabilization_alpha == 2)
        {
          // Match Simulator::get_entropy_variation() (default Q1 mapping).
          const Quadrature<dim> &entropy_quadrature =
            advection_field.is_temperature()
            ? this->introspection().quadratures.temperature
            : this->introspection().quadratures.compositional_fields[advection_field.compositional_variable];
          FEValues<dim> entropy_fe_values(this->get_fe(),
                                          entropy_quadrature,
                                          update_values | update_JxW_values);
          std::vector<double> entropy_old(entropy_quadrature.size());
          std::vector<double> entropy_old_old(entropy_quadrature.size());
          double local_min_entropy = std::numeric_limits<double>::max();
          double local_max_entropy = std::numeric_limits<double>::lowest();
          double local_entropy_integrated = 0.0;
          double local_area = 0.0;

          for (const auto &cell : this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                entropy_fe_values.reinit(cell);
                entropy_fe_values[field_extractor].get_function_values(simulator->old_solution,
                                                                       entropy_old);
                entropy_fe_values[field_extractor].get_function_values(simulator->old_old_solution,
                                                                       entropy_old_old);
                for (unsigned int q = 0; q < entropy_fe_values.n_quadrature_points; ++q)
                  {
                    const double field_history =
                      0.5 * (entropy_old[q] + entropy_old_old[q]);
                    const double diff = field_history - cached_scalars.average_field;
                    const double entropy = diff * diff;
                    local_min_entropy = std::min(local_min_entropy, entropy);
                    local_max_entropy = std::max(local_max_entropy, entropy);
                    local_entropy_integrated += entropy * entropy_fe_values.JxW(q);
                    local_area += entropy_fe_values.JxW(q);
                  }
              }

          cached_scalars.min_entropy =
            -Utilities::MPI::max(-local_min_entropy, this->get_mpi_communicator());
          cached_scalars.max_entropy =
            Utilities::MPI::max(local_max_entropy, this->get_mpi_communicator());
          const double global_entropy_integrated =
            Utilities::MPI::sum(local_entropy_integrated, this->get_mpi_communicator());
          cached_scalars.global_area =
            Utilities::MPI::sum(local_area, this->get_mpi_communicator());
          cached_scalars.average_entropy =
            global_entropy_integrated / cached_scalars.global_area;
          cached_scalars.entropy_variation =
            std::max(cached_scalars.max_entropy - cached_scalars.average_entropy,
                     cached_scalars.average_entropy - cached_scalars.min_entropy);
          cached_scalars.has_entropy_statistics = true;
        }
      else
        cached_scalars.entropy_variation = numbers::signaling_nan<double>();

      const double average_field = cached_scalars.average_field;
      const double global_field_variation = cached_scalars.global_field_variation;
      const double global_entropy_variation = cached_scalars.entropy_variation;
      const double global_max_velocity = cached_scalars.global_max_velocity;

      // The forward cell coefficient is the smaller of a transport cap and
      // an entropy-residual estimate:
      //
      //   nu_max = beta h a_max u_max,
      //   nu_E2  = c_R h^2 max_q(|R_q| |q_q-q_avg|) / Delta_E,
      //   nu_E1  = c_R h L u_max max_q|R_q|
      //            / (u_global (q_global,max-q_global,min)),
      //   nu_art = min(nu_max,nu_Ealpha).
      //
      // Here a=rho*C_p for temperature and one for composition. The remainder
      // of this routine first reconstructs the active quadrature points and
      // branch, then traverses these expressions in reverse order.

      FEValues<dim> fe_values(this->get_mapping(),
                              this->get_fe(),
                              quadrature_formula,
                              update_values |
                              update_gradients |
                              update_hessians |
                              update_quadrature_points);

      std::vector<double> old_field_values(quadrature_formula.size());
      std::vector<double> old_old_field_values(quadrature_formula.size());
      std::vector<Tensor<1, dim>> old_field_gradients(quadrature_formula.size());
      std::vector<Tensor<1, dim>> old_old_field_gradients(quadrature_formula.size());
      std::vector<double> old_field_laplacians(quadrature_formula.size());
      std::vector<double> old_old_field_laplacians(quadrature_formula.size());
      std::vector<Tensor<1, dim>> old_velocity_values(quadrature_formula.size());
      std::vector<Tensor<1, dim>> old_old_velocity_values(quadrature_formula.size());
      std::vector<SymmetricTensor<2, dim>> old_strain_rates(quadrature_formula.size());
      std::vector<SymmetricTensor<2, dim>> old_old_strain_rates(quadrature_formula.size());
      std::vector<double> old_temperature_values(quadrature_formula.size());
      std::vector<double> old_old_temperature_values(quadrature_formula.size());
      std::vector<double> old_pressure_values(quadrature_formula.size());
      std::vector<double> old_old_pressure_values(quadrature_formula.size());
      std::vector<std::vector<double>> old_composition_values(this->introspection().n_compositional_fields,
                                                               std::vector<double>(quadrature_formula.size()));
      std::vector<std::vector<double>> old_old_composition_values(this->introspection().n_compositional_fields,
                                                                   std::vector<double>(quadrature_formula.size()));

      Vector<double> local_previous_field(dofs_per_cell);
      Vector<double> local_previous_previous_field(dofs_per_cell);
      Vector<double> local_previous_stokes(dofs_per_cell);
      Vector<double> local_previous_previous_stokes(dofs_per_cell);
      std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

      const Vector<double> &minimum_physical_diffusion_per_cell =
        simulator->last_advection_physical_diffusion_min_per_cell;
      const Vector<double> &maximum_physical_diffusion_per_cell =
        simulator->last_advection_physical_diffusion_max_per_cell;
      double local_bar_global_entropy_variation = 0.0;
      double local_bar_average_field = 0.0;
      const bool use_bdf2_scheme = (snapshot.timestep_number > 1);
      const unsigned int n_q_points = quadrature_formula.size();

      // Hoist material-model scratch containers outside the cell loop so each
      // active cell reuses them with zero heap allocations and evaluates the
      // material model at most ONCE per cell.
      MaterialModel::MaterialModelInputs<dim> in(n_q_points,
                                                 this->n_compositional_fields());
      MaterialModel::MaterialModelOutputs<dim> out(n_q_points,
                                                   this->n_compositional_fields());
      in.requested_properties =
        MaterialModel::MaterialProperties::equation_of_state_properties |
        MaterialModel::MaterialProperties::thermal_conductivity;
      MaterialModelOutputAdjoints<dim> bar_out(n_q_points);
      MaterialModelInputAdjoints<dim> bar_in(n_q_points,
                                             this->n_compositional_fields());
      const MaterialModelAdjoint<dim> material_model_adjoint(*simulator);
      const MaterialModelInputAdjointScatter<dim> material_input_scatter(*simulator);
      std::vector<double> advection_prefactor_values(n_q_points, 1.0);
      std::vector<double> conductivity_values(n_q_points, 0.0);

      // Work cell by cell because the forward estimator stores one
      // artificial-viscosity coefficient per active cell. Only cells with a
      // nonzero seed and an artificial-diffusion active branch participate in
      // the reverse pass.
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            const unsigned int active_cell_index = cell->active_cell_index();
            const double bar_nu = coefficient_seed[active_cell_index];
            if (bar_nu == 0.0)
              continue;

            const double artificial_viscosity =
              simulator->last_advection_artificial_viscosity_per_cell[active_cell_index];
            if (artificial_viscosity <= minimum_physical_diffusion_per_cell[active_cell_index])
              continue;

            AssertThrow(artificial_viscosity > maximum_physical_diffusion_per_cell[active_cell_index],
                        ExcMessage("The artificial-viscosity estimator adjoint currently supports only cells "
                                   "where max(k, nu_art) selects the same branch at every quadrature point."));

            fe_values.reinit(cell);
            cell->get_dof_indices(local_dof_indices);

            fe_values[field_extractor]
            .get_function_values(simulator->old_solution,
                                 old_field_values);
            fe_values[field_extractor]
            .get_function_values(simulator->old_old_solution,
                                 old_old_field_values);
            fe_values[field_extractor]
            .get_function_gradients(simulator->old_solution,
                                    old_field_gradients);
            fe_values[field_extractor]
            .get_function_gradients(simulator->old_old_solution,
                                    old_old_field_gradients);
            fe_values[field_extractor]
            .get_function_laplacians(simulator->old_solution,
                                     old_field_laplacians);
            fe_values[field_extractor]
            .get_function_laplacians(simulator->old_old_solution,
                                     old_old_field_laplacians);
            fe_values[this->introspection().extractors.velocities]
            .get_function_values(simulator->old_solution,
                                 old_velocity_values);
            fe_values[this->introspection().extractors.velocities]
            .get_function_values(simulator->old_old_solution,
                                 old_old_velocity_values);
            fe_values[this->introspection().extractors.velocities]
            .get_function_symmetric_gradients(simulator->old_solution,
                                              old_strain_rates);
            fe_values[this->introspection().extractors.velocities]
            .get_function_symmetric_gradients(simulator->old_old_solution,
                                              old_old_strain_rates);
            if (advection_field.is_temperature())
              {
                fe_values[this->introspection().extractors.temperature]
                .get_function_values(simulator->old_solution,
                                     old_temperature_values);
                fe_values[this->introspection().extractors.temperature]
                .get_function_values(simulator->old_old_solution,
                                     old_old_temperature_values);
                fe_values[this->introspection().extractors.pressure]
                .get_function_values(simulator->old_solution,
                                     old_pressure_values);
                fe_values[this->introspection().extractors.pressure]
                .get_function_values(simulator->old_old_solution,
                                     old_old_pressure_values);
                for (unsigned int c = 0; c < this->introspection().n_compositional_fields; ++c)
                  {
                    fe_values[this->introspection().extractors.compositional_fields[c]]
                    .get_function_values(simulator->old_solution,
                                         old_composition_values[c]);
                    fe_values[this->introspection().extractors.compositional_fields[c]]
                    .get_function_values(simulator->old_old_solution,
                                         old_old_composition_values[c]);
                  }
              }

            // The estimator contains nested max operations. Retain the
            // winning quadrature locations and the primitive values needed by
            // their vector-Jacobian products. This deliberately follows the
            // same strict '>' tie-breaking as the forward estimator.
            double max_velocity = 0.0;
            unsigned int max_velocity_q = numbers::invalid_unsigned_int;
            double max_velocity_norm = 0.0;
            double max_strain_rate_norm = 0.0;
            double max_residual_measure = 0.0;
            unsigned int max_residual_q = numbers::invalid_unsigned_int;
            double max_residual_value = 0.0;
            double max_residual_entropy_weight = 0.0;
            Tensor<1, dim> max_residual_velocity;
            Tensor<1, dim> max_residual_temperature_gradient;
            double max_residual_advection_prefactor = 1.0;
            double max_residual_transport_residual = 0.0;
            unsigned int max_advection_prefactor_q = numbers::invalid_unsigned_int;

            const double physical_diffusion =
              maximum_physical_diffusion_per_cell[active_cell_index];
            const double h = cell->diameter();
            const double gamma = this->get_parameters().stabilization_gamma;
            double max_advection_prefactor = 1.0;
            std::fill(advection_prefactor_values.begin(), advection_prefactor_values.end(), 1.0);
            std::fill(conductivity_values.begin(), conductivity_values.end(), physical_diffusion);

            if (advection_field.is_temperature())
              {
                // For temperature, the entropy residual uses material
                // prefactors evaluated at the time-centered old states. Reuse
                // hoisted in/out containers and avoid a second evaluate() inside
                // the prefactor transpose lambda below.
                in.reinit(fe_values,
                          cell,
                          this->introspection(),
                          simulator->current_linearization_point,
                          /*compute_strain_rate=*/false);
                if (in.strain_rate.size() != n_q_points)
                  in.strain_rate.resize(n_q_points);

                for (unsigned int q = 0; q < n_q_points; ++q)
                  {
                    in.temperature[q] =
                      0.5 * (old_temperature_values[q] + old_old_temperature_values[q]);
                    in.pressure[q] =
                      0.5 * (old_pressure_values[q] + old_old_pressure_values[q]);
                    in.velocity[q] =
                      0.5 * (old_velocity_values[q] + old_old_velocity_values[q]);
                    in.strain_rate[q] =
                      0.5 * (old_strain_rates[q] + old_old_strain_rates[q]);
                    for (unsigned int c = 0; c < this->introspection().n_compositional_fields; ++c)
                      in.composition[q][c] =
                        0.5 * (old_composition_values[c][q]
                               + old_old_composition_values[c][q]);
                  }
                this->get_material_model().evaluate(in, out);

                if (this->get_parameters().formulation_temperature_equation ==
                    Parameters<dim>::Formulation::TemperatureEquation::reference_density_profile)
                  for (unsigned int q = 0; q < n_q_points; ++q)
                    out.densities[q] =
                      this->get_adiabatic_conditions().density(fe_values.quadrature_point(q));

                max_advection_prefactor = 0.0;
                for (unsigned int q = 0; q < n_q_points; ++q)
                  {
                    advection_prefactor_values[q] =
                      out.densities[q] * out.specific_heat[q];
                    conductivity_values[q] = out.thermal_conductivities[q];
                    if (advection_prefactor_values[q] > max_advection_prefactor)
                      {
                        max_advection_prefactor =
                          advection_prefactor_values[q];
                        max_advection_prefactor_q = q;
                      }
                  }
              }

            auto add_advection_prefactor_composition_transpose =
              [&](const unsigned int q,
                  const double bar_advection_prefactor)
            {
              if (bar_advection_prefactor == 0.0
                  || !advection_field.is_temperature())
                return;

              if (this->get_parameters().formulation_temperature_equation ==
                  Parameters<dim>::Formulation::TemperatureEquation::reference_density_profile)
                return;

              // Reuse in/out already evaluated for this cell at the midpoint
              // old/old-old state above!
              std::fill(bar_out.densities.begin(), bar_out.densities.end(), 0.0);
              std::fill(bar_out.specific_heat.begin(), bar_out.specific_heat.end(), 0.0);
              bar_out.densities[q] += out.specific_heat[q] * bar_advection_prefactor;
              bar_out.specific_heat[q] += out.densities[q] * bar_advection_prefactor;

              std::fill(bar_in.temperature.begin(), bar_in.temperature.end(), 0.0);
              std::fill(bar_in.pressure.begin(), bar_in.pressure.end(), 0.0);
              for (auto &comp_vec : bar_in.composition)
                std::fill(comp_vec.begin(), comp_vec.end(), 0.0);

              material_model_adjoint.apply_derivative_transpose(in,
                                                                out,
                                                                bar_out,
                                                                bar_in);

              material_input_scatter.scatter_temperature_advection_inputs(
                fe_values,
                local_dof_indices,
                bar_in,
                0.5,
                0.5,
                estimator_previous_field_adjoint,
                use_bdf2_scheme ? &estimator_previous_previous_field_adjoint : nullptr,
                estimator_previous_composition_ptr,
                use_bdf2_scheme ? estimator_previous_previous_composition_ptr : nullptr);
            };

            for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
              {
                // Reconstruct the forward active quantities: the maximum
                // velocity measure and the maximum residual measure. Their
                // quadrature locations are saved so the adjoint can follow the
                // same nonsmooth max branches selected in the forward
                // estimator.
                const Tensor<1, dim> velocity =
                  0.5 * (old_velocity_values[q] + old_old_velocity_values[q]);
                const double velocity_norm = velocity.norm();
                const SymmetricTensor<2, dim> strain_rate =
                  0.5 * (old_strain_rates[q] + old_old_strain_rates[q]);
                const double strain_rate_norm = strain_rate.norm();
                const double velocity_measure =
                  velocity_norm + gamma * h * strain_rate_norm;

                if (velocity_measure > max_velocity)
                  {
                    max_velocity = velocity_measure;
                    max_velocity_q = q;
                    max_velocity_norm = velocity_norm;
                    max_strain_rate_norm = strain_rate_norm;
                  }

                // At a quadrature point the strong residual reconstructed by
                // the estimator is
                //
                //   R = a[(q_{n-1}-q_{n-2})/dt_old
                //         + u_mid.grad(q_mid)] - kappa Laplace(q_mid).
                //
                // alpha=2 multiplies |R| by |q_mid-q_avg| before the cellwise
                // maximum; alpha=1 uses |R| directly.
                const double field_dt =
                  snapshot.old_time_step == 0.0
                  ? 0.0
                  : (old_field_values[q] - old_old_field_values[q])
                  / snapshot.old_time_step;
                const Tensor<1, dim> field_gradient =
                  0.5 * (old_field_gradients[q] + old_old_field_gradients[q]);
                const double laplacian =
                  0.5 * (old_field_laplacians[q] + old_old_field_laplacians[q]);
                const double transport_residual =
                  field_dt + velocity * field_gradient;
                const double residual =
                  advection_prefactor_values[q] * transport_residual
                  - conductivity_values[q] * laplacian;
                const double field =
                  0.5 * (old_field_values[q] + old_old_field_values[q]);
                const double entropy_weight =
                  stabilization_alpha == 2
                  ? std::abs(field - average_field)
                  : 1.0;
                const double residual_measure = std::abs(residual) * entropy_weight;

                if (residual_measure > max_residual_measure)
                  {
                    max_residual_measure = residual_measure;
                    max_residual_q = q;
                    max_residual_value = residual;
                    max_residual_entropy_weight = entropy_weight;
                    max_residual_velocity = velocity;
                    max_residual_temperature_gradient = field_gradient;
                    max_residual_advection_prefactor =
                      advection_prefactor_values[q];
                    max_residual_transport_residual = transport_residual;
                  }
              }

            const double beta =
              this->get_parameters().stabilization_beta[advection_field.field_index()];
            const double c_R =
              this->get_parameters().stabilization_c_R[advection_field.field_index()];
            const double maximum_viscosity =
              beta * max_advection_prefactor * max_velocity * h;

            double bar_max_velocity = 0.0;
            double bar_max_advection_prefactor = 0.0;
            double bar_residual_measure = 0.0;

            // Reverse nu_art=min(nu_max,nu_E). Degenerate first-step or zero
            // normalization cases use the same cap fallback as the forward
            // code. Away from a tie, exactly one branch receives bar(nu).
            if (std::abs(global_max_velocity) < 1e-50)
              continue;

            const bool force_maximum_viscosity =
              advection_field.is_temperature()
              && ((this->get_parameters().use_first_order_boundary_entropy_viscosity
                   && cell->at_boundary())
                  || this->get_parameters().stabilization_c_R[advection_field.field_index()] >= 1e9);
            if (force_maximum_viscosity
                || snapshot.timestep_number <= 1
                || (stabilization_alpha == 2
                    && std::abs(global_entropy_variation) < 1e-50)
                || std::abs(global_field_variation) < 1e-50)
              {
                // Degenerate/first-step fallback: ASPECT's forward estimator
                // uses the maximum-viscosity cap directly, so the seed only
                // reaches the selected max-velocity and max-prefactor paths.
                bar_max_velocity += beta * max_advection_prefactor * h * bar_nu;
                bar_max_advection_prefactor += beta * max_velocity * h * bar_nu;
              }
            else
              {
                const double entropy_viscosity =
                  (stabilization_alpha == 2)
                  ? c_R * h * h * max_residual_measure / global_entropy_variation
                  : c_R * h * simulator->global_Omega_diameter
                  * max_velocity * max_residual_measure
                  / (global_max_velocity * global_field_variation);

                if (maximum_viscosity < entropy_viscosity)
                  {
                    // The beta*h*u_max cap is active.
                    bar_max_velocity += beta * max_advection_prefactor * h * bar_nu;
                    bar_max_advection_prefactor += beta * max_velocity * h * bar_nu;
                  }
                else if (stabilization_alpha == 2)
                  {
                    // The alpha=2 entropy-viscosity branch is active. Its
                    // denominator is a global entropy variation, so accumulate
                    // a scalar seed and apply its transpose after the cell
                    // loop/MPI reduction.
                    const double entropy_viscosity =
                      c_R * h * h * max_residual_measure / global_entropy_variation;
                    bar_residual_measure +=
                      c_R * h * h / global_entropy_variation * bar_nu;
                    local_bar_global_entropy_variation +=
                      -bar_nu * entropy_viscosity / global_entropy_variation;
                  }
                else
                  {
                    // The alpha=1 entropy-viscosity branch uses a global
                    // field range and global velocity normalization. This
                    // implementation propagates the local max-velocity and
                    // residual-measure pieces used by the supported v1 tests.
                    bar_max_velocity +=
                      c_R * h * simulator->global_Omega_diameter
                      * max_residual_measure
                      / (global_max_velocity * global_field_variation)
                      * bar_nu;
                    bar_residual_measure +=
                      c_R * h * simulator->global_Omega_diameter
                      * max_velocity
                      / (global_max_velocity * global_field_variation)
                      * bar_nu;
                  }
              }

            local_previous_field = 0.0;
            local_previous_previous_field = 0.0;
            local_previous_stokes = 0.0;
            local_previous_previous_stokes = 0.0;

            if (bar_max_velocity != 0.0
                && max_velocity_q != numbers::invalid_unsigned_int
                && max_velocity > 0.0)
              {
                const Tensor<1, dim> velocity =
                  0.5 * (old_velocity_values[max_velocity_q]
                         + old_old_velocity_values[max_velocity_q]);
                const SymmetricTensor<2, dim> strain_rate =
                  0.5 * (old_strain_rates[max_velocity_q]
                         + old_old_strain_rates[max_velocity_q]);
                // u_measure=|u|+gamma h |eps(u)|. Its VJP uses the normalized
                // velocity and strain tensors; a zero norm contributes the
                // zero subgradient. Both inputs are midpoint states, hence
                // the factor 0.5 in the FE scatter to n-1 and n-2.
                const Tensor<1, dim> bar_velocity =
                  (max_velocity_norm > 0.0)
                  ? bar_max_velocity * velocity / max_velocity_norm
                  : Tensor<1, dim>();
                const SymmetricTensor<2, dim> bar_strain_rate =
                  (max_strain_rate_norm > 0.0)
                  ? bar_max_velocity * gamma * h * strain_rate / max_strain_rate_norm
                  : SymmetricTensor<2, dim>();

                for (unsigned int i = 0; i < dofs_per_cell; ++i)
                  if (this->introspection().component_masks.velocities[
                        this->get_fe().system_to_component_index(i).first])
                    {
                      const Tensor<1, dim> phi_u =
                        fe_values[this->introspection().extractors.velocities].value(i, max_velocity_q);
                      const SymmetricTensor<2, dim> eps_phi_u =
                        fe_values[this->introspection().extractors.velocities].symmetric_gradient(i, max_velocity_q);
                      const double contribution =
                        0.5 * ((bar_velocity * phi_u) + (bar_strain_rate * eps_phi_u));
                      local_previous_stokes(i) += contribution;
                      if (snapshot.timestep_number > 1)
                        local_previous_previous_stokes(i) += contribution;
                      else
                        local_previous_stokes(i) += contribution;
                    }
              }

            if (bar_max_advection_prefactor != 0.0
                && max_advection_prefactor_q != numbers::invalid_unsigned_int)
              add_advection_prefactor_composition_transpose(max_advection_prefactor_q,
                                                            bar_max_advection_prefactor);

            if (bar_residual_measure != 0.0
                && max_residual_q != numbers::invalid_unsigned_int)
              {
                // Reverse the selected residual-measure quadrature point:
                // abs(residual) contributes sign(residual), alpha=2 also
                // contributes through abs(field-average_field), and the
                // transport residual splits into velocity, field gradient, and
                // time-derivative terms.
                const unsigned int q = max_residual_q;
                const double residual_sign =
                  (max_residual_value > 0.0) ? 1.0 : -1.0;
                const double field =
                  0.5 * (old_field_values[q] + old_old_field_values[q]);
                const double entropy_weight_sign =
                  (field - average_field > 0.0) ? 1.0 : -1.0;

                // Reverse
                //   M=|R| w,  w=|q_mid-q_avg| (alpha=2),
                //   R=a r_transport-kappa Laplace(q_mid),
                //   r_transport=q_t+u_mid.grad(q_mid).
                // The scalar/tensor seeds below are the partial derivatives
                // of this local computation graph before FE transposition.
                const double bar_residual =
                  residual_sign * max_residual_entropy_weight * bar_residual_measure;
                const double bar_field =
                  (stabilization_alpha == 2)
                  ? entropy_weight_sign * std::abs(max_residual_value) * bar_residual_measure
                  : 0.0;
                if (stabilization_alpha == 2)
                  local_bar_average_field -=
                    entropy_weight_sign * std::abs(max_residual_value) * bar_residual_measure;
                const double bar_transport_residual =
                  max_residual_advection_prefactor * bar_residual;
                const double bar_advection_prefactor =
                  max_residual_transport_residual * bar_residual;
                const Tensor<1, dim> bar_velocity =
                  bar_transport_residual * max_residual_temperature_gradient;
                const Tensor<1, dim> bar_temperature_gradient =
                  bar_transport_residual * max_residual_velocity;
                const double bar_laplacian =
                  -conductivity_values[q] * bar_residual;

                add_advection_prefactor_composition_transpose(q,
                                                              bar_advection_prefactor);

                for (unsigned int i = 0; i < dofs_per_cell; ++i)
                  {
                    const unsigned int component =
                      this->get_fe().system_to_component_index(i).first;

                    if (component == advection_field.component_index(this->introspection()))
                      {
                        const double phi_field =
                          fe_values[field_extractor].value(i, q);
                        const Tensor<1, dim> grad_phi_field =
                          fe_values[field_extractor].gradient(i, q);
                        const double laplacian_phi_field =
                          trace(fe_values[field_extractor].hessian(i, q));

                        // q_mid contributes through the entropy weight,
                        // gradient, and Laplacian. The time difference
                        // contributes +bar(r_transport)/dt_old to q_{n-1}
                        // and the negative counterpart to q_{n-2}.
                        double previous_contribution =
                          0.5 * bar_field * phi_field
                          + 0.5 * (bar_temperature_gradient * grad_phi_field)
                          + 0.5 * bar_laplacian * laplacian_phi_field;
                        double previous_previous_contribution =
                          previous_contribution;

                        if (snapshot.old_time_step != 0.0)
                          {
                            previous_contribution += bar_transport_residual / snapshot.old_time_step * phi_field;
                            previous_previous_contribution -= bar_transport_residual / snapshot.old_time_step * phi_field;
                          }

                        local_previous_field(i) += previous_contribution;
                        if (snapshot.timestep_number > 1)
                          local_previous_previous_field(i) += previous_previous_contribution;
                        else
                          // On the first step ASPECT stores only q_{n-1}; both
                          // midpoint/history contributions collapse onto that
                          // single previous state.
                          local_previous_field(i) += previous_previous_contribution;
                      }

                    if (this->introspection().component_masks.velocities[component])
                      {
                        const Tensor<1, dim> phi_u =
                          fe_values[this->introspection().extractors.velocities].value(i, q);
                        const double contribution = 0.5 * (bar_velocity * phi_u);
                        local_previous_stokes(i) += contribution;
                        if (snapshot.timestep_number > 1)
                          local_previous_previous_stokes(i) += contribution;
                        else
                          // Same BDF1 collapse as for field values: there is no
                          // separate q_{n-2} Stokes state on the first step.
                          local_previous_stokes(i) += contribution;
                      }
                  }
              }

            this->get_current_constraints().distribute_local_to_global(local_previous_field,
                                                                       local_dof_indices,
                                                                       estimator_previous_field_adjoint);
            this->get_current_constraints().distribute_local_to_global(local_previous_stokes,
                                                                       local_dof_indices,
                                                                       estimator_previous_stokes_adjoint_rhs);

            if (snapshot.timestep_number > 1)
              {
                this->get_current_constraints().distribute_local_to_global(local_previous_previous_field,
                                                                           local_dof_indices,
                                                                           estimator_previous_previous_field_adjoint);
                this->get_current_constraints().distribute_local_to_global(local_previous_previous_stokes,
                                                                           local_dof_indices,
                                                                           estimator_previous_previous_stokes_adjoint_rhs);
              }
          }

      estimator_previous_field_adjoint.compress(VectorOperation::add);
      estimator_previous_stokes_adjoint_rhs.compress(VectorOperation::add);
      if (estimator_previous_composition_ptr != nullptr)
        for (auto &composition_adjoint : *estimator_previous_composition_ptr)
          composition_adjoint.compress(VectorOperation::add);

      if (snapshot.timestep_number > 1)
        {
          estimator_previous_previous_field_adjoint.compress(VectorOperation::add);
          estimator_previous_previous_stokes_adjoint_rhs.compress(VectorOperation::add);
          if (estimator_previous_previous_composition_ptr != nullptr)
            for (auto &composition_adjoint : *estimator_previous_previous_composition_ptr)
              composition_adjoint.compress(VectorOperation::add);
        }

      if (stabilization_alpha == 2 && snapshot.timestep_number > 1)
        {
          // Finish the two nonlocal paths only after the cell loop. Every
          // rank may contribute to bar(Delta_E) and bar(q_avg), while the
          // primal quantities were MPI-global. Summing the scalar seeds first
          // is therefore the transpose of broadcasting those primal scalars;
          // the two helpers then transpose the entropy variation and the
          // extrapolated min/max range, respectively.
          const double bar_global_entropy_variation =
            Utilities::MPI::sum(local_bar_global_entropy_variation,
                                this->get_mpi_communicator());
          double bar_average_field =
            Utilities::MPI::sum(local_bar_average_field,
                                this->get_mpi_communicator());
          add_global_entropy_variation_transpose(advection_field,
                                                 bar_global_entropy_variation,
                                                 bar_average_field,
                                                 estimator_previous_field_adjoint,
                                                 snapshot.timestep_number > 1
                                                 ? &estimator_previous_previous_field_adjoint
                                                 : nullptr,
                                                 &cached_scalars);
          add_extrapolated_field_average_transpose(advection_field,
                                                   snapshot,
                                                   bar_average_field,
                                                   estimator_previous_field_adjoint,
                                                   snapshot.timestep_number > 1
                                                   ? &estimator_previous_previous_field_adjoint
                                                   : nullptr,
                                                   &cached_scalars);
        }

      // All temporaries have completed their collective export. The block
      // vector additions below are owned-entry operations, so no additional
      // Epetra exporter is created for the rotating reverse-history vectors.
      previous_field_adjoint += estimator_previous_field_adjoint;
      previous_stokes_adjoint_rhs += estimator_previous_stokes_adjoint_rhs;
      if (previous_composition_adjoints != nullptr)
        for (unsigned int c = 0; c < previous_composition_adjoints->size(); ++c)
          (*previous_composition_adjoints)[c] += estimator_previous_composition_adjoints[c];

      if (snapshot.timestep_number > 1)
        {
          AssertThrow(previous_previous_field_adjoint != nullptr &&
                      previous_previous_stokes_adjoint_rhs != nullptr,
                      ExcInternalError());
          *previous_previous_field_adjoint += estimator_previous_previous_field_adjoint;
          *previous_previous_stokes_adjoint_rhs += estimator_previous_previous_stokes_adjoint_rhs;
          if (previous_previous_composition_adjoints != nullptr)
            for (unsigned int c = 0; c < previous_previous_composition_adjoints->size(); ++c)
              (*previous_previous_composition_adjoints)[c] +=
                estimator_previous_previous_composition_adjoints[c];
        }
    }
  }
}

namespace aspect
{
#define INSTANTIATE(dim) \
  template class Adjoint::ArtificialViscosityAdjoint<dim>;

  ASPECT_INSTANTIATE(INSTANTIATE)

#undef INSTANTIATE
}
