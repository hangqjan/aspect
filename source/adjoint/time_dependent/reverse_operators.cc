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

#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/core/instantaneous_stokes_workflow.h>
#include <aspect/adjoint/core/simulator_state.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/adjoint/objective/temperature_field_objective.h>

#include <aspect/geometry_model/box.h>
#include <aspect/gravity_model/vertical.h>
#include <aspect/material_model/simple.h>
#include <aspect/adjoint/operators/advection_adjoint_calculator.h>
#include <aspect/adjoint/operators/boundary_conditions.h>
#include <aspect/adjoint/operators/material_model_adjoint.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/simulator.h>
#include <aspect/simulator/solver/stokes_matrix_free.h>
#include <aspect/utilities.h>

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/table_handler.h>
#include <deal.II/base/utilities.h>
#include <deal.II/fe/fe_values.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <set>
#include <string>

#if defined(__APPLE__)
#  include <mach/mach.h>
#endif

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    void
    Manager<dim>::solve_stokes_adjoint_from_rhs(
      const LinearAlgebra::BlockVector &right_hand_side,
      LinearAlgebra::BlockVector &adjoint_solution,
      const LinearAlgebra::BlockVector *initial_guess)
    {
      StokesAdjointSolver<dim>(*simulator).solve(right_hand_side,
                                                 adjoint_solution,
                                                 initial_guess);
    }



    template <int dim>
    void
    Manager<dim>::write_initial_temperature_gradient() const
    {
      if (time_dependent_workflow.initial_temperature_gradient.size() == 0)
        return;

      const unsigned int rank =
        Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
      const unsigned int temperature_block_index =
        this->introspection().block_indices.temperature;

      const std::string filename =
        this->get_output_directory()
        + "initial_temperature_gradient_rank_"
        + Utilities::int_to_string(rank, 5)
        + ".txt";

      std::ofstream out(filename);
      out << "# global_dof_index\tgradient";
      for (unsigned int d = 0; d < dim; ++d)
        out << "\tx" << d;
      out << '\n';
      out << std::setprecision(16);

      (void)temperature_block_index;
      const IndexSet locally_owned_dofs =
        this->get_dof_handler().locally_owned_dofs();
      const std::vector<Point<dim>> unit_support_points =
        Utilities::get_unit_support_points(*this);
      const Quadrature<dim> support_quadrature(unit_support_points);
      FEValues<dim> fe_values(this->get_mapping(),
                              this->get_fe(),
                              support_quadrature,
                              update_quadrature_points);
      std::vector<types::global_dof_index> local_dof_indices(this->get_fe().dofs_per_cell);
      std::set<types::global_dof_index> written_dofs;

      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            fe_values.reinit(cell);
            cell->get_dof_indices(local_dof_indices);

            for (unsigned int i = 0; i < this->get_fe().dofs_per_cell; ++i)
              {
                const unsigned int component =
                  this->get_fe().system_to_component_index(i).first;
                if (this->introspection().component_masks.temperature[component] == false)
                  continue;

                const types::global_dof_index global_index = local_dof_indices[i];
                if (locally_owned_dofs.is_element(global_index) == false
                    || written_dofs.insert(global_index).second == false)
                  continue;

                out << global_index << '\t'
                    << time_dependent_workflow.initial_temperature_gradient(global_index);
                for (unsigned int d = 0; d < dim; ++d)
                  out << '\t' << fe_values.quadrature_point(i)[d];
                out << '\n';
              }
          }
    }



    template <int dim>
    void
    Manager<dim>::write_initial_composition_gradients() const
    {
      if (time_dependent_workflow.initial_composition_gradients.empty())
        return;

      const unsigned int rank =
        Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
      const IndexSet locally_owned_dofs =
        this->get_dof_handler().locally_owned_dofs();
      const std::vector<Point<dim>> unit_support_points =
        Utilities::get_unit_support_points(*this);
      const Quadrature<dim> support_quadrature(unit_support_points);
      FEValues<dim> fe_values(this->get_mapping(),
                              this->get_fe(),
                              support_quadrature,
                              update_quadrature_points);
      std::vector<types::global_dof_index> local_dof_indices(this->get_fe().dofs_per_cell);

      for (unsigned int c = 0; c < time_dependent_workflow.initial_composition_gradients.size(); ++c)
        {
          const AdvectionField composition_field = AdvectionField::composition(c);
          const unsigned int composition_component =
            composition_field.component_index(this->introspection());
          const std::string filename =
            this->get_output_directory()
            + "initial_composition_gradient_"
            + this->introspection().name_for_compositional_index(c)
            + "_rank_"
            + Utilities::int_to_string(rank, 5)
            + ".txt";

          std::ofstream out(filename);
          out << "# global_dof_index\tgradient";
          for (unsigned int d = 0; d < dim; ++d)
            out << "\tx" << d;
          out << '\n';
          out << std::setprecision(16);

          std::set<types::global_dof_index> written_dofs;
          for (const auto &cell : this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                fe_values.reinit(cell);
                cell->get_dof_indices(local_dof_indices);

                for (unsigned int i = 0; i < this->get_fe().dofs_per_cell; ++i)
                  {
                    const unsigned int component =
                      this->get_fe().system_to_component_index(i).first;
                    if (component != composition_component)
                      continue;

                    const types::global_dof_index global_index = local_dof_indices[i];
                    if (locally_owned_dofs.is_element(global_index) == false
                        || written_dofs.insert(global_index).second == false)
                      continue;

                    out << global_index << '\t'
                        << time_dependent_workflow.initial_composition_gradients[c](global_index);
                    for (unsigned int d = 0; d < dim; ++d)
                      out << '\t' << fe_values.quadrature_point(i)[d];
                    out << '\n';
                  }
              }
        }
    }



    template <int dim>
    bool
    Manager<dim>::solve_stokes_adjoint_at_snapshot(
      const ForwardStateView<dim> &snapshot,
      const LinearAlgebra::BlockVector &stokes_adjoint_rhs,
      LinearAlgebra::BlockVector &stokes_adjoint_solution,
      const LinearAlgebra::BlockVector *initial_guess,
      const bool reuse_matrix_free_stokes_operator)
    {
      const unsigned int velocity_block_index =
        this->introspection().block_indices.velocities;

      if (stokes_adjoint_rhs.block(velocity_block_index).l2_norm()
          <= std::numeric_limits<double>::min())
        return false;

      ScopedSimulatorState<dim> simulator_state(*simulator);

      simulator->solution = snapshot.solution.get();
      simulator->old_solution = snapshot.old_solution.get();
      simulator->old_old_solution = snapshot.old_old_solution.get();
      simulator->current_linearization_point = snapshot.stokes_linearization_point.get();
      simulator->time = snapshot.time;
      simulator->time_step = snapshot.time_step;
      simulator->old_time_step = snapshot.old_time_step;
      simulator->timestep_number = snapshot.timestep_number;
      simulator->last_pressure_normalization_adjustment =
        snapshot.pressure_normalization_adjustment;

      // Matrix-free Stokes preconditioners must be built with the primal
      // constraint topology: homogeneous adjoint constraints leave some
      // eliminated mass-matrix diagonal entries at zero.
      simulator->current_constraints.copy_from(snapshot.constraints);
      simulator->pressure_scaling = simulator->compute_pressure_scaling_factor();

      if (simulator->stokes_matrix_free)
        {
          // For block GMG, simulator->assemble_stokes_system() would run two
          // full 3D WorkStream RHS assemblies whose output is immediately
          // overwritten by stokes_adjoint_rhs. Evaluate viscosity directly
          // into the matrix-free operator and build the preconditioner once;
          // when viscosity is time-independent across a fixed mesh, the caller
          // may reuse the already-assembled operator and MG hierarchy.
          if (!reuse_matrix_free_stokes_operator)
            {
              simulator->stokes_matrix_free->assemble();
              simulator->stokes_matrix_free->build_preconditioner();
            }

          BoundaryConditions<dim> boundary_conditions;
          boundary_conditions.build_stokes_adjoint_constraints(snapshot,
                                                               simulator->current_constraints);
        }
      else
        {
          simulator->rebuild_stokes_matrix = true;
          simulator->rebuild_stokes_preconditioner = true;
          simulator->assemble_stokes_system();
          simulator->build_stokes_preconditioner();

          BoundaryConditions<dim> boundary_conditions;
          boundary_conditions.build_stokes_adjoint_constraints(snapshot,
                                                               simulator->current_constraints);
          simulator->rebuild_stokes_matrix = true;
          simulator->rebuild_stokes_preconditioner = false;
          simulator->assemble_stokes_system();
        }

      solve_stokes_adjoint_from_rhs(stokes_adjoint_rhs,
                                    stokes_adjoint_solution,
                                    initial_guess);
      return true;
    }



    template <int dim>
    void
    Manager<dim>::add_stokes_field_transpose(const AdvectionField &advection_field,
                                             const ForwardStateView<dim> &snapshot,
                                             const LinearAlgebra::BlockVector &stokes_adjoint_rhs,
                                             LinearAlgebra::BlockVector &field_adjoint,
                                             const LinearAlgebra::BlockVector *initial_guess)
    {
      LinearAlgebra::BlockVector stokes_adjoint_solution;
      if (!solve_stokes_adjoint_at_snapshot(snapshot,
                                            stokes_adjoint_rhs,
                                            stokes_adjoint_solution,
                                            initial_guess))
        return;

      // The implicit-state solve has removed the [u,p] dependence. What
      // remains is the material-input VJP at fixed primal velocity, evaluated
      // for the selected temperature or composition component.
      add_stokes_rhs_field_transpose(advection_field,
                                     snapshot,
                                     stokes_adjoint_solution,
                                     field_adjoint);
    }



    template <int dim>
    void
    Manager<dim>::add_stokes_rhs_field_transpose(const AdvectionField &advection_field,
                                                 const ForwardStateView<dim> &snapshot,
                                                 const LinearAlgebra::BlockVector &stokes_test_vector,
                                                 LinearAlgebra::BlockVector &field_adjoint)
    {
      // For the incompressible weak residual
      //
      //   S(v)=integral [2 eta(q) eps(u):eps(v)-rho(q) g.v- p div(v)] dx,
      //
      // contraction with the Stokes adjoint psi seeds material outputs as
      //
      //   bar(rho)= +(g.psi),
      //   bar(eta)= -2 eps(u):eps(psi),
      //
      // under the b-Ax sign convention used by the reverse sweep. The
      // material-model transpose then maps these seeds to q.
      const unsigned int velocity_block_index =
        this->introspection().block_indices.velocities;

      if (stokes_test_vector.block(velocity_block_index).l2_norm()
          <= std::numeric_limits<double>::min())
        return;

      const MaterialModel::NonlinearDependence::ModelDependence model_dependence =
        this->get_material_model().get_model_dependence();
      const MaterialModel::NonlinearDependence::Dependence target_variable =
        advection_field.is_temperature()
        ? MaterialModel::NonlinearDependence::temperature
        : MaterialModel::NonlinearDependence::compositional_fields;
      const bool density_depends_on_field =
        (static_cast<int>(model_dependence.density) & static_cast<int>(target_variable)) != 0;
      const bool viscosity_depends_on_field =
        (static_cast<int>(model_dependence.viscosity) & static_cast<int>(target_variable)) != 0;
      if (!density_depends_on_field && !viscosity_depends_on_field)
        return;

      // This is an FE read of the Stokes adjoint. The solve exports an
      // owned-only vector so it can be accumulated safely; materialize its
      // locally-relevant view only at this read boundary.
      LinearAlgebra::BlockVector stokes_test_vector_read(
        this->introspection().index_sets.system_partitioning,
        this->introspection().index_sets.system_relevant_partitioning,
        this->get_mpi_communicator());
      stokes_test_vector_read = stokes_test_vector;

      ScopedSimulatorState<dim> simulator_state(*simulator);

      simulator->solution = snapshot.solution.get();
      simulator->old_solution = snapshot.old_solution.get();
      simulator->old_old_solution = snapshot.old_old_solution.get();
      simulator->current_linearization_point = snapshot.stokes_linearization_point.get();
      simulator->time = snapshot.time;
      simulator->time_step = snapshot.time_step;
      simulator->old_time_step = snapshot.old_time_step;
      simulator->timestep_number = snapshot.timestep_number;
      simulator->last_pressure_normalization_adjustment =
        snapshot.pressure_normalization_adjustment;

      const Quadrature<dim> &quadrature_formula =
        this->introspection().quadratures.velocities;
      const unsigned int dofs_per_cell = this->get_fe().dofs_per_cell;
      const FEValuesExtractors::Scalar field_extractor =
        advection_field.scalar_extractor(this->introspection());
      const unsigned int field_component =
        advection_field.component_index(this->introspection());

      FEValues<dim> fe_values(this->get_mapping(),
                              this->get_fe(),
                              quadrature_formula,
                              update_values |
                              update_gradients |
                              update_quadrature_points |
                              update_JxW_values);

      std::vector<Tensor<1,dim>> psi_velocity_values(quadrature_formula.size());
      std::vector<SymmetricTensor<2,dim>> forward_velocity_symmetric_gradients(
        viscosity_depends_on_field ? quadrature_formula.size() : 0);
      std::vector<SymmetricTensor<2,dim>> psi_velocity_symmetric_gradients(
        viscosity_depends_on_field ? quadrature_formula.size() : 0);
      Vector<double> local_field_adjoint(dofs_per_cell);
      std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            fe_values.reinit(cell);
            if (density_depends_on_field)
              fe_values[this->introspection().extractors.velocities]
              .get_function_values(stokes_test_vector_read,
                                   psi_velocity_values);
            if (viscosity_depends_on_field)
              {
                fe_values[this->introspection().extractors.velocities]
                .get_function_symmetric_gradients(simulator->solution,
                                                  forward_velocity_symmetric_gradients);
                fe_values[this->introspection().extractors.velocities]
                .get_function_symmetric_gradients(stokes_test_vector_read,
                                                  psi_velocity_symmetric_gradients);
              }

            local_field_adjoint = 0.0;
            cell->get_dof_indices(local_dof_indices);

            MaterialModel::MaterialModelInputs<dim> in(fe_values,
                                                       cell,
                                                       this->introspection(),
                                                       simulator->current_linearization_point);
            MaterialModel::MaterialModelOutputs<dim> out(fe_values.n_quadrature_points,
                                                         this->n_compositional_fields());
            in.requested_properties =
              viscosity_depends_on_field
              ? static_cast<MaterialModel::MaterialProperties::Property>(
                static_cast<int>(MaterialModel::MaterialProperties::equation_of_state_properties)
                | static_cast<int>(MaterialModel::MaterialProperties::viscosity))
              : MaterialModel::MaterialProperties::equation_of_state_properties;
            this->get_material_model().evaluate(in, out);

            MaterialModelOutputAdjoints<dim> bar_out(fe_values.n_quadrature_points);
            MaterialModelInputAdjoints<dim> bar_in(fe_values.n_quadrature_points,
                                                   this->n_compositional_fields());

            for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
              {
                // Include JxW in the material-output seed so the following VJP
                // is already a quadrature contribution. This is the exact
                // transpose of material outputs being sampled inside the weak
                // Stokes assembly, not a pointwise continuum derivative.
                if (density_depends_on_field)
                  {
                    const Tensor<1,dim> gravity =
                      this->get_gravity_model().gravity_vector(fe_values.quadrature_point(q));
                    bar_out.densities[q] =
                      (gravity * psi_velocity_values[q]) * fe_values.JxW(q);
                  }
                if (viscosity_depends_on_field)
                  bar_out.viscosities[q] =
                    -2.0
                    * (forward_velocity_symmetric_gradients[q]
                       * psi_velocity_symmetric_gradients[q])
                    * fe_values.JxW(q);
              }

            // When cellwise viscosity-only averaging is active, the forward
            // Stokes operator uses the averaged viscosity eta_bar(eta_0,...,eta_{N-1})
            // on every quadrature point of the cell while leaving density and
            // thermal properties unaveraged. Apply the exact cellwise transpose
            // d(eta_bar)/d(eta_q) before propagating into the material model.
            const auto averaging_operation =
              this->get_parameters().material_averaging;
            if (viscosity_depends_on_field
                && (averaging_operation ==
                    MaterialModel::MaterialAveraging::harmonic_average_only_viscosity ||
                    averaging_operation ==
                    MaterialModel::MaterialAveraging::geometric_average_only_viscosity))
              {
                const unsigned int n_q_points = fe_values.n_quadrature_points;
                double cell_viscosity_seed = 0.0;
                for (unsigned int q = 0; q < n_q_points; ++q)
                  cell_viscosity_seed += bar_out.viscosities[q];

                if (averaging_operation ==
                    MaterialModel::MaterialAveraging::harmonic_average_only_viscosity)
                  {
                    double inverse_viscosity_sum = 0.0;
                    for (unsigned int q = 0; q < n_q_points; ++q)
                      {
                        AssertThrow(out.viscosities[q] > 0.0,
                                    ExcMessage("Harmonic viscosity averaging requires strictly positive viscosities."));
                        inverse_viscosity_sum += 1.0 / out.viscosities[q];
                      }
                    const double averaged_viscosity = n_q_points / inverse_viscosity_sum;
                    for (unsigned int q = 0; q < n_q_points; ++q)
                      {
                        const double ratio = averaged_viscosity / out.viscosities[q];
                        bar_out.viscosities[q] =
                          cell_viscosity_seed * (ratio * ratio) / n_q_points;
                      }
                  }
                else
                  {
                    double log_viscosity_sum = 0.0;
                    for (unsigned int q = 0; q < n_q_points; ++q)
                      {
                        AssertThrow(out.viscosities[q] > 0.0,
                                    ExcMessage("Geometric viscosity averaging requires strictly positive viscosities."));
                        log_viscosity_sum += std::log(out.viscosities[q]);
                      }
                    const double averaged_viscosity = std::exp(log_viscosity_sum / n_q_points);
                    for (unsigned int q = 0; q < n_q_points; ++q)
                      bar_out.viscosities[q] =
                        cell_viscosity_seed * (averaged_viscosity / out.viscosities[q]) / n_q_points;
                  }
              }

            const MaterialModelAdjoint<dim> material_model_adjoint(*simulator);
            material_model_adjoint.apply_derivative_transpose(in,
                                                              out,
                                                              bar_out,
                                                              bar_in);

            for (const double pressure_adjoint : bar_in.pressure)
              AssertThrow(pressure_adjoint == 0.0,
                          ExcMessage("The Stokes material adjoint generated a non-zero pressure input "
                                     "adjoint, but the v1 Stokes-material scatter supports only "
                                     "temperature and composition states."));

            // Scatter the selected material input seed with the scalar FE
            // evaluation transpose: bar(q_i)+=bar(q(x_q)) phi_i(x_q).
            // Material dependence on other advected fields is handled by
            // separate calls, so each call selects exactly one component.
            for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
              {
                const double seed =
                  advection_field.is_temperature()
                  ? bar_in.temperature[q]
                  : bar_in.composition[q][advection_field.compositional_variable];
                for (unsigned int i = 0; i < dofs_per_cell; ++i)
                  if (this->get_fe().system_to_component_index(i).first == field_component)
                    local_field_adjoint(i) +=
                      seed
                      * fe_values[field_extractor].value(i, q);
              }

            this->get_current_constraints().distribute_local_to_global(local_field_adjoint,
                                                                       local_dof_indices,
                                                                       field_adjoint);
          }

      field_adjoint.compress(VectorOperation::add);

    }

  }
}

namespace aspect
{
#define INSTANTIATE(dim) template class Adjoint::Manager<dim>;

  ASPECT_INSTANTIATE(INSTANTIATE)

#undef INSTANTIATE
}
