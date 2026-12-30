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

#include <aspect/adjoint/operators/advection_adjoint_calculator.h>
#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/operators/boundary_conditions.h>
#include <aspect/adjoint/operators/artificial_viscosity_adjoint.h>
#include <aspect/adjoint/operators/material_model_adjoint.h>
#include <aspect/adjoint/core/simulator_state.h>
#include <aspect/advection_field.h>
#include <aspect/adiabatic_conditions/interface.h>
#include <aspect/simulator.h>

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_gmres.h>

#include <Epetra_CrsMatrix.h>
#include <EpetraExt_Transpose_RowMatrix.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <set>

namespace aspect
{
  namespace Adjoint
  {
    namespace
    {
      /**
       * Minimal matrix wrapper used so SolverGMRES can apply the transpose of
       * ASPECT's already assembled advection block without explicitly forming
       * a second sparse matrix. The forward assembly still owns the matrix;
       * this class only redirects vmult() to Tvmult().
       */
      class TransposedSparseMatrix
      {
        public:
          explicit
          TransposedSparseMatrix(const LinearAlgebra::SparseMatrix &matrix)
            :
            matrix(matrix)
          {}

          void
          vmult(LinearAlgebra::Vector &dst,
                const LinearAlgebra::Vector &src) const
          {
            matrix.Tvmult(dst, src);
          }

        private:
          const LinearAlgebra::SparseMatrix &matrix;
      };
    }



    template <int dim>
    AdvectionAdjointCalculator<dim>::AdvectionAdjointCalculator(Simulator<dim> &simulator_object)
      :
      simulator(&simulator_object)
    {
      this->initialize_simulator(simulator_object);
    }



    template <int dim>
    void
    AdvectionAdjointCalculator<dim>::set_preconditioner(const Preconditioner new_preconditioner)
    {
      preconditioner = new_preconditioner;
    }



    template <int dim>
    void
    AdvectionAdjointCalculator<dim>::set_run_preconditioner_comparison(const bool run_comparison)
    {
      run_preconditioner_comparison = run_comparison;
    }



    template <int dim>
    void
    AdvectionAdjointCalculator<dim>::solve_transposed_advection_system(const AdvectionField &advection_field,
                                                                       const LinearAlgebra::BlockVector &rhs,
                                                                       LinearAlgebra::BlockVector &solution) const
    {
      // The accepted forward step solves A_n q_n=b_n. Given a seed bar(q_n),
      // the implicit-function transpose first solves
      //
      //                         A_n^T z_n = bar(q_n).
      //
      // Subsequent routines contract z_n with derivatives of b_n-A_n q_n
      // with respect to history fields, velocity, and material coefficients.
      // Reusing the assembled forward block is important: it preserves the
      // exact quadrature, stabilization, constraint rows, and linearization
      // used by the primal time step.
      const unsigned int field_block_index =
        advection_field.block_index(this->introspection());

      // The transposed solution is a constraint-distribution target below;
      // keep it owned-only and writable. Replay snapshots, not adjoint
      // accumulation vectors, carry ghosted FE views.
      solution.reinit(this->introspection().index_sets.system_partitioning,
                      this->get_mpi_communicator());
      solution = 0.0;

      const double override_tolerance =
        simulator->get_adjoint_manager().adjoint_advection_linear_solver_tolerance();
      const double advection_solver_tolerance =
        override_tolerance > 0.0
        ? override_tolerance
        : (advection_field.is_temperature()
           ? this->get_parameters().temperature_solver_tolerance
           : this->get_parameters().composition_solver_tolerance);
      const double tolerance =
        std::max(1e-50,
                 advection_solver_tolerance
                 * rhs.block(field_block_index).l2_norm());

      SolverControl solver_control(1000, tolerance);
      SolverGMRES<LinearAlgebra::Vector> solver(
        solver_control,
        SolverGMRES<LinearAlgebra::Vector>::AdditionalData(
          this->get_parameters().advection_gmres_restart_length,
          true));

      if (rhs.block(field_block_index).l2_norm() <= std::numeric_limits<double>::min())
        return;

      // Constraint rows in the forward matrix encode prescribed primal
      // values. Their adjoint right-hand-side entries must be zero; otherwise
      // a terminal functional could reintroduce fixed boundary data into z.
      LinearAlgebra::BlockVector homogeneous_rhs(rhs);
      this->get_current_constraints().set_zero(homogeneous_rhs);

      this->get_pcout() << "   Solving transposed "
                        << advection_field.name(this->introspection())
                        << " system... " << std::flush;

      const LinearAlgebra::SparseMatrix &advection_matrix =
        simulator->system_matrix.block(field_block_index, field_block_index);
      TransposedSparseMatrix transposed_advection_matrix(advection_matrix);

      LinearAlgebra::SparseMatrix explicit_transposed_advection_matrix;
      LinearAlgebra::Vector distributed_field(
        this->introspection().index_sets.system_partitioning[field_block_index],
        this->get_mpi_communicator());

      bool &comparison_completed = advection_field.is_temperature()
                                   ? temperature_preconditioner_comparison_completed
                                   : composition_preconditioner_comparison_completed;
      if (run_preconditioner_comparison && !comparison_completed)
        {
          // This diagnostic solves the same A^T system twice. It checks only
          // preconditioning quality: the identity-preconditioned result and
          // ILU(A^T)-preconditioned result must agree to solver tolerance.
          // Forming A^T explicitly is necessary for ILU construction, not for
          // the matrix-vector product used by GMRES.
          LinearAlgebra::Vector z_none(
            this->introspection().index_sets.system_partitioning[field_block_index],
            this->get_mpi_communicator());
          LinearAlgebra::Vector z_ilu(z_none);
          z_none = 0.0;
          z_ilu = 0.0;

          SolverControl none_solver_control(1000, tolerance);
          SolverGMRES<LinearAlgebra::Vector> none_solver(
            none_solver_control,
            SolverGMRES<LinearAlgebra::Vector>::AdditionalData(
              this->get_parameters().advection_gmres_restart_length, true));
          PreconditionIdentity identity_preconditioner;
          none_solver.solve(transposed_advection_matrix,
                            z_none,
                            homogeneous_rhs.block(field_block_index),
                            identity_preconditioner);

          EpetraExt::RowMatrix_Transpose transpose_builder;
          const Epetra_CrsMatrix &epetra_transposed_matrix =
            dynamic_cast<const Epetra_CrsMatrix &>(
              transpose_builder(const_cast<Epetra_CrsMatrix &>(
                                  advection_matrix.trilinos_matrix())));
          explicit_transposed_advection_matrix.reinit(epetra_transposed_matrix);
          LinearAlgebra::PreconditionILU ilu_preconditioner;
          ilu_preconditioner.initialize(explicit_transposed_advection_matrix);

          SolverControl ilu_solver_control(1000, tolerance);
          SolverGMRES<LinearAlgebra::Vector> ilu_solver(
            ilu_solver_control,
            SolverGMRES<LinearAlgebra::Vector>::AdditionalData(
              this->get_parameters().advection_gmres_restart_length, true));
          ilu_solver.solve(transposed_advection_matrix,
                           z_ilu,
                           homogeneous_rhs.block(field_block_index),
                           ilu_preconditioner);

          LinearAlgebra::Vector difference(z_ilu);
          difference.add(-1.0, z_none);
          LinearAlgebra::Vector none_residual(z_none);
          LinearAlgebra::Vector ilu_residual(z_ilu);
          transposed_advection_matrix.vmult(none_residual, z_none);
          transposed_advection_matrix.vmult(ilu_residual, z_ilu);
          none_residual.add(-1.0, homogeneous_rhs.block(field_block_index));
          ilu_residual.add(-1.0, homogeneous_rhs.block(field_block_index));

          const double relative_difference =
            difference.l2_norm() / std::max(z_none.l2_norm(), 1e-50);
          this->get_pcout() << "   Adjoint "
                            << advection_field.name(this->introspection())
                            << " preconditioner comparison: relative ||z_ILU - z_none||_2 = "
                            << relative_difference
                            << ", none residual = " << none_residual.l2_norm()
                            << " (" << none_solver_control.last_step() << " iterations)"
                            << ", ILU(A^T) residual = " << ilu_residual.l2_norm()
                            << " (" << ilu_solver_control.last_step() << " iterations)."
                            << std::endl;
          comparison_completed = true;
        }

      if (preconditioner == Preconditioner::none)
        {
          PreconditionIdentity identity_preconditioner;
          TimerOutput::Scope solve_timer(
            this->get_computing_timer(),
            advection_field.is_temperature()
            ? "Solve adjoint temperature system"
            : "Solve adjoint composition system");
          solver.solve(transposed_advection_matrix,
                       distributed_field,
                       homogeneous_rhs.block(field_block_index),
                       identity_preconditioner);
        }
      else
        {
          LinearAlgebra::PreconditionILU ilu_preconditioner;
          LinearAlgebra::PreconditionILU::AdditionalData preconditioner_data;
          {
            TimerOutput::Scope setup_timer(
              this->get_computing_timer(),
              advection_field.is_temperature()
              ? "Build adjoint temperature preconditioner"
              : "Build adjoint composition preconditioner");
            if (preconditioner == Preconditioner::transpose_ilu)
              {
                // Keep the validated adjoint action above, but explicitly
                // transpose a short-lived matrix for ILU(A^T). The EpetraExt
                // result is copied before the transposer is destroyed.
                EpetraExt::RowMatrix_Transpose transpose_builder;
                const Epetra_CrsMatrix &epetra_transposed_matrix =
                  dynamic_cast<const Epetra_CrsMatrix &>(
                    transpose_builder(const_cast<Epetra_CrsMatrix &>(
                                        advection_matrix.trilinos_matrix())));
                explicit_transposed_advection_matrix.reinit(epetra_transposed_matrix);
                ilu_preconditioner.initialize(explicit_transposed_advection_matrix,
                                              preconditioner_data);
              }
            else
              // This experimental option intentionally applies the forward
              // ILU(A) to the transpose solve. It can be cheaper to build but
              // is not algebraically equivalent to ILU(A^T), so it remains a
              // named opt-in preconditioner rather than the default.
              simulator->build_advection_preconditioner(advection_field,
                                                        ilu_preconditioner,
                                                        0.0);
          }

          try
            {
              TimerOutput::Scope solve_timer(
                this->get_computing_timer(),
                advection_field.is_temperature()
                ? "Solve adjoint temperature system"
                : "Solve adjoint composition system");
              solver.solve(transposed_advection_matrix,
                           distributed_field,
                           homogeneous_rhs.block(field_block_index),
                           ilu_preconditioner);
            }
          catch (const std::exception &)
            {
              // Match the forward recovery policy. This changes only the
              // factorization, never the adjoint operator or constraints.
              this->get_pcout() << "retrying transposed solve with different "
                                << "preconditioner... " << std::flush;
              if (preconditioner == Preconditioner::transpose_ilu)
                {
                  preconditioner_data.ilu_atol = 1e-5;
                  TimerOutput::Scope setup_timer(
                    this->get_computing_timer(),
                    advection_field.is_temperature()
                    ? "Build adjoint temperature preconditioner"
                    : "Build adjoint composition preconditioner");
                  ilu_preconditioner.initialize(explicit_transposed_advection_matrix,
                                                preconditioner_data);
                }
              else
                {
                  TimerOutput::Scope setup_timer(
                    this->get_computing_timer(),
                    advection_field.is_temperature()
                    ? "Build adjoint temperature preconditioner"
                    : "Build adjoint composition preconditioner");
                  simulator->build_advection_preconditioner(advection_field,
                                                            ilu_preconditioner,
                                                            1e-5);
                }
              TimerOutput::Scope solve_timer(
                this->get_computing_timer(),
                advection_field.is_temperature()
                ? "Solve adjoint temperature system"
                : "Solve adjoint composition system");
              solver.solve(transposed_advection_matrix,
                           distributed_field,
                           homogeneous_rhs.block(field_block_index),
                           ilu_preconditioner);
            }
        }

      solution.block(field_block_index) = distributed_field;
      // Reconstruct dependent DoFs from the homogeneous constraint graph.
      // This is distinct from set_zero(): the latter destroys the affine
      // component relations used for curved free-slip boundaries.
      this->get_current_constraints().distribute(solution);

      const char *preconditioner_name =
        (preconditioner == Preconditioner::none ? "none" :
         preconditioner == Preconditioner::forward_ilu_experimental ? "ILU(A), experimental" :
         "ILU(A^T)");
      this->get_pcout() << solver_control.last_step()
                        << " iterations (" << preconditioner_name
                        << " preconditioner)." << std::endl;
    }



    template <int dim>
    void
    AdvectionAdjointCalculator<dim>::add_history_transpose(const AdvectionField &advection_field,
                                                           const ForwardStateView<dim> &snapshot,
                                                           const LinearAlgebra::BlockVector &z,
                                                           LinearAlgebra::BlockVector &previous_field_adjoint,
                                                           LinearAlgebra::BlockVector *previous_previous_field_adjoint) const
    {
      // z is solver output and deliberately owned-only/writable. FEValues
      // needs locally relevant entries, so materialize a short-lived ghosted
      // read view without changing the solver vector itself.
      LinearAlgebra::BlockVector z_read;
      z_read.reinit(this->introspection().index_sets.system_partitioning,
                    this->introspection().index_sets.system_relevant_partitioning,
                    this->get_mpi_communicator());
      z_read = z;

      const unsigned int quadrature_degree =
        this->get_fe().base_element(advection_field.base_element(this->introspection())).degree + 1;
      const QGauss<dim> quadrature_formula(quadrature_degree);
      const unsigned int dofs_per_cell = this->get_fe().dofs_per_cell;
      const FEValuesExtractors::Scalar field_extractor =
        advection_field.scalar_extractor(this->introspection());

      FEValues<dim> fe_values(this->get_mapping(),
                              this->get_fe(),
                              quadrature_formula,
                              update_values |
                              update_gradients |
                              update_quadrature_points |
                              update_JxW_values);

      std::vector<double> z_values(quadrature_formula.size());
      Vector<double> local_previous(dofs_per_cell);
      Vector<double> local_previous_previous(dofs_per_cell);
      std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

      const bool use_bdf2_scheme = (snapshot.timestep_number > 1);
      const double previous_coefficient =
        use_bdf2_scheme ? (1.0 + snapshot.time_step / snapshot.old_time_step) : 1.0;
      const double previous_previous_coefficient =
        use_bdf2_scheme
        ? -(snapshot.time_step * snapshot.time_step)
        / (snapshot.old_time_step * (snapshot.time_step + snapshot.old_time_step))
        : 0.0;

      // The history portion of b_n is mass-like. In the variable-step BDF2
      // convention used by the forward assembly it contains
      //
      //   integral rho*C_p [a_1 q_{n-1}+a_2 q_{n-2}] phi_i dx,
      //   a_1 = 1+dt/dt_old,
      //   a_2 = -dt^2/[dt_old(dt+dt_old)].
      //
      // Its transpose therefore integrates z phi_j with the same coefficients
      // and scatters to the two history slots. For composition rho*C_p is
      // replaced by one. Constraints are applied during local-to-global
      // distribution, making this the transpose on the constrained FE space.
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            fe_values.reinit(cell);
            fe_values[field_extractor]
            .get_function_values(z_read, z_values);

            local_previous = 0.0;
            local_previous_previous = 0.0;
            cell->get_dof_indices(local_dof_indices);

            MaterialModel::MaterialModelInputs<dim> in(fe_values,
                                                       cell,
                                                       this->introspection(),
                                                       simulator->current_linearization_point);
            MaterialModel::MaterialModelOutputs<dim> out(fe_values.n_quadrature_points,
                                                         this->n_compositional_fields());
            in.requested_properties =
              MaterialModel::MaterialProperties::equation_of_state_properties;
            this->get_material_model().evaluate(in, out);

            if (this->get_parameters().formulation_temperature_equation ==
                Parameters<dim>::Formulation::TemperatureEquation::reference_density_profile)
              for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
                out.densities[q] =
                  this->get_adiabatic_conditions().density(fe_values.quadrature_point(q));

            for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
              {
                const double density_c_p =
                  advection_field.is_temperature()
                  ? out.densities[q] * out.specific_heat[q]
                  : 1.0;
                const double JxW = fe_values.JxW(q);

                for (unsigned int i = 0; i < dofs_per_cell; ++i)
                  {
                    const double phi_i =
                      fe_values[field_extractor].value(i, q);
                    const double contribution = z_values[q] * density_c_p * phi_i * JxW;

                    local_previous(i) += previous_coefficient * contribution;
                    if (use_bdf2_scheme)
                      local_previous_previous(i) += previous_previous_coefficient * contribution;
                  }
              }

            this->get_current_constraints().distribute_local_to_global(local_previous,
                                                                       local_dof_indices,
                                                                       previous_field_adjoint);

            if (use_bdf2_scheme)
              {
                AssertThrow(previous_previous_field_adjoint != nullptr,
                            ExcInternalError());
                this->get_current_constraints().distribute_local_to_global(local_previous_previous,
                                                                           local_dof_indices,
                                                                           *previous_previous_field_adjoint);
              }
          }

      previous_field_adjoint.compress(VectorOperation::add);
      if (use_bdf2_scheme)
        previous_previous_field_adjoint->compress(VectorOperation::add);
    }



    template <int dim>
    void
    AdvectionAdjointCalculator<dim>::add_velocity_transpose(const AdvectionField &advection_field,
                                                            const ForwardStateView<dim> &snapshot,
                                                            const LinearAlgebra::BlockVector &z,
                                                            LinearAlgebra::BlockVector &previous_stokes_adjoint_rhs,
                                                            LinearAlgebra::BlockVector *previous_previous_stokes_adjoint_rhs) const
    {
      // z is an owned-only solver output. Materialize a local ghosted view
      // solely for the FE evaluation below.
      LinearAlgebra::BlockVector z_read;
      z_read.reinit(this->introspection().index_sets.system_partitioning,
                    this->introspection().index_sets.system_relevant_partitioning,
                    this->get_mpi_communicator());
      z_read = z;

      const unsigned int quadrature_degree =
        this->get_fe().base_element(advection_field.base_element(this->introspection())).degree + 1;
      const QGauss<dim> quadrature_formula(quadrature_degree);
      const unsigned int dofs_per_cell = this->get_fe().dofs_per_cell;
      const FEValuesExtractors::Scalar field_extractor =
        advection_field.scalar_extractor(this->introspection());

      FEValues<dim> fe_values(this->get_mapping(),
                              this->get_fe(),
                              quadrature_formula,
                              update_values |
                              update_gradients |
                              update_quadrature_points |
                              update_JxW_values);

      std::vector<double> z_values(quadrature_formula.size());
      std::vector<Tensor<1,dim>> field_gradients(quadrature_formula.size());
      Vector<double> local_previous(dofs_per_cell);
      Vector<double> local_previous_previous(dofs_per_cell);
      std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

      const bool use_bdf2_scheme = (snapshot.timestep_number > 1);
      const double gamma1 =
        use_bdf2_scheme ? (1.0 + snapshot.time_step / snapshot.old_time_step) : 1.0;
      const double gamma2 =
        use_bdf2_scheme ? -snapshot.time_step / snapshot.old_time_step : 0.0;

      // The forward transport contribution has the form
      //
      //   dt integral rho*C_p (u*.grad(q_n)) phi_i dx,
      //   u* = gamma1 u_{n-1}+gamma2 u_{n-2}.
      //
      // Contracting with z produces, for a velocity basis function psi_j,
      //
      //   -dt integral rho*C_p z (psi_j.grad(q_n)) dx.
      //
      // The minus sign follows the b-Aq residual convention. Multiplication by
      // gamma1/gamma2 then sends this seed to the two quasi-static Stokes
      // states from which u* was extrapolated.
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            fe_values.reinit(cell);
            fe_values[field_extractor]
            .get_function_values(z_read, z_values);
            fe_values[field_extractor]
            .get_function_gradients(simulator->solution, field_gradients);

            local_previous = 0.0;
            local_previous_previous = 0.0;
            cell->get_dof_indices(local_dof_indices);

            MaterialModel::MaterialModelInputs<dim> in(fe_values,
                                                       cell,
                                                       this->introspection(),
                                                       simulator->current_linearization_point);
            MaterialModel::MaterialModelOutputs<dim> out(fe_values.n_quadrature_points,
                                                         this->n_compositional_fields());
            in.requested_properties =
              MaterialModel::MaterialProperties::equation_of_state_properties;
            this->get_material_model().evaluate(in, out);

            if (this->get_parameters().formulation_temperature_equation ==
                Parameters<dim>::Formulation::TemperatureEquation::reference_density_profile)
              for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
                out.densities[q] =
                  this->get_adiabatic_conditions().density(fe_values.quadrature_point(q));

            for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
              {
                const double density_c_p =
                  advection_field.is_temperature()
                  ? out.densities[q] * out.specific_heat[q]
                  : 1.0;
                const double scale =
                  -snapshot.time_step * density_c_p * z_values[q] * fe_values.JxW(q);

                for (unsigned int i = 0; i < dofs_per_cell; ++i)
                  if (this->introspection().component_masks.velocities[
                        this->get_fe().system_to_component_index(i).first])
                    {
                      const Tensor<1,dim> phi_u =
                        fe_values[this->introspection().extractors.velocities].value(i, q);
                      const double contribution =
                        scale * (phi_u * field_gradients[q]);

                      local_previous(i) += gamma1 * contribution;
                      if (use_bdf2_scheme)
                        local_previous_previous(i) += gamma2 * contribution;
                    }
              }

            this->get_current_constraints().distribute_local_to_global(local_previous,
                                                                       local_dof_indices,
                                                                       previous_stokes_adjoint_rhs);

            if (use_bdf2_scheme)
              {
                AssertThrow(previous_previous_stokes_adjoint_rhs != nullptr,
                            ExcInternalError());
                this->get_current_constraints().distribute_local_to_global(local_previous_previous,
                                                                           local_dof_indices,
                                                                           *previous_previous_stokes_adjoint_rhs);
              }
          }

      previous_stokes_adjoint_rhs.compress(VectorOperation::add);
      if (use_bdf2_scheme)
        previous_previous_stokes_adjoint_rhs->compress(VectorOperation::add);
    }



    template <int dim>
    void
    AdvectionAdjointCalculator<dim>::add_temperature_material_prefactor_transpose(
      const ForwardStateView<dim> &snapshot,
      const LinearAlgebra::BlockVector &z,
      LinearAlgebra::BlockVector &previous_temperature_adjoint,
      LinearAlgebra::BlockVector *previous_previous_temperature_adjoint,
      std::vector<LinearAlgebra::BlockVector> *previous_composition_adjoints,
      std::vector<LinearAlgebra::BlockVector> *previous_previous_composition_adjoints) const
    {
      if (this->get_parameters().formulation_temperature_equation ==
          Parameters<dim>::Formulation::TemperatureEquation::reference_density_profile)
        return;

      // z is the owned-only output of the transposed advection solve. This
      // material-prefactor transpose evaluates it with FEValues, so create a
      // short-lived locally-relevant read view at the FE boundary.
      LinearAlgebra::BlockVector z_read;
      z_read.reinit(this->introspection().index_sets.system_partitioning,
                    this->introspection().index_sets.system_relevant_partitioning,
                    this->get_mpi_communicator());
      z_read = z;

      const unsigned int quadrature_degree =
        this->get_fe().base_element(this->introspection().base_elements.temperature).degree + 1;
      const QGauss<dim> quadrature_formula(quadrature_degree);
      const unsigned int dofs_per_cell = this->get_fe().dofs_per_cell;

      FEValues<dim> fe_values(this->get_mapping(),
                              this->get_fe(),
                              quadrature_formula,
                              update_values |
                              update_gradients |
                              update_quadrature_points |
                              update_JxW_values);

      std::vector<double> z_values(quadrature_formula.size());
      std::vector<double> temperature_values(quadrature_formula.size());
      std::vector<Tensor<1, dim>> temperature_gradients(quadrature_formula.size());
      std::vector<double> old_temperature_values(quadrature_formula.size());
      std::vector<double> old_old_temperature_values(quadrature_formula.size());
      std::vector<Tensor<1, dim>> current_velocity_values(quadrature_formula.size());
      std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

      const bool use_bdf2_scheme = (snapshot.timestep_number > 1);
      const double bdf2_factor = use_bdf2_scheme
                                 ? (2.0 * snapshot.time_step + snapshot.old_time_step)
                                 / (snapshot.time_step + snapshot.old_time_step)
                                 : 1.0;
      const double gamma1 =
        use_bdf2_scheme ? (1.0 + snapshot.time_step / snapshot.old_time_step) : 1.0;
      const double gamma2 =
        use_bdf2_scheme ? -snapshot.time_step / snapshot.old_time_step : 0.0;

      // Differentiate the temperature equation through a=rho(T,C) C_p(T,C).
      // With the forward residual rearranged as b-A T_n, the local seed is
      //
      //   bar(a)_q = z_q [H_q-dt u_q.grad(T_n)-bdf T_n] JxW_q,
      //
      // where H_q is the BDF history combination. The product rule gives
      // bar(rho)=C_p bar(a) and bar(C_p)=rho bar(a). The material-model VJP
      // maps these output seeds to temperature and composition inputs, and
      // the scatter applies the same extrapolation weights gamma1/gamma2 used
      // when those inputs were evaluated in the forward assembly.
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            fe_values.reinit(cell);
            cell->get_dof_indices(local_dof_indices);

            fe_values[this->introspection().extractors.temperature]
            .get_function_values(z_read, z_values);
            fe_values[this->introspection().extractors.temperature]
            .get_function_values(simulator->solution, temperature_values);
            fe_values[this->introspection().extractors.temperature]
            .get_function_gradients(simulator->solution, temperature_gradients);
            fe_values[this->introspection().extractors.temperature]
            .get_function_values(simulator->old_solution, old_temperature_values);
            fe_values[this->introspection().extractors.temperature]
            .get_function_values(simulator->old_old_solution, old_old_temperature_values);
            fe_values[this->introspection().extractors.velocities]
            .get_function_values(simulator->current_linearization_point, current_velocity_values);

            MaterialModel::MaterialModelInputs<dim> in(fe_values,
                                                       cell,
                                                       this->introspection(),
                                                       simulator->current_linearization_point);
            MaterialModel::MaterialModelOutputs<dim> out(fe_values.n_quadrature_points,
                                                         this->n_compositional_fields());
            in.requested_properties =
              MaterialModel::MaterialProperties::equation_of_state_properties;
            this->get_material_model().evaluate(in, out);

            MaterialModelOutputAdjoints<dim> bar_out(fe_values.n_quadrature_points);

            for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
              {
                const double old_field_term =
                  use_bdf2_scheme
                  ? (old_temperature_values[q] * (1.0 + snapshot.time_step / snapshot.old_time_step)
                     - old_old_temperature_values[q] * (snapshot.time_step * snapshot.time_step)
                     / (snapshot.old_time_step * (snapshot.time_step + snapshot.old_time_step)))
                  : old_temperature_values[q];
                const double operator_field_term =
                  snapshot.time_step * (current_velocity_values[q] * temperature_gradients[q])
                  + bdf2_factor * temperature_values[q];
                const double coefficient_seed =
                  z_values[q] * (old_field_term - operator_field_term) * fe_values.JxW(q);

                if (coefficient_seed == 0.0)
                  continue;

                bar_out.densities[q] += out.specific_heat[q] * coefficient_seed;
                bar_out.specific_heat[q] += out.densities[q] * coefficient_seed;
              }

            MaterialModelInputAdjoints<dim> bar_in(fe_values.n_quadrature_points,
                                                   this->n_compositional_fields());
            const MaterialModelAdjoint<dim> material_model_adjoint(*simulator);
            material_model_adjoint.apply_derivative_transpose(in,
                                                              out,
                                                              bar_out,
                                                              bar_in);

            const MaterialModelInputAdjointScatter<dim> material_input_scatter(*simulator);
            material_input_scatter.scatter_temperature_advection_inputs(
              fe_values,
              local_dof_indices,
              bar_in,
              gamma1,
              gamma2,
              previous_temperature_adjoint,
              previous_previous_temperature_adjoint,
              previous_composition_adjoints,
              previous_previous_composition_adjoints);
          }

      previous_temperature_adjoint.compress(VectorOperation::add);
      if (use_bdf2_scheme)
        {
          AssertThrow(previous_previous_temperature_adjoint != nullptr,
                      ExcInternalError());
          previous_previous_temperature_adjoint->compress(VectorOperation::add);
        }
      for (unsigned int c = 0; c < this->introspection().n_compositional_fields; ++c)
        if (previous_composition_adjoints != nullptr)
          {
            (*previous_composition_adjoints)[c].compress(VectorOperation::add);
            if (use_bdf2_scheme)
              {
                AssertThrow(previous_previous_composition_adjoints != nullptr,
                            ExcInternalError());
                (*previous_previous_composition_adjoints)[c].compress(VectorOperation::add);
              }
          }
    }



    template <int dim>
    void
    AdvectionAdjointCalculator<dim>::accumulate_fused_advection_residual_transposes(
      const AdvectionField &advection_field,
      const ForwardStateView<dim> &snapshot,
      const LinearAlgebra::BlockVector &z_read,
      const bool compute_ev_coefficient_seed,
      std::vector<double> &artificial_viscosity_seed,
      LinearAlgebra::BlockVector &previous_field_adjoint,
      LinearAlgebra::BlockVector *previous_previous_field_adjoint,
      LinearAlgebra::BlockVector &previous_stokes_adjoint_rhs,
      LinearAlgebra::BlockVector *previous_previous_stokes_adjoint_rhs,
      std::vector<LinearAlgebra::BlockVector> *previous_composition_adjoints,
      std::vector<LinearAlgebra::BlockVector> *previous_previous_composition_adjoints) const
    {
      const bool is_temperature = advection_field.is_temperature();
      const bool use_reference_density =
        is_temperature
        && (this->get_parameters().formulation_temperature_equation
            == Parameters<dim>::Formulation::TemperatureEquation::reference_density_profile);
      const bool use_bdf2_scheme = (snapshot.timestep_number > 1);

      const auto model_dependence = this->get_material_model().get_model_dependence();
      const auto eos_dependence =
        model_dependence.density | model_dependence.specific_heat;
      const bool evaluate_material_prefactor_transpose =
        is_temperature
        && !use_reference_density
        && ((eos_dependence
             & (MaterialModel::NonlinearDependence::temperature
                | MaterialModel::NonlinearDependence::compositional_fields
                | MaterialModel::NonlinearDependence::pressure)) != 0);
      const bool need_strain_rate_for_eos =
        is_temperature
        && ((eos_dependence & MaterialModel::NonlinearDependence::strain_rate) != 0);

      const Vector<double> *artificial_viscosity_per_cell = nullptr;
      const Vector<double> *minimum_physical_diffusion_per_cell = nullptr;
      const Vector<double> *maximum_physical_diffusion_per_cell = nullptr;
      if (compute_ev_coefficient_seed)
        {
          AssertThrow(this->get_parameters().advection_stabilization_method
                      == Parameters<dim>::AdvectionStabilizationMethod::entropy_viscosity,
                      ExcMessage("ArtificialViscosityAdjoint currently supports only entropy-viscosity stabilization."));
          artificial_viscosity_per_cell =
            &simulator->last_advection_artificial_viscosity_per_cell;
          minimum_physical_diffusion_per_cell =
            &simulator->last_advection_physical_diffusion_min_per_cell;
          maximum_physical_diffusion_per_cell =
            &simulator->last_advection_physical_diffusion_max_per_cell;
          AssertThrow(artificial_viscosity_per_cell->size()
                      == this->get_dof_handler().get_triangulation().n_active_cells(),
                      ExcMessage("The artificial-viscosity adjoint seed requires the advection "
                                 "system to be assembled first so that the cellwise stabilization "
                                 "coefficients are available."));
          AssertThrow(minimum_physical_diffusion_per_cell->size() == artificial_viscosity_per_cell->size() &&
                      maximum_physical_diffusion_per_cell->size() == artificial_viscosity_per_cell->size(),
                      ExcMessage("The artificial-viscosity adjoint seed requires cached physical diffusion "
                                 "bounds from the same temperature advection assembly."));
          artificial_viscosity_seed.assign(artificial_viscosity_per_cell->size(), 0.0);
        }

      const unsigned int quadrature_degree =
        this->get_fe().base_element(advection_field.base_element(this->introspection())).degree + 1;
      const QGauss<dim> quadrature_formula(quadrature_degree);
      const unsigned int n_q_points = quadrature_formula.size();
      const unsigned int dofs_per_cell = this->get_fe().dofs_per_cell;
      const FEValuesExtractors::Scalar field_extractor =
        advection_field.scalar_extractor(this->introspection());
      const unsigned int field_component_index =
        advection_field.component_index(this->introspection());

      FEValues<dim> fe_values(this->get_mapping(),
                              this->get_fe(),
                              quadrature_formula,
                              update_values |
                              update_gradients |
                              update_quadrature_points |
                              update_JxW_values);

      // Hoist all per-cell buffers and material-model containers outside the
      // active-cell loop to avoid millions of heap allocations per time step.
      std::vector<double> z_values(n_q_points);
      std::vector<Tensor<1, dim>> z_gradients(n_q_points);
      std::vector<double> field_values(n_q_points);
      std::vector<Tensor<1, dim>> field_gradients(n_q_points);
      std::vector<double> old_field_values(n_q_points);
      std::vector<double> old_old_field_values(n_q_points);
      std::vector<Tensor<1, dim>> current_velocity_values(n_q_points);

      Vector<double> local_previous_field(dofs_per_cell);
      Vector<double> local_previous_previous_field(dofs_per_cell);
      Vector<double> local_previous_stokes(dofs_per_cell);
      Vector<double> local_previous_previous_stokes(dofs_per_cell);
      std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

      // Precompute component classification for each local DoF once per step.
      std::vector<bool> is_field_dof(dofs_per_cell, false);
      std::vector<bool> is_velocity_dof(dofs_per_cell, false);
      for (unsigned int i = 0; i < dofs_per_cell; ++i)
        {
          const unsigned int comp = this->get_fe().system_to_component_index(i).first;
          is_field_dof[i] = (comp == field_component_index);
          is_velocity_dof[i] = this->introspection().component_masks.velocities[comp];
        }

      MaterialModel::MaterialModelInputs<dim> in(n_q_points,
                                                 this->n_compositional_fields());
      MaterialModel::MaterialModelOutputs<dim> out(n_q_points,
                                                   this->n_compositional_fields());
      in.requested_properties =
        MaterialModel::MaterialProperties::equation_of_state_properties;

      MaterialModelOutputAdjoints<dim> bar_out(n_q_points);
      MaterialModelInputAdjoints<dim> bar_in(n_q_points,
                                             this->n_compositional_fields());
      const MaterialModelAdjoint<dim> material_model_adjoint(*simulator);
      const MaterialModelInputAdjointScatter<dim> material_input_scatter(*simulator);

      const double bdf2_factor =
        use_bdf2_scheme
        ? (2.0 * snapshot.time_step + snapshot.old_time_step)
        / (snapshot.time_step + snapshot.old_time_step)
        : 1.0;
      const double history_a1 =
        use_bdf2_scheme ? (1.0 + snapshot.time_step / snapshot.old_time_step) : 1.0;
      const double history_a2 =
        use_bdf2_scheme
        ? -(snapshot.time_step * snapshot.time_step)
        / (snapshot.old_time_step * (snapshot.time_step + snapshot.old_time_step))
        : 0.0;
      const double gamma1 =
        use_bdf2_scheme ? (1.0 + snapshot.time_step / snapshot.old_time_step) : 1.0;
      const double gamma2 =
        use_bdf2_scheme ? -snapshot.time_step / snapshot.old_time_step : 0.0;

      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            fe_values.reinit(cell);
            cell->get_dof_indices(local_dof_indices);

            fe_values[field_extractor].get_function_values(z_read, z_values);
            fe_values[field_extractor].get_function_gradients(simulator->solution,
                                                              field_gradients);

            const unsigned int active_cell_index = cell->active_cell_index();
            bool ev_active_on_cell = false;
            if (compute_ev_coefficient_seed)
              {
                const double artificial_viscosity =
                  (*artificial_viscosity_per_cell)[active_cell_index];
                const double minimum_physical_diffusion =
                  (*minimum_physical_diffusion_per_cell)[active_cell_index];
                const double maximum_physical_diffusion =
                  (*maximum_physical_diffusion_per_cell)[active_cell_index];

                if (artificial_viscosity > minimum_physical_diffusion)
                  {
                    AssertThrow(artificial_viscosity > maximum_physical_diffusion,
                                ExcMessage("The artificial-viscosity adjoint seed currently supports only cells "
                                           "where max(k, nu_art) selects the same branch at every quadrature point. "
                                           "A cell with mixed physical/artificial diffusion branches needs a "
                                           "quadrature-point active-set cache."));
                    ev_active_on_cell = true;
                    fe_values[field_extractor].get_function_gradients(z_read, z_gradients);
                  }
              }

            if (is_temperature)
              {
                in.reinit(fe_values,
                          cell,
                          this->introspection(),
                          simulator->current_linearization_point,
                          need_strain_rate_for_eos);
                this->get_material_model().evaluate(in, out);

                if (use_reference_density)
                  for (unsigned int q = 0; q < n_q_points; ++q)
                    out.densities[q] =
                      this->get_adiabatic_conditions().density(fe_values.quadrature_point(q));
              }

            if (evaluate_material_prefactor_transpose)
              {
                fe_values[field_extractor].get_function_values(simulator->solution,
                                                               field_values);
                fe_values[field_extractor].get_function_values(simulator->old_solution,
                                                               old_field_values);
                if (use_bdf2_scheme)
                  fe_values[field_extractor].get_function_values(simulator->old_old_solution,
                                                                 old_old_field_values);
                fe_values[this->introspection().extractors.velocities]
                .get_function_values(simulator->current_linearization_point,
                                     current_velocity_values);

                std::fill(bar_out.densities.begin(), bar_out.densities.end(), 0.0);
                std::fill(bar_out.specific_heat.begin(), bar_out.specific_heat.end(), 0.0);
              }

            local_previous_field = 0.0;
            local_previous_previous_field = 0.0;
            local_previous_stokes = 0.0;
            local_previous_previous_stokes = 0.0;

            bool has_nonzero_material_seed = false;
            double ev_seed_cell = 0.0;

            for (unsigned int q = 0; q < n_q_points; ++q)
              {
                const double JxW = fe_values.JxW(q);
                const double density_c_p =
                  is_temperature ? (out.densities[q] * out.specific_heat[q]) : 1.0;
                const double history_scale = z_values[q] * density_c_p * JxW;
                const double velocity_scale = -snapshot.time_step * history_scale;

                for (unsigned int i = 0; i < dofs_per_cell; ++i)
                  {
                    if (is_field_dof[i])
                      {
                        const double contribution =
                          history_scale * fe_values[field_extractor].value(i, q);
                        local_previous_field(i) += history_a1 * contribution;
                        if (use_bdf2_scheme)
                          local_previous_previous_field(i) += history_a2 * contribution;
                      }
                    else if (is_velocity_dof[i])
                      {
                        const Tensor<1, dim> phi_u =
                          fe_values[this->introspection().extractors.velocities].value(i, q);
                        const double contribution =
                          velocity_scale * (phi_u * field_gradients[q]);
                        local_previous_stokes(i) += gamma1 * contribution;
                        if (use_bdf2_scheme)
                          local_previous_previous_stokes(i) += gamma2 * contribution;
                      }
                  }

                if (evaluate_material_prefactor_transpose)
                  {
                    const double old_field_term =
                      use_bdf2_scheme
                      ? (old_field_values[q] * history_a1 + old_old_field_values[q] * history_a2)
                      : old_field_values[q];
                    const double operator_field_term =
                      snapshot.time_step * (current_velocity_values[q] * field_gradients[q])
                      + bdf2_factor * field_values[q];
                    const double coefficient_seed =
                      z_values[q] * (old_field_term - operator_field_term) * JxW;

                    if (coefficient_seed != 0.0)
                      {
                        bar_out.densities[q] += out.specific_heat[q] * coefficient_seed;
                        bar_out.specific_heat[q] += out.densities[q] * coefficient_seed;
                        has_nonzero_material_seed = true;
                      }
                  }

                if (ev_active_on_cell)
                  ev_seed_cell -=
                    snapshot.time_step * (z_gradients[q] * field_gradients[q]) * JxW;
              }

            if (ev_active_on_cell)
              artificial_viscosity_seed[active_cell_index] = ev_seed_cell;

            this->get_current_constraints().distribute_local_to_global(local_previous_field,
                                                                       local_dof_indices,
                                                                       previous_field_adjoint);
            this->get_current_constraints().distribute_local_to_global(local_previous_stokes,
                                                                       local_dof_indices,
                                                                       previous_stokes_adjoint_rhs);
            if (use_bdf2_scheme)
              {
                AssertThrow(previous_previous_field_adjoint != nullptr
                            && previous_previous_stokes_adjoint_rhs != nullptr,
                            ExcInternalError());
                this->get_current_constraints().distribute_local_to_global(local_previous_previous_field,
                                                                           local_dof_indices,
                                                                           *previous_previous_field_adjoint);
                this->get_current_constraints().distribute_local_to_global(local_previous_previous_stokes,
                                                                           local_dof_indices,
                                                                           *previous_previous_stokes_adjoint_rhs);
              }

            if (evaluate_material_prefactor_transpose && has_nonzero_material_seed)
              {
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
                  gamma1,
                  gamma2,
                  previous_field_adjoint,
                  previous_previous_field_adjoint,
                  previous_composition_adjoints,
                  previous_previous_composition_adjoints);
              }
          }

      previous_field_adjoint.compress(VectorOperation::add);
      previous_stokes_adjoint_rhs.compress(VectorOperation::add);
      if (use_bdf2_scheme)
        {
          previous_previous_field_adjoint->compress(VectorOperation::add);
          previous_previous_stokes_adjoint_rhs->compress(VectorOperation::add);
        }
      if (evaluate_material_prefactor_transpose && previous_composition_adjoints != nullptr)
        for (unsigned int c = 0; c < this->introspection().n_compositional_fields; ++c)
          {
            (*previous_composition_adjoints)[c].compress(VectorOperation::add);
            if (use_bdf2_scheme)
              {
                AssertThrow(previous_previous_composition_adjoints != nullptr,
                            ExcInternalError());
                (*previous_previous_composition_adjoints)[c].compress(VectorOperation::add);
              }
          }
    }



    template <int dim>
    void
    AdvectionAdjointCalculator<dim>::propagate_advection_field_adjoint(const AdvectionField &advection_field,
                                                                       const ForwardStateView<dim> &snapshot,
                                                                       const LinearAlgebra::BlockVector &current_field_adjoint,
                                                                       LinearAlgebra::BlockVector &previous_field_adjoint,
                                                                       LinearAlgebra::BlockVector *previous_previous_field_adjoint,
                                                                       LinearAlgebra::BlockVector &previous_stokes_adjoint_rhs,
                                                                       LinearAlgebra::BlockVector *previous_previous_stokes_adjoint_rhs)
    {
      // Each propagation call realizes one discrete reverse-time edge:
      // restore state n, reassemble A_n, solve A_n^T z_n=bar(q_n), and apply
      // (partial R_n/partial x)^T z_n to every predecessor x. The scoped state
      // guard makes this transaction exception-safe and prevents replay of an
      // old time level from leaking time, constraints, matrices, or pressure
      // normalization into the enclosing reverse sweep.
      ScopedSimulatorState<dim> simulator_state(*simulator);

      simulator->solution = snapshot.solution.get();
      simulator->old_solution = snapshot.old_solution.get();
      simulator->old_old_solution = snapshot.old_old_solution.get();
      simulator->current_linearization_point = snapshot.advection_linearization_point.get();
      simulator->time = snapshot.time;
      simulator->time_step = snapshot.time_step;
      simulator->old_time_step = snapshot.old_time_step;
      simulator->timestep_number = snapshot.timestep_number;
      simulator->last_pressure_normalization_adjustment =
        snapshot.pressure_normalization_adjustment;

      BoundaryConditions<dim> boundary_conditions;
      boundary_conditions.build_temperature_adjoint_constraints(snapshot,
                                                                simulator->current_constraints);

      simulator->assemble_advection_system(advection_field);

      LinearAlgebra::BlockVector z;
      solve_transposed_advection_system(advection_field, current_field_adjoint, z);

      // Materialize one shared ghosted view of z for all downstream FE transposes.
      LinearAlgebra::BlockVector z_read;
      z_read.reinit(this->introspection().index_sets.system_partitioning,
                    this->introspection().index_sets.system_relevant_partitioning,
                    this->get_mpi_communicator());
      z_read = z;

      const bool use_entropy_viscosity =
        (this->get_parameters().advection_stabilization_method
         == Parameters<dim>::AdvectionStabilizationMethod::entropy_viscosity);
      std::vector<double> artificial_viscosity_seed;

      // Single fused pass over QGauss(deg + 1): history mass, extrapolated
      // velocity transport, and (when EV is active) cellwise EV seed.
      accumulate_fused_advection_residual_transposes(
        advection_field,
        snapshot,
        z_read,
        use_entropy_viscosity,
        artificial_viscosity_seed,
        previous_field_adjoint,
        previous_previous_field_adjoint,
        previous_stokes_adjoint_rhs,
        previous_previous_stokes_adjoint_rhs);

      if (use_entropy_viscosity)
        {
          double local_seed_norm_square = 0.0;
          for (const double value : artificial_viscosity_seed)
            local_seed_norm_square += value * value;

          this->get_pcout() << "   Artificial-viscosity coefficient adjoint seed norm: "
                            << std::sqrt(local_seed_norm_square) << std::endl;

          ArtificialViscosityAdjoint<dim> artificial_viscosity_adjoint(*simulator);
          artificial_viscosity_adjoint.add_estimator_transpose(
            advection_field,
            snapshot,
            artificial_viscosity_seed,
            previous_field_adjoint,
            previous_previous_field_adjoint,
            previous_stokes_adjoint_rhs,
            previous_previous_stokes_adjoint_rhs);
        }
    }



    template <int dim>
    void
    AdvectionAdjointCalculator<dim>::propagate_temperature_adjoint(const ForwardStateView<dim> &snapshot,
                                                                   const LinearAlgebra::BlockVector &current_temperature_adjoint,
                                                                   LinearAlgebra::BlockVector &previous_temperature_adjoint,
                                                                   LinearAlgebra::BlockVector *previous_previous_temperature_adjoint,
                                                                   LinearAlgebra::BlockVector &previous_stokes_adjoint_rhs,
                                                                   LinearAlgebra::BlockVector *previous_previous_stokes_adjoint_rhs,
                                                                   std::vector<LinearAlgebra::BlockVector> *previous_composition_adjoints,
                                                                   std::vector<LinearAlgebra::BlockVector> *previous_previous_composition_adjoints)
    {
      // Temperature propagation is intentionally not just a call to the
      // generic field propagation: rho*C_p can depend on temperature and
      // composition, so the transpose must pass through the material model
      // alongside the common BDF history, velocity, and EV seed terms.
      ScopedSimulatorState<dim> simulator_state(*simulator);

      simulator->solution = snapshot.solution.get();
      simulator->old_solution = snapshot.old_solution.get();
      simulator->old_old_solution = snapshot.old_old_solution.get();
      simulator->current_linearization_point = snapshot.advection_linearization_point.get();
      simulator->time = snapshot.time;
      simulator->time_step = snapshot.time_step;
      simulator->old_time_step = snapshot.old_time_step;
      simulator->timestep_number = snapshot.timestep_number;
      simulator->last_pressure_normalization_adjustment =
        snapshot.pressure_normalization_adjustment;

      BoundaryConditions<dim> boundary_conditions;
      boundary_conditions.build_temperature_adjoint_constraints(snapshot,
                                                                simulator->current_constraints);

      simulator->assemble_advection_system(AdvectionField::temperature());

      LinearAlgebra::BlockVector z;
      solve_transposed_advection_system(AdvectionField::temperature(),
                                        current_temperature_adjoint,
                                        z);

      // Materialize one shared ghosted view of z for all downstream FE transposes.
      LinearAlgebra::BlockVector z_read;
      z_read.reinit(this->introspection().index_sets.system_partitioning,
                    this->introspection().index_sets.system_relevant_partitioning,
                    this->get_mpi_communicator());
      z_read = z;

      const bool use_entropy_viscosity =
        (this->get_parameters().advection_stabilization_method
         == Parameters<dim>::AdvectionStabilizationMethod::entropy_viscosity);
      std::vector<double> artificial_viscosity_seed;

      // Single fused pass over QGauss(deg + 1): history mass, extrapolated
      // velocity transport, temperature material-prefactor (rho*C_p), and
      // (when EV is active) cellwise EV seed.
      accumulate_fused_advection_residual_transposes(
        AdvectionField::temperature(),
        snapshot,
        z_read,
        use_entropy_viscosity,
        artificial_viscosity_seed,
        previous_temperature_adjoint,
        previous_previous_temperature_adjoint,
        previous_stokes_adjoint_rhs,
        previous_previous_stokes_adjoint_rhs,
        previous_composition_adjoints,
        previous_previous_composition_adjoints);

      if (use_entropy_viscosity)
        {
          double local_seed_norm_square = 0.0;
          for (const double value : artificial_viscosity_seed)
            local_seed_norm_square += value * value;

          this->get_pcout() << "   Artificial-viscosity coefficient adjoint seed norm: "
                            << std::sqrt(local_seed_norm_square) << std::endl;

          ArtificialViscosityAdjoint<dim> artificial_viscosity_adjoint(*simulator);
          artificial_viscosity_adjoint.add_estimator_transpose(
            AdvectionField::temperature(),
            snapshot,
            artificial_viscosity_seed,
            previous_temperature_adjoint,
            previous_previous_temperature_adjoint,
            previous_stokes_adjoint_rhs,
            previous_previous_stokes_adjoint_rhs,
            previous_composition_adjoints,
            previous_previous_composition_adjoints);
        }
    }
  }
}

namespace aspect
{
#define INSTANTIATE(dim) \
  template class Adjoint::AdvectionAdjointCalculator<dim>;

  ASPECT_INSTANTIATE(INSTANTIATE)

#undef INSTANTIATE
}
