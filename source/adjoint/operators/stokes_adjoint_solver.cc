/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.

  ASPECT is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2, or (at your option)
  any later version.
*/

#include <aspect/adjoint/operators/boundary_conditions.h>
#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/core/simulator_state.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/adjoint/operators/stokes_coefficient_vjp.h>
#include <aspect/simulator.h>

#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/sparsity_tools.h>

#include <cmath>
#include <aspect/geometry_model/spherical_shell.h>
#include <deal.II/lac/lapack_full_matrix.h>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    StokesAdjointSolver<dim>::StokesAdjointSolver(Simulator<dim> &simulator_object)
      :
      simulator(simulator_object)
    {
      this->initialize_simulator(simulator_object);
    }



    template <int dim>
    AssembledStokesLinearization StokesAdjointSolver<dim>::assembled_linearization() const
    {
      AssertThrow(!simulator.stokes_matrix_free && !simulator.parameters.use_direct_stokes_solver
                  && !simulator.parameters.include_melt_transport && !simulator.assemble_newton_stokes_system,
                  ExcMessage("Stokes linearization diagnostics require the assembled two-block Picard path."));
      AssertThrow(this->introspection().block_indices.velocities == 0
                  && this->introspection().block_indices.pressure == 1
                  && simulator.system_matrix.n_block_rows() >= 2 && simulator.system_rhs.n_blocks() >= 2,
                  ExcMessage("Stokes linearization diagnostics require velocity/pressure blocks 0/1."));
      AssertThrow(std::isfinite(simulator.pressure_scaling) && simulator.pressure_scaling > 0.0,
                  ExcMessage("No valid assembled Stokes pressure scaling is available."));
      return {simulator.system_matrix, simulator.system_rhs, simulator.pressure_shape_function_integrals,
              simulator.current_linearization_point, simulator.current_constraints,
              this->introspection().index_sets.stokes_partitioning,
              simulator.pressure_scaling, simulator.global_volume,
              simulator.do_pressure_rhs_compatibility_modification
             };
    }



    template <int dim>
    SerialStokesTransposeDiagnostics StokesAdjointSolver<dim>::solve_serial_conservative_transpose(
      const LinearAlgebra::BlockVector &rhs,
      const LinearAlgebra::BlockVector &mean,
      LinearAlgebra::BlockVector &adjoint) const
    {
      AssertThrow(dim==3 && Utilities::MPI::n_mpi_processes(this->get_mpi_communicator())==1
                  && typeid(this->get_geometry_model())==typeid(GeometryModel::SphericalShell<dim>)
                  && this->get_parameters().use_conservative_reference_density_discretization
                  && this->get_fe().base_element(this->introspection().base_elements.velocities).degree==2
                  && this->get_fe().base_element(this->introspection().base_elements.pressure).degree==1,
                  ExcMessage("Serial conservative transpose requires a native 3D Q2/Q1 shell on one MPI rank."));
      const auto view=assembled_linearization();
      const auto &partition=this->introspection().index_sets.system_partitioning;
      AssertThrow(rhs.n_blocks()==partition.size() && mean.n_blocks()==partition.size(),
                  ExcMessage("Serial conservative transpose requires owned full-system seed and mean vectors."));
      for(unsigned int block=0;block<partition.size();++block)
        {
          AssertThrow(!rhs.block(block).has_ghost_elements() && !mean.block(block).has_ghost_elements()
                      && rhs.block(block).locally_owned_elements()==partition[block]
                      && mean.block(block).locally_owned_elements()==partition[block],
                      ExcMessage("Serial conservative transpose input partitions must match the owned system layout."));
          for(const auto i:partition[block])
            AssertThrow(std::isfinite(rhs.block(block)[i]) && std::isfinite(mean.block(block)[i])
                        && (block<2 || rhs.block(block)[i]==0)
                        && (block==1 || mean.block(block)[i]==0),
                        ExcMessage("Serial conservative transpose needs finite Stokes-only seed and pressure-only mean."));
        }
      const auto nv_check=view.matrix.block(0,0).m(),np_check=view.matrix.block(1,1).m();
      for(const auto &line:view.constraints.get_lines())
        AssertThrow(line.entries.empty() && line.inhomogeneity==0
                    && !(line.index>=nv_check && line.index<nv_check+np_check),
                    ExcMessage("Serial conservative transpose requires homogeneous Dirichlet constraints and unconstrained pressure."));
      auto constrained=rhs;view.constraints.set_zero(constrained);constrained-=rhs;
      AssertThrow(constrained.l2_norm()==0,
                  ExcMessage("Serial conservative transpose requires an already condensed seed."));
      double mean_sum=0;
      for(const auto i:partition[1])mean_sum+=mean.block(1)[i];
      AssertThrow(std::abs(mean_sum-1)<1e-12,
                  ExcMessage("Serial conservative transpose mean must preserve constant pressure."));
      const auto nv=view.matrix.block(0,0).m(),np=view.matrix.block(1,1).m();
      std::vector<types::global_dof_index> free;
      for(types::global_dof_index i=0;i<nv+np;++i)
        if(!view.constraints.is_constrained(i))free.push_back(i);
      AssertThrow(free.size()<=3500,
                  ExcMessage("Serial conservative dense transpose exceeds the 3500 free-DoF memory guard."));
      const unsigned int n=free.size();
      SerialStokesTransposeDiagnostics diagnostics;
      diagnostics.free_dofs=n;
      LAPACKFullMatrix<double> border(n+1);
      Vector<double> right(n+1),solution(n+1),null(n+1),check(n+1);
      for(unsigned int i=0;i<n;++i)
        {
          const unsigned int b=free[i]>=nv;
          const auto row=free[i]-(b ? nv:0);
          right[i]=rhs.block(b)[row];
          border(i,n)=mean.block(b)[row];
          border(n,i)=b ? 1/std::sqrt(static_cast<double>(np)):0;
          for(unsigned int j=0;j<n;++j)
            {
              const unsigned int c=free[j]>=nv;
              border(i,j)=view.matrix.block(c,b).el(free[j]-(c ? nv:0),row);
            }
        }
      auto original=border;
      border.compute_lu_factorization();
      solution=right;
      border.solve(solution);
      null[n]=1;
      border.solve(null,true);
      original.vmult(check,solution);
      check-=right;
      diagnostics.augmented_true_residual=check.l2_norm();
      diagnostics.gauge_multiplier=solution[n];
      diagnostics.rhs_compatibility=0;
      double squared=0;
      for(unsigned int i=0;i<n;++i)
        {
          diagnostics.rhs_compatibility+=null[i]*right[i];
          const double r=check[i]-original(i,n)*solution[n];
          squared+=r*r;
        }
      diagnostics.raw_true_residual=std::sqrt(squared);
      AssertThrow(diagnostics.augmented_true_residual<1e-9*(1+right.l2_norm())
                  && std::isfinite(diagnostics.raw_true_residual)
                  && std::isfinite(diagnostics.rhs_compatibility)
                  && std::isfinite(diagnostics.gauge_multiplier),
                  ExcMessage("Serial conservative true augmented transpose residual failed."));
      LinearAlgebra::BlockVector result(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());
      result=0;
      for(unsigned int i=0;i<n;++i)result(free[i])=solution[i];
      view.constraints.distribute(result);
      adjoint=result;
      return diagnostics;
    }


    template <int dim>
    void StokesAdjointSolver<dim>::assemble_for_diagnostics(const double pressure_scale)
    {
      AssertThrow(std::isfinite(pressure_scale) && pressure_scale > 0.0,
                  ExcMessage("Assembly-only Stokes diagnostics require a finite positive pressure scale."));
      AssertThrow(simulator.parameters.nonlinear_solver == Parameters<dim>::NonlinearSolver::no_Advection_no_Stokes,
                  ExcMessage("Assembly-only Stokes diagnostics require no Advection, no Stokes."));
      AssertThrow(!simulator.stokes_matrix_free && !simulator.parameters.use_direct_stokes_solver
                  && !simulator.parameters.include_melt_transport && !simulator.assemble_newton_stokes_system
                  && simulator.mesh_deformation == nullptr
                  && simulator.parameters.material_averaging == MaterialModel::MaterialAveraging::none
                  && !simulator.parameters.use_locally_conservative_discretization,
                  ExcMessage("Assembly-only Stokes diagnostics require a fixed mesh, unaveraged coefficients and assembled Picard blocks."));
      const auto dependence = this->get_material_model().get_model_dependence();
      const auto state_dependent = MaterialModel::NonlinearDependence::pressure | MaterialModel::NonlinearDependence::strain_rate;
      AssertThrow(dependence.viscosity != MaterialModel::NonlinearDependence::uninitialized
                  && dependence.density != MaterialModel::NonlinearDependence::uninitialized
                  && (dependence.viscosity & state_dependent) == 0
                  && (dependence.density & state_dependent) == 0,
                  ExcMessage("Assembly-only Stokes diagnostics require coefficients independent of Stokes pressure and strain rate."));
      StokesAssemblyOptions options;
      options.equal_order_stabilization = simulator.parameters.use_equal_order_interpolation_for_stokes;
      options.additional_stokes_rhs = simulator.parameters.enable_additional_stokes_rhs;
      options.prescribed_dilation = simulator.parameters.enable_prescribed_dilation;
      options.elasticity = simulator.parameters.enable_elasticity;
      const StokesCoefficientPullback<dim> capability_check(*simulator.assemblers, options,
                                                            standard_stokes_coefficient_derivatives<dim>());
      simulator.current_linearization_point = simulator.solution;
      // The no-solve scheme deliberately allocates no Stokes couplings.
      // Build the standard continuous-pressure Picard diagnostic pattern
      // explicitly, without temporarily changing the simulator's scheme.
      const auto &intro = this->introspection();
      Table<2,DoFTools::Coupling> coupling(intro.n_components,intro.n_components);
      coupling.fill(DoFTools::none);
      for (unsigned int c=0; c<dim; ++c)
        {
          for (unsigned int d=0; d<dim; ++d)
            coupling[intro.component_indices.velocities[c]][intro.component_indices.velocities[d]] = DoFTools::always;
          coupling[intro.component_indices.velocities[c]][intro.component_indices.pressure] = DoFTools::always;
          coupling[intro.component_indices.pressure][intro.component_indices.velocities[c]] = DoFTools::always;
        }
      LinearAlgebra::BlockDynamicSparsityPattern pattern(intro.index_sets.system_relevant_partitioning);
      DoFTools::make_sparsity_pattern(simulator.dof_handler,coupling,pattern,simulator.current_constraints,false,
                                      dealii::Utilities::MPI::this_mpi_process(this->get_mpi_communicator()));
      SparsityTools::distribute_sparsity_pattern(pattern,simulator.dof_handler.locally_owned_dofs(),
                                                 this->get_mpi_communicator(),intro.index_sets.system_relevant_set);
      simulator.system_matrix.reinit(intro.index_sets.system_partitioning,pattern,this->get_mpi_communicator());
      simulator.rebuild_sparsity_and_matrices = false;
      simulator.pressure_scaling = pressure_scale;
      simulator.rebuild_stokes_matrix = true;
      simulator.rebuild_stokes_preconditioner = true;
      simulator.assemble_stokes_system();
    }



    template <int dim>
    void StokesAdjointSolver<dim>::apply_primal_pressure_rhs_compatibility(LinearAlgebra::BlockVector &vector) const
    {
      const auto view = assembled_linearization();
      AssertThrow(vector.size() == view.right_hand_side.size()
                  && vector.n_blocks() == view.right_hand_side.n_blocks(),
                  ExcMessage("Primal Stokes compatibility diagnostic requires a full-system vector."));
      for (unsigned int block=0; block<vector.n_blocks(); ++block)
        AssertThrow(vector.block(block).size() == view.right_hand_side.block(block).size()
                    && vector.block(block).locally_owned_elements() == view.right_hand_side.block(block).locally_owned_elements(),
                    ExcMessage("Primal Stokes compatibility diagnostic requires matching block partitions."));
      if (view.pressure_rhs_compatibility)
        simulator.make_pressure_rhs_compatible(vector);
    }



    template <int dim>
    void
    StokesAdjointSolver<dim>::solve(
      const LinearAlgebra::BlockVector &right_hand_side,
      LinearAlgebra::BlockVector &adjoint_solution,
      const LinearAlgebra::BlockVector *initial_guess)
    {
      AssertThrow(!simulator.parameters.use_conservative_reference_density_discretization,
                  ExcMessage("The legacy symmetric adjoint solve is not a conservative transpose inverse. "
                             "Use the verified gauged diagnostic until distributed M2b is enabled."));
      // Under the supported incompressible formulation the linearized mixed
      // Stokes operator has the saddle-point form
      //
      //       [ A  B^T ] [u] = [f],
      //       [ B   0  ] [p]   [g],
      //
      // with symmetric viscous block A and matching divergence/gradient
      // blocks. Its discrete transpose is therefore the same constrained
      // operator. We can reuse Simulator::solve_stokes after replacing the
      // primal RHS by the objective seed and homogenizing all affine boundary
      // data. ScopedSimulatorState restores every overwritten solver field on
      // normal return and exception paths.
      ScopedSimulatorState<dim> simulator_state(simulator);
      const AffineConstraints<double> forward_constraints(simulator.current_constraints);
      const unsigned int velocity_block = this->introspection().block_indices.velocities;
      const unsigned int pressure_block = this->introspection().block_indices.pressure;

      // The exported adjoint vector is owned-only because it is accumulated
      // into kernels. The solver temporary is ghosted because pressure
      // normalization reads locally relevant pressure values.
      adjoint_solution.reinit(this->introspection().index_sets.system_partitioning,
                              this->get_mpi_communicator());
      adjoint_solution = 0.0;
      LinearAlgebra::BlockVector solver_solution(
        this->introspection().index_sets.system_partitioning,
        this->introspection().index_sets.system_relevant_partitioning,
        this->get_mpi_communicator());
      solver_solution = 0.0;

      BoundaryConditions<dim> boundary_conditions;
      // Adjoint perturbations satisfy homogeneous essential conditions. Keep
      // the component relations of the forward AffineConstraints (periodic,
      // hanging-node, and tangential free-slip couplings), but remove their
      // inhomogeneous values before zeroing constrained RHS entries.
      boundary_conditions.build_homogeneous_constraints(forward_constraints,
                                                        simulator.current_constraints);
      simulator.system_rhs = right_hand_side;
      simulator.current_constraints.set_zero(simulator.system_rhs);

      // Advected fields remain at the forward state, preserving eta(T,C) and
      // rho(T,C) at the primal linearization point. Only the Stokes trial
      // blocks are replaced by either the supplied warm-start adjoint guess
      // (e.g., from the previous reverse time step) or zero; changing T or C
      // here would solve a different transpose operator.
      if (initial_guess != nullptr
          && initial_guess->n_blocks() > std::max(velocity_block, pressure_block)
          && initial_guess->block(velocity_block).size()
          == simulator.current_linearization_point.block(velocity_block).size()
          && initial_guess->block(pressure_block).size()
          == simulator.current_linearization_point.block(pressure_block).size())
        {
          LinearAlgebra::BlockVector warm_guess(
            this->introspection().index_sets.system_partitioning,
            this->get_mpi_communicator());
          warm_guess.block(velocity_block) = initial_guess->block(velocity_block);
          warm_guess.block(pressure_block) = initial_guess->block(pressure_block);
          simulator.current_constraints.set_zero(warm_guess);
          simulator.current_linearization_point.block(velocity_block) =
            warm_guess.block(velocity_block);
          simulator.current_linearization_point.block(pressure_block) =
            warm_guess.block(pressure_block);
        }
      else
        {
          simulator.current_linearization_point.block(velocity_block) = 0.0;
          simulator.current_linearization_point.block(pressure_block) = 0.0;
        }
      simulator.solution.block(velocity_block) = 0.0;
      simulator.solution.block(pressure_block) = 0.0;

      // The adjoint pressure has its own gauge. A forward normalization offset
      // would otherwise contaminate a zero adjoint initial guess.
      simulator.last_pressure_normalization_adjustment = 0.0;

      // Honor an optional independent adjoint Stokes linear solver tolerance
      // (used by solver-tolerance trade-off studies) and restore the forward
      // tolerance on both normal return and exception paths.
      struct ScopedStokesTolerance
      {
        double &target;
        double saved;
        ScopedStokesTolerance(double &t, const double override_value)
          : target(t), saved(t)
        {
          if (override_value > 0.0)
            target = override_value;
        }
        ~ScopedStokesTolerance()
        {
          target = saved;
        }
      };
      const double adjoint_tolerance =
        simulator.get_adjoint_manager().adjoint_stokes_linear_solver_tolerance();
      ScopedStokesTolerance scoped_tolerance(
        simulator.parameters.linear_stokes_solver_tolerance,
        adjoint_tolerance);

      simulator.solve_stokes(solver_solution);

      // The Simulator solve uses a locally relevant vector because pressure
      // normalization and constraints inspect ghosts. Export only owned
      // entries: kernel assembly will create its own short-lived read view,
      // and retaining ghosts in a vector that is later accumulated is unsafe.
      for (unsigned int block = 0; block < adjoint_solution.n_blocks(); ++block)
        for (const auto index : adjoint_solution.block(block).locally_owned_elements())
          adjoint_solution.block(block)(index) = solver_solution.block(block)(index);
      adjoint_solution.compress(VectorOperation::insert);
    }
  }
}

namespace aspect
{
#define INSTANTIATE(dim) \
  template class Adjoint::StokesAdjointSolver<dim>;

  ASPECT_INSTANTIATE(INSTANTIATE)

#undef INSTANTIATE
}
