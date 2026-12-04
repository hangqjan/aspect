/*
  Copyright (C) 2026 by the authors of the ASPECT code.

  This file is part of ASPECT.

  ASPECT is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2, or (at your option)
  any later version.
*/

#include <aspect/adjoint/core/simulator_state.h>
#include <aspect/simulator.h>
#include <cmath>

namespace aspect
{
  namespace Adjoint
  {
    template<int dim>
    InstantaneousStokesStateCapture<dim>::InstantaneousStokesStateCapture(Simulator<dim> &simulator)
    {
      this->initialize_simulator(simulator);
      observer=this->get_signals().post_stokes_solver.connect(
        [this](const SimulatorAccess<dim> &,unsigned int,unsigned int,const SolverControl &cheap,const SolverControl &expensive)
        {
          if(!armed)return;
          armed=false;captured=false;
          const auto &control=expensive.last_check()==SolverControl::success ? expensive:cheap;
          if(control.last_check()!=SolverControl::success)return;
          estimate=control.last_value();tolerance=control.tolerance();scaling=this->get_pressure_scaling();
          AssertThrow(std::isfinite(estimate) && std::isfinite(tolerance) && tolerance>=0
                      && std::isfinite(scaling) && scaling>0,
                      ExcMessage("Accepted instantaneous Stokes signal has invalid diagnostics."));
          // Initialization can precede assignment of the first timestep and
          // nonlinear-iteration counters. Bind validity to the accepted solve,
          // not to those pre-loop sentinel values at arm().
          time=this->get_time();timestep=this->get_timestep_number();nonlinear_iteration=this->get_nonlinear_iteration();
          accepted=this->get_solution();captured=true;++snapshots;
        });
    }

    template<int dim>
    void InstantaneousStokesStateCapture<dim>::arm(const Vector &state)
    {
      const auto &partition=this->introspection().index_sets.system_partitioning;
      bool valid=state.n_blocks()==partition.size();
      if(valid)for(unsigned int b=0;b<partition.size();++b)
        {
          valid=valid && !state.block(b).has_ghost_elements() && state.block(b).locally_owned_elements()==partition[b];
          for(const auto i:state.block(b).locally_owned_elements())valid=valid && std::isfinite(state.block(b)[i]);
        }
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(valid),this->get_mpi_communicator())==1,
                  ExcMessage("Initial Stokes capture requires a finite owned full-system physical vector."));
      captured=false;armed=false;
      initial=state;accepted.reinit(partition,this->get_mpi_communicator());
      time=this->get_time();timestep=this->get_timestep_number();nonlinear_iteration=this->get_nonlinear_iteration();
      mode=this->get_parameters().pressure_normalization;target=this->get_parameters().surface_pressure;
      armed=true;
    }
    template<int dim> void InstantaneousStokesStateCapture<dim>::disarm(){armed=false;captured=false;}
    template<int dim> bool InstantaneousStokesStateCapture<dim>::ready() const{return captured;}
    template<int dim> unsigned int InstantaneousStokesStateCapture<dim>::accepted_snapshots() const{return snapshots;}
    template<int dim> void InstantaneousStokesStateCapture<dim>::validate_ready() const
    {
      bool valid=captured && initial.size()==this->get_dof_handler().n_dofs()
                 && this->get_time()==time && this->get_timestep_number()==timestep
                 && this->get_nonlinear_iteration()==nonlinear_iteration
                 && this->get_parameters().pressure_normalization==mode
                 && this->get_parameters().surface_pressure==target;
      const auto &partition=this->introspection().index_sets.system_partitioning;
      valid=valid && accepted.n_blocks()==partition.size();
      if(valid)for(unsigned int b=0;b<partition.size();++b)
        valid=valid && accepted.block(b).locally_owned_elements()==partition[b];
      AssertThrow(valid,ExcMessage("Instantaneous Stokes capture is missing, unsuccessful or stale; re-arm before the next primal solve."));
    }
    template<int dim> const typename InstantaneousStokesStateCapture<dim>::Vector &InstantaneousStokesStateCapture<dim>::initial_denormalized() const{validate_ready();return initial;}
    template<int dim> const typename InstantaneousStokesStateCapture<dim>::Vector &InstantaneousStokesStateCapture<dim>::before_normalization() const{validate_ready();return accepted;}
    template<int dim> double InstantaneousStokesStateCapture<dim>::estimated_residual() const{validate_ready();return estimate;}
    template<int dim> double InstantaneousStokesStateCapture<dim>::requested_tolerance() const{validate_ready();return tolerance;}
    template<int dim> double InstantaneousStokesStateCapture<dim>::pressure_scaling() const{validate_ready();return scaling;}

    template <int dim>
    ScopedSimulatorState<dim>::ScopedSimulatorState(Simulator<dim> &simulator_object)
      :
      simulator(simulator_object),
      solution(simulator.solution),
      old_solution(simulator.old_solution),
      old_old_solution(simulator.old_old_solution),
      current_linearization_point(simulator.current_linearization_point),
      system_rhs(simulator.system_rhs),
      current_constraints(simulator.current_constraints),
      time(simulator.time),
      time_step(simulator.time_step),
      old_time_step(simulator.old_time_step),
      pressure_normalization_adjustment(simulator.last_pressure_normalization_adjustment),
      pressure_scaling(simulator.pressure_scaling),
      timestep_number(simulator.timestep_number),
      nonlinear_iteration(simulator.nonlinear_iteration),
      nonlinear_solver_failures(simulator.nonlinear_solver_failures),
      linear_solver_failures(simulator.linear_solver_failures),
      rebuild_sparsity_and_matrices(simulator.rebuild_sparsity_and_matrices),
      rebuild_stokes_matrix(simulator.rebuild_stokes_matrix),
      rebuild_stokes_preconditioner(simulator.rebuild_stokes_preconditioner),
      active(true)
    {}



    template <int dim>
    void
    ScopedSimulatorState<dim>::restore()
    {
      if (!active)
        return;

      // Restore vectors before scalar time information and constraints. This
      // mirrors the order in which replay code installs a state and ensures
      // that any subsequent constraint rebuild observes the original fields.
      simulator.solution = solution;
      simulator.old_solution = old_solution;
      simulator.old_old_solution = old_old_solution;
      simulator.current_linearization_point = current_linearization_point;
      simulator.system_rhs = system_rhs;
      simulator.current_constraints.copy_from(current_constraints);
      simulator.time = time;
      simulator.time_step = time_step;
      simulator.old_time_step = old_time_step;
      simulator.last_pressure_normalization_adjustment = pressure_normalization_adjustment;
      simulator.pressure_scaling = pressure_scaling;
      simulator.timestep_number = timestep_number;
      simulator.nonlinear_iteration = nonlinear_iteration;
      simulator.nonlinear_solver_failures = nonlinear_solver_failures;
      simulator.linear_solver_failures = linear_solver_failures;
      simulator.rebuild_sparsity_and_matrices = rebuild_sparsity_and_matrices;
      simulator.rebuild_stokes_matrix = rebuild_stokes_matrix;
      simulator.rebuild_stokes_preconditioner = rebuild_stokes_preconditioner;
      active = false;
    }



    template <int dim>
    void
    ScopedSimulatorState<dim>::release()
    {
      active = false;
    }



    template <int dim>
    ScopedSimulatorState<dim>::~ScopedSimulatorState() noexcept
    {
      if (active)
        try
          {
            restore();
          }
        catch (...)
          {
            // Destructors must not throw while another exception is already
            // leaving an adjoint assembly. A failed restoration is a fatal
            // invariant violation and is reported without a second throw.
            AssertNothrow(false,
            ExcMessage("Restoring temporary adjoint Simulator state failed."));
          }
    }
  }
}

namespace aspect
{
#define INSTANTIATE(dim) \
  template class Adjoint::ScopedSimulatorState<dim>; \
  template class Adjoint::InstantaneousStokesStateCapture<dim>;
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}
