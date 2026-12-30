/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.

  ASPECT is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2, or (at your option)
  any later version.
*/

#include <aspect/adjoint/core/instantaneous_stokes_workflow.h>
#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/adjoint/operators/pressure_normalization.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/adjoint/objective/velocity_misfit.h>
#include <aspect/adjoint/objective/conservative_cbf_misfit.h>
#include <aspect/adjoint/operators/conservative_stokes_controls.h>
#include <aspect/adiabatic_conditions/function.h>
#include <aspect/geometry_model/box.h>
#include <aspect/geometry_model/spherical_shell.h>
#include <aspect/boundary_velocity/interface.h>
#include <aspect/simulator/solver/stokes_block.h>
#include <boost/signals2/connection.hpp>
#include <cmath>
#include <aspect/simulator.h>

#include <deal.II/base/table_handler.h>

#include <algorithm>
#include <iomanip>
#include <iterator>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    InstantaneousStokesWorkflow<dim>::InstantaneousStokesWorkflow(
      Simulator<dim> &simulator_object,
      Objective::Manager<dim> &objectives,bool serial,bool frozen,double fixed_scaling)
      :
      serial_native(serial),frozen_material(frozen),fixed_pressure_scaling(fixed_scaling),
      simulator(simulator_object),
      objective_manager(objectives)
    {
      this->initialize_simulator(simulator_object);
    }



    template<int dim> void InstantaneousStokesWorkflow<dim>::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");prm.enter_subsection("Instantaneous Stokes");
      prm.declare_entry("Backend","existing",Patterns::Selection("existing|serial native conservative"),
                        "Existing workflows remain default. Explicit serial native conservative selects the bounded frozen-coefficient shell material-control workflow.");
      prm.declare_entry("Pressure scaling","1",Patterns::Double(0),"Fixed positive pressure scaling for serial native conservative and the closed reference profile visco plastic solve.");
      prm.declare_entry("Frozen material state dependencies","false",Patterns::Bool(),
                        "Explicitly acknowledge fixed mesh, instantaneous frozen material dependencies for serial native conservative. No nonlinear or time-dependent adjoint is enabled.");
      prm.leave_subsection();prm.leave_subsection();
    }
    template<int dim> std::tuple<bool,bool,double> InstantaneousStokesWorkflow<dim>::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");prm.enter_subsection("Instantaneous Stokes");
      const bool serial=prm.get("Backend")=="serial native conservative",frozen=prm.get_bool("Frozen material state dependencies");
      const double scaling=prm.get_double("Pressure scaling");
      prm.leave_subsection();prm.leave_subsection();
      AssertThrow(std::isfinite(scaling) && scaling>0,ExcMessage("Native pressure scaling must be positive and finite."));
      AssertThrow(!serial || frozen,ExcMessage("Serial native conservative requires explicit Frozen material state dependencies = true."));
      return {serial,frozen,scaling};
    }

    template<int dim>
    PreparedConservativeAdjointResult InstantaneousStokesWorkflow<dim>::evaluate_prepared_conservative_state(
      Simulator<dim> &simulator,
      const InstantaneousStokesStateCapture<dim> &capture,
      const LinearAlgebra::BlockVector &physical_seed,
      const std::vector<ConservativeCBFResult<dim>> &paths,
      const bool weighted)
    {
      AssertThrow(&capture.get_simulator()==&simulator,
                  ExcMessage("Prepared adjoint capture belongs to another simulator."));
      const auto &pre=capture.before_normalization();
      const auto &initial=capture.initial_denormalized();
      StokesAdjointSolver<dim> solver(simulator);
      const auto view=solver.assembled_linearization();
      AssertThrow(view.pressure_scaling==capture.pressure_scaling(),
                  ExcMessage("Prepared adjoint pressure scaling changed since capture."));
      PressureNormalization<dim> normalization(simulator);
      auto current=pre;current=capture.get_solution();
      auto replay=normalization.forward(pre);replay-=current;
      PreparedConservativeAdjointResult result;
      result.accepted_snapshots=capture.accepted_snapshots();
      result.normalization_replay_error=replay.l2_norm();
      AssertThrow(result.normalization_replay_error<=128*std::numeric_limits<double>::epsilon()*(1+current.l2_norm()),
                  ExcMessage("Prepared adjoint state no longer matches native normalization of its capture."));
      auto rhs=normalization.vjp(physical_seed);
      for(const auto &line:view.constraints.get_lines())
        AssertThrow(line.entries.empty() && line.inhomogeneity==0,
                    ExcMessage("Prepared serial adjoint requires homogeneous Dirichlet constraints."));
      view.constraints.set_zero(rhs);rhs.block(1)*=view.pressure_scaling;
      auto mean=solver.pressure_mean_functional();double mass_sum=1;
      if(weighted)
        {
          auto one=mean;one=0;one.block(1)=1;mean=0;
          capture.get_system_preconditioner_matrix().block(1,1).vmult(mean.block(1),one.block(1));
          mass_sum=mean.block(1)*one.block(1);
          AssertThrow(std::isfinite(mass_sum) && mass_sum>0,
                      ExcMessage("Prepared weighted representative needs a positive pressure-mass pairing."));
          mean/=mass_sum;
        }
      result.algebraic_seed=rhs;
      result.transpose=solver.solve_serial_conservative_transpose(rhs,mean,result.solution);
      ConservativeCBFControls<dim> controls(simulator);
      result.gradients=controls.evaluate(result.solution,paths);
      result.representative.additive_viscosity.reinit(capture.get_triangulation().n_active_cells());
      result.representative.log_viscosity.reinit(capture.get_triangulation().n_active_cells());
      if(weighted)
        {
          auto delta=pre;delta-=initial;
          result.representative_defect=mean*delta/view.pressure_scaling;
          result.representative=controls.weighted_representative_viscosity_vjp(delta,mass_sum,result.transpose.gauge_multiplier);
          result.gradients.additive_viscosity_dual+=result.representative.additive_viscosity;
          result.gradients.log_viscosity_dual+=result.representative.log_viscosity;
        }
      const auto residual=[&](const LinearAlgebra::BlockVector &physical)
      {
        auto full=physical;full.block(1)/=view.pressure_scaling;view.constraints.set_zero(full);
        LinearAlgebra::BlockVector x(view.partitioning,capture.get_mpi_communicator()),r(view.partitioning,capture.get_mpi_communicator());
        x.block(0)=full.block(0);x.block(1)=full.block(1);
        aspect::internal::StokesBlock(view.matrix).vmult(r,x);
        for(unsigned int b=0;b<2;++b)r.block(b)-=view.right_hand_side.block(b);
        return r.l2_norm();
      };
      result.primal_before_true=residual(pre);result.primal_after_true=residual(current);
      result.primal_estimated=capture.estimated_residual();result.primal_tolerance=capture.requested_tolerance();
      return result;
    }


    template <int dim>
    void
    InstantaneousStokesWorkflow<dim>::validate_setup() const
    {
      if(serial_native)
        {
          const auto &p=this->get_parameters();const auto &intro=this->introspection();
          AssertThrow(frozen_material && dim==3 && Utilities::MPI::n_mpi_processes(this->get_mpi_communicator())==1
                      && p.use_conservative_reference_density_discretization
                      && p.nonlinear_solver==Parameters<dim>::NonlinearSolver::no_Advection_adjoint_Stokes
                      && typeid(this->get_geometry_model())==typeid(GeometryModel::SphericalShell<dim>)
                      && typeid(this->get_adiabatic_conditions())==typeid(AdiabaticConditions::Function<dim>)
                      && !p.mesh_deformation_enabled && !p.use_bfbt && !p.include_melt_transport
                      && !p.use_locally_conservative_discretization && !p.use_equal_order_interpolation_for_stokes
                      && !p.enable_elasticity && !p.enable_additional_stokes_rhs && !p.enable_prescribed_dilation
                      && p.material_averaging==MaterialModel::MaterialAveraging::none
                      && intro.block_indices.velocities==0 && intro.block_indices.pressure==1
                      && this->get_fe().base_element(intro.base_elements.velocities).degree==2
                      && this->get_fe().base_element(intro.base_elements.pressure).degree==1
                      && this->get_timestep_number()==0,
                      ExcMessage("Serial native conservative admits only the instantaneous serial native 3D Q2/Q1 shell, independent Function reference profile, assembled unaveraged frozen coefficients and standard pressure mass."));
          const auto top=this->get_geometry_model().translate_symbolic_boundary_name_to_id("top"),bottom=this->get_geometry_model().translate_symbolic_boundary_name_to_id("bottom");
          const std::set<types::boundary_id> closed={top,bottom};
          AssertThrow(this->get_geometry_model().get_periodic_boundary_pairs().empty()
                      && this->get_geometry_model().get_used_boundary_indicators()==closed
                      && this->get_boundary_velocity_manager().get_zero_boundary_velocity_indicators()==closed,
                      ExcMessage("Serial native conservative requires closed impermeable no-slip top/bottom boundaries."));
          const auto dependence=this->get_material_model().get_model_dependence();
          const auto state=MaterialModel::NonlinearDependence::pressure|MaterialModel::NonlinearDependence::strain_rate;
          AssertThrow(dependence.viscosity!=MaterialModel::NonlinearDependence::uninitialized
                      && dependence.density!=MaterialModel::NonlinearDependence::uninitialized
                      && (dependence.viscosity & state)==0 && (dependence.density & state)==0,
                      ExcMessage("Serial native conservative rejects Stokes-state-dependent viscosity/density laws."));
          AssertThrow(!objective_manager.get_active_plugins().empty(),ExcMessage("Native conservative needs selected objectives."));
          for(const auto &objective:objective_manager.get_active_plugins())
            AssertThrow(dynamic_cast<const Objective::NativeConservativeInterface<dim>*>(objective.get())!=nullptr,
                        ExcMessage("Selected objective lacks native conservative physical-seed capability."));
          return;
        }
      using MassConservation =
        typename Parameters<dim>::Formulation::MassConservation;
      const std::vector<std::string> &objective_names =
        objective_manager.get_active_plugin_names();
      const bool uses_dynamic_topography =
        std::find(objective_names.begin(), objective_names.end(),
                  "dynamic topography") != objective_names.end()
        || std::find(objective_names.begin(),objective_names.end(),"conservative CBF misfit")!=objective_names.end();

      if (uses_dynamic_topography)
        AssertThrow(
          this->get_postprocess_manager().template has_matching_active_plugin<
          Postprocess::DynamicTopography<dim>>(),
          ExcMessage("The dynamic topography adjoint objective requires the "
                     "dynamic topography postprocessor."));

      if (this->get_parameters().use_conservative_reference_density_discretization)
        {
          const bool velocity=objective_names.size()==1 && objective_names.front()=="velocity misfit"
                              && typeid(*objective_manager.get_active_plugins().front())==typeid(VelocityMisfit<dim>);
          const bool cbf=objective_names.size()==1 && objective_names.front()=="conservative CBF misfit"
                         && typeid(*objective_manager.get_active_plugins().front())==typeid(ConservativeCBFMisfit<dim>);
          AssertThrow(velocity || cbf,ExcMessage("Conservative adjoint admits only the native velocity misfit objective or conservative CBF misfit."));
          AssertThrow(typeid(this->get_geometry_model())==typeid(GeometryModel::Box<dim>)
                      && this->get_geometry_model().get_periodic_boundary_pairs().empty()
                      && typeid(this->get_adiabatic_conditions())==typeid(AdiabaticConditions::Function<dim>)
                      && this->get_fe().base_element(this->introspection().base_elements.velocities).degree==2
                      && this->get_fe().base_element(this->introspection().base_elements.pressure).degree==1,
                      ExcMessage("Conservative M3a is restricted to nonperiodic Q2/Q1 boxes with an independent function reference profile."));
          unsigned int minimum=std::numeric_limits<unsigned int>::max(),maximum=0;
          for (const auto &cell : this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                minimum=std::min(minimum,static_cast<unsigned int>(cell->level()));
                maximum=std::max(maximum,static_cast<unsigned int>(cell->level()));
              }
          AssertThrow(Utilities::MPI::min(minimum,this->get_mpi_communicator())>=1
                      && Utilities::MPI::min(minimum,this->get_mpi_communicator())==Utilities::MPI::max(maximum,this->get_mpi_communicator()),
                      ExcMessage("Conservative M3a requires at least one uniform refinement; single-cell and hanging/adaptive meshes are not yet accepted."));
          AssertThrow(this->get_parameters().pressure_normalization=="surface" || this->get_parameters().pressure_normalization=="volume",
                      ExcMessage("Conservative M3a requires a validated surface or volume gauge."));
          return;
        }
      AssertThrow(std::find(objective_names.begin(),objective_names.end(),"conservative CBF misfit")==objective_names.end(),
                  ExcMessage("The conservative CBF objective requires conservative reference-density discretization."));
      AssertThrow(std::find(objective_names.begin(),objective_names.end(),"velocity misfit")==objective_names.end(),
                  ExcMessage("The positive-seed velocity objective currently requires the conservative M3a workflow."));

      AssertThrow(this->get_parameters().formulation_mass_conservation
                  == MassConservation::incompressible,
                  ExcMessage("The instantaneous Stokes adjoint currently supports "
                             "only incompressible mass conservation."));
      AssertThrow(!this->get_material_model().is_compressible(),
                  ExcMessage("The instantaneous Stokes adjoint currently supports "
                             "only incompressible material models."));
    }



    template <int dim>
    void
    InstantaneousStokesWorkflow<dim>::prepare_required_forward_postprocessors()
    {
      // Objectives declare data dependencies rather than invoking
      // postprocessors themselves. Execute the union once so dynamic
      // topography, boundary density, and geoid caches all correspond to the
      // same freshly accepted Stokes solution.
      const std::set<std::string> required =
        objective_manager.required_forward_postprocessors();
      if (required.empty())
        return;

      TableHandler temporary_statistics;
      simulator.postprocess_manager.execute_selected_postprocessors(required,
                                                                    temporary_statistics);
    }



    template<int dim> void InstantaneousStokesWorkflow<dim>::run_native(
      std::vector<std::unique_ptr<ObjectiveResult>> &objectives,
      std::vector<std::unique_ptr<AdjointState>> &adjoints,KernelRepository<dim> &kernels,
      std::map<std::string,std::shared_ptr<PreparedConservativeAdjointResult>> &outputs)
    {
      outputs.clear();objectives.clear();adjoints.clear();kernels=KernelRepository<dim>();
      InstantaneousStokesStateCapture<dim> capture(simulator);
      LinearAlgebra::BlockVector initial(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());
      initial=simulator.current_linearization_point;
      // Match the native initial guess in solve_stokes(), without assuming a
      // zero adiabatic pressure or substituting the surface-pressure target.
      simulator.denormalize_pressure(simulator.last_pressure_normalization_adjustment,initial);
      capture.arm(initial);
      boost::signals2::scoped_connection scaling_observer=this->get_signals().modify_pressure_scaling.connect(
        [this](double,double,double){return fixed_pressure_scaling;});
      simulator.assemble_and_solve_stokes();
      scaling_observer.disconnect();
      AssertThrow(capture.ready(),ExcMessage("Native conservative forward solve was not accepted."));
      prepare_required_forward_postprocessors();
      const auto evaluations=objective_manager.evaluate_native_conservative_objectives();
      std::vector<std::unique_ptr<ObjectiveResult>> accepted_objectives;
      std::vector<std::unique_ptr<AdjointState>> accepted_adjoints;
      std::map<std::string,std::shared_ptr<PreparedConservativeAdjointResult>> accepted_outputs;
      KernelRepository<dim> accepted_kernels;bool first=true;
      for(const auto &evaluation:evaluations)
        {
          auto prepared=std::make_shared<PreparedConservativeAdjointResult>(evaluate_prepared_conservative_state(
            simulator,capture,evaluation.seed.physical_state,evaluation.seed.direct_paths,true));
          auto objective=std::make_unique<ObjectiveResult>();objective->objective_name=evaluation.objective_name;
          objective->value=evaluation.value;objective->right_hand_side=prepared->algebraic_seed;
          auto adjoint=std::make_unique<AdjointState>();adjoint->objective_name=evaluation.objective_name;adjoint->solution=prepared->solution;
          if(first){accepted_kernels.set_cell_volumes(prepared->gradients.volumes);first=false;}
          auto riesz=prepared->gradients.additive_viscosity_dual;
          for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
            {const auto e=cell->active_cell_index();AssertThrow(prepared->gradients.volumes[e]>0,ExcMessage("Zero native P0 control volume."));riesz[e]/=prepared->gradients.volumes[e];}
          accepted_kernels.add_contribution({evaluation.objective_name,"native conservative total P0 viscosity",PhysicalProperty::viscosity},riesz);
          accepted_objectives.push_back(std::move(objective));accepted_adjoints.push_back(std::move(adjoint));
          accepted_outputs.emplace(evaluation.objective_name,std::move(prepared));
        }
      objectives=std::move(accepted_objectives);adjoints=std::move(accepted_adjoints);outputs=std::move(accepted_outputs);kernels=std::move(accepted_kernels);
      // All direct paths were already sampled into typed controls. Do not call
      // legacy add_direct_kernel_contributions() and double-count them or
      // reinterpret the CG1 density covector as a P0 kernel.
    }

    template <int dim>
    void
    InstantaneousStokesWorkflow<dim>::run(
      std::vector<std::unique_ptr<ObjectiveResult>> &objective_results,
      std::vector<std::unique_ptr<AdjointState>> &adjoint_states,
      KernelRepository<dim> &kernels,
      std::map<std::string,std::shared_ptr<PreparedConservativeAdjointResult>> *native_results,
      const bool forward_only)
    {
      validate_setup();
      if(serial_native)
        {
          AssertThrow(native_results!=nullptr,ExcMessage("Native workflow requires its typed result repository."));
          run_native(objective_results,adjoint_states,kernels,*native_results);return;
        }

      // The steady computation graph is
      //
      //   parameters -> Stokes state -> required postprocessors -> J,
      //
      // and its reverse is
      //
      //   J -> objective RHS -> Stokes transpose -> volume kernels,
      //                         \-> direct postprocessor kernels.
      //
      // Every derivative below is evaluated at this newly assembled forward
      // Stokes state. Required postprocessors run before objective evaluation
      // so their cached boundary fields refer to the same state.
      const bool conservative=this->get_parameters().use_conservative_reference_density_discretization;
      double primal_tolerance=0,primal_estimate=0;
      bool primal_success=false;
      boost::signals2::scoped_connection primal_observer;
      if (conservative)
        primal_observer=this->get_signals().post_stokes_solver.connect(
                          [&](const SimulatorAccess<dim> &,const unsigned int,const unsigned int,const SolverControl &cheap,const SolverControl &expensive)
        {
          const auto &accepted=expensive.last_check()==SolverControl::success ? expensive : cheap;
          primal_success=accepted.last_check()==SolverControl::success;
          primal_tolerance=accepted.tolerance();
          primal_estimate=accepted.last_value();
        });
      {
        TimerOutput::Scope timer(this->get_computing_timer(),
                                 "Adjoint instantaneous: forward Stokes state");
        simulator.assemble_and_solve_stokes();
      }
      primal_observer.disconnect();
      if (conservative)
        {
          StokesAdjointSolver<dim> certificate_solver(simulator);
          const auto view=certificate_solver.assembled_linearization();
          LinearAlgebra::BlockVector full(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());
          full=this->get_solution();
          full.block(1)/=view.pressure_scaling;
          view.constraints.set_zero(full);
          LinearAlgebra::BlockVector state(view.partitioning,this->get_mpi_communicator()),residual(view.partitioning,this->get_mpi_communicator());
          state.block(0)=full.block(0);
          state.block(1)=full.block(1);
          aspect::internal::StokesBlock K(view.matrix);
          K.vmult(residual,state);
          for (unsigned int b=0; b<2; ++b)residual.block(b)-=view.right_hand_side.block(b);
          const double actual=residual.l2_norm();
          this->get_pcout()<<"Conservative M3a primal certificate: estimated="<<primal_estimate<<" true="<<actual<<" tolerance="<<primal_tolerance<<std::endl;
          AssertThrow(primal_success && std::isfinite(actual) && actual<=1.05*primal_tolerance,
                      ExcMessage("Conservative M3a rejected the post-normalization forward state: true residual exceeds its actual requested tolerance."));
        }
      {
        TimerOutput::Scope timer(this->get_computing_timer(),
                                 "Adjoint instantaneous: required forward postprocessors");
        prepare_required_forward_postprocessors();
      }
      objective_manager.begin_instantaneous_evaluation();
      try
        {
          {
            TimerOutput::Scope timer(this->get_computing_timer(),
                                     "Adjoint instantaneous: forward objective");
            objective_results = objective_manager.evaluate_instantaneous_objectives();
          }
          AssertThrow(!objective_results.empty(),
                      ExcMessage("No instantaneous adjoint objective is active."));
          for (const auto &objective_result : objective_results)
            this->get_pcout() << "ASPECT_INSTANTANEOUS_OBJECTIVE name="
                              << objective_result->objective_name
                              << " value=" << std::setprecision(17)
                              << objective_result->value << std::endl;

          simulator.get_adjoint_manager().report_benchmark_memory("post_forward");

          adjoint_states.clear();
          if (forward_only)
            {
              kernels = KernelRepository<dim>();
              objective_manager.end_instantaneous_evaluation();
              return;
            }

          {
            TimerOutput::Scope timer(this->get_computing_timer(),
                                     "Adjoint instantaneous: objective derivative RHS");
            objective_manager.assemble_instantaneous_right_hand_sides(objective_results);
          }
          const auto &objectives = objective_manager.get_active_plugins();
          const auto &objective_names = objective_manager.get_active_plugin_names();
          AssertThrow(objectives.size() == objective_names.size(), ExcInternalError());
          StokesAdjointSolver<dim> stokes_solver(simulator);

          for (const auto &objective_result : objective_results)
            {
              // Match the result to the capability-bearing plugin by its stable
              // registered name. Each objective owns a distinct RHS and adjoint
              // state so kernels remain attributable when several functionals are
              // active in one run.
              const auto name = std::find(objective_names.begin(),
                                          objective_names.end(),
                                          objective_result->objective_name);
              AssertThrow(name != objective_names.end(), ExcInternalError());
              const auto objective = std::next(objectives.begin(),
                                               std::distance(objective_names.begin(), name));
              const auto *instantaneous =
                dynamic_cast<const Objective::InstantaneousInterface<dim> *>(
                  objective->get());
              AssertThrow(instantaneous != nullptr, ExcInternalError());

              auto adjoint_state = std::make_unique<AdjointState>();
              adjoint_state->objective_name = objective_result->objective_name;
              if (instantaneous->requires_physical_stokes_adjoint())
                {
                  TimerOutput::Scope timer(this->get_computing_timer(),
                                           "Adjoint instantaneous: physical Stokes adjoint");
                  if (conservative)
                    {
                      const auto report=stokes_solver.solve_conservative_transpose(objective_result->right_hand_side,
                                                                                   stokes_solver.pressure_mean_functional(),adjoint_state->solution,1e-12);
                      if(objective_result->objective_name=="conservative CBF misfit")
                        AssertThrow(std::abs(report.gauge_multiplier)<1e-10*std::max(1.0,objective_result->right_hand_side.l2_norm()),
                                    ExcMessage("Conservative CBF gauged transpose failed constant-pressure seed compatibility."));
                      this->get_pcout()<<"Conservative M3a transpose certificate: estimated="<<report.estimated_residual<<" true="<<report.true_residual
                                       <<" tolerance="<<report.requested_tolerance<<" multiplier="<<report.gauge_multiplier<<std::endl;
                    }
                  else
                    stokes_solver.solve(objective_result->right_hand_side, adjoint_state->solution);
                }
              else
                {
                  // A purely explicit functional still participates in the same
                  // result/kernel pipeline. Its implicit-state derivative is
                  // exactly zero, represented by a correctly partitioned vector;
                  // direct kernels are added after the loop.
                  adjoint_state->solution.reinit(
                    this->introspection().index_sets.system_partitioning,
                    this->get_mpi_communicator());
                  adjoint_state->solution = 0.0;
                }
              if (const auto *cbf=dynamic_cast<const ConservativeCBFMisfit<dim>*>(objective->get()))
                cbf->finalize_controls(adjoint_state->solution);
              adjoint_states.push_back(std::move(adjoint_state));
            }

          KernelCalculator<dim> kernel_calculator(simulator);
          // KernelCalculator contracts the physical adjoint with derivatives of
          // the Stokes residual. Objective-specific explicit paths (for example
          // density in a harmonic observation or CBF denominator) are additive
          // and are appended by the objective manager afterward.
          {
            TimerOutput::Scope timer(this->get_computing_timer(),
                                     "Adjoint instantaneous: implicit kernel");
            if (conservative && objective_names.size()==1 && objective_names.front()=="conservative CBF misfit")
              {
                const auto &cbf=objective_manager.template get_matching_active_plugin<ConservativeCBFMisfit<dim>>();
                const auto &gradient=cbf.gradients();
                auto eta_riesz=gradient.additive_viscosity_dual;
                for (const auto &cell:this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned())
                    {
                      const auto e=cell->active_cell_index();
                      AssertThrow(gradient.volumes[e]>0,ExcMessage("Zero P0 viscosity control volume."));
                      eta_riesz[e]/=gradient.volumes[e];
                    }
                kernels=KernelRepository<dim>();
                kernels.set_cell_volumes(gradient.volumes);
                kernels.add_contribution({objective_names.front(),"conservative CBF total P0 viscosity",PhysicalProperty::viscosity},eta_riesz);
                // CG1 density is exposed through its typed dual/Riesz API. It is not
                // a cell field and must not enter the P0 KernelRepository as rho.
              }
            else
              kernels = kernel_calculator.calculate(objective_results, adjoint_states);
          }
          {
            TimerOutput::Scope timer(this->get_computing_timer(),
                                     "Adjoint instantaneous: direct objective kernels");
            objective_manager.add_direct_kernel_contributions(kernels);
          }
          // Scalar viscosity-control covectors are deliberately emitted with
          // their physical-path names. This makes a five-control gradient
          // auditable before an optimizer is permitted to consume it.
          for (const auto &entry : kernels.viscosity_control_gradients())
            {
              this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_GRADIENT objective="
                                << entry.first.first << " path=" << entry.first.second
                                << " values=";
              for (unsigned int i = 0; i < entry.second.size(); ++i)
                this->get_pcout() << (i == 0 ? "" : ",") << entry.second[i];
              this->get_pcout() << std::endl;
            }
          for (const auto &objective_result : objective_results)
            {
              const std::vector<double> total_gradient =
                kernels.total_viscosity_control_gradient(objective_result->objective_name);
              if (!total_gradient.empty())
                {
                  this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_GRADIENT_TOTAL objective="
                                    << objective_result->objective_name << " values=";
                  for (unsigned int i = 0; i < total_gradient.size(); ++i)
                    this->get_pcout() << (i == 0 ? "" : ",") << total_gradient[i];
                  this->get_pcout() << std::endl;
                }
            }
        }
      catch (...)
        {
          objective_manager.end_instantaneous_evaluation();
          throw;
        }
      objective_manager.end_instantaneous_evaluation();
      simulator.get_adjoint_manager().report_benchmark_memory("post_reverse");
    }
  }
}

namespace aspect
{
#define INSTANTIATE(dim) \
  template class Adjoint::InstantaneousStokesWorkflow<dim>;

  ASPECT_INSTANTIATE(INSTANTIATE)

#undef INSTANTIATE
}
