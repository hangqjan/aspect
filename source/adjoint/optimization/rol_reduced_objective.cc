/*
  Copyright (C) 2026 by the authors of the ASPECT code.

  This file is part of ASPECT.
*/

#include <aspect/adjoint/optimization/rol_reduced_objective.h>
#include <aspect/adjoint/core/manager.h>

#include <deal.II/base/utilities.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <string>
#include <utility>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    ROLReducedObjective<dim>::ROLReducedObjective(
      Manager<dim> &manager,
      const LinearAlgebra::Vector *lower_bound,
      const LinearAlgebra::Vector *upper_bound,
      const double objective_normalization,
      const double initial_temperature_regularization,
      const double regularization_temperature_scale,
      const double regularization_length_scale,
      const double l2_gradient_scale,
      AcceptedControlWriter accepted_control_writer,
      const InitialTemperatureControl<dim> *initial_temperature_control_space)
      : manager(manager)
      , lower_bound(lower_bound)
      , upper_bound(upper_bound)
      , objective_normalization(objective_normalization)
      , initial_temperature_regularization(initial_temperature_regularization)
      , regularization_temperature_scale(regularization_temperature_scale)
      , regularization_length_scale(regularization_length_scale)
      , l2_gradient_scale(l2_gradient_scale)
      , accepted_control_writer(std::move(accepted_control_writer))
      , initial_temperature_control_space(initial_temperature_control_space)
      , cached_objective(0.0)
      , cached_value_is_valid(false)
      , cached_gradient_is_valid(false)
      , forward_trajectory_is_live(false)
      , current_generation_id(0)
      , next_generation_id(0)
      , accepted_objective(0.0)
      , accepted_value_is_valid(false)
      , accepted_gradient_is_valid(false)
      , accepted_generation_id(0)
      , n_cache_hits(0)
      , n_cache_misses(0)
      , n_value_calls(0)
      , n_gradient_calls(0)
      , n_forward_evaluations(0)
      , n_reverse_evaluations(0)
    {
      AssertThrow(objective_normalization > 0.0,
                  ExcMessage("The reduced objective normalization must be positive."));
      AssertThrow(initial_temperature_regularization >= 0.0,
                  ExcMessage("The initial-temperature regularization must be non-negative."));
      AssertThrow(regularization_temperature_scale > 0.0,
                  ExcMessage("The initial-temperature regularization temperature scale must be positive."));
      AssertThrow(regularization_length_scale >= 0.0,
                  ExcMessage("The initial-temperature regularization length scale must be non-negative."));
      AssertThrow(l2_gradient_scale > 0.0,
                  ExcMessage("The ROL L2 gradient scale must be positive."));
      AssertThrow(initial_temperature_regularization == 0.0
                  || initial_temperature_control_space != nullptr,
                  ExcMessage("Initial-temperature regularization requires a prepared control space."));
    }



    template <int dim>
    void
    ROLReducedObjective<dim>::report_trial_state(const ROLReducedL2Vector &control,
                                                  const char *event) const
    {
      double step_norm = 0.0;
      if (accepted_control != nullptr)
        {
          ROLReducedL2Vector step(control.get_vector(),
                                  control.mass_matrix(),
                                  control.metric_scale());
          ROLReducedL2Vector previous(*accepted_control,
                                      control.mass_matrix(),
                                      control.metric_scale());
          step.axpy(-1.0, previous);
          step_norm = step.norm();
        }

      unsigned int local_lower_active = 0;
      unsigned int local_upper_active = 0;
      if (lower_bound != nullptr && upper_bound != nullptr)
        for (const auto index : control.get_vector().locally_owned_elements())
          {
            const double tolerance = 1e-12 * std::max({1.0,
                                                        std::abs((*lower_bound)[index]),
                                                        std::abs((*upper_bound)[index])});
            local_lower_active += control.get_vector()[index] <= (*lower_bound)[index] + tolerance;
            local_upper_active += control.get_vector()[index] >= (*upper_bound)[index] - tolerance;
          }

      const MPI_Comm communicator = control.get_vector().get_mpi_communicator();
      this->manager.get_pcout() << "ASPECT_O6_TRUST_REGION event=" << event
                                << " generation=" << current_generation_id
                                << " value=" << cached_objective
                                << " step_temperature_rms=" << step_norm
                                << " lower_active="
                                << dealii::Utilities::MPI::sum(local_lower_active, communicator)
                                << " upper_active="
                                << dealii::Utilities::MPI::sum(local_upper_active, communicator)
                                << std::endl;
    }



    template <int dim>
    const ROLReducedL2Vector &
    ROLReducedObjective<dim>::as_l2_control(const ROL::Vector<double> &vector)
    {
      const auto *result = dynamic_cast<const ROLReducedL2Vector *>(&vector);
      AssertThrow(result != nullptr,
                  ExcMessage("ROLReducedObjective requires an L2-metric reduced control vector."));
      return *result;
    }



    template <int dim>
    ROLReducedL2Vector &
    ROLReducedObjective<dim>::as_l2_control(ROL::Vector<double> &vector)
    {
      auto *result = dynamic_cast<ROLReducedL2Vector *>(&vector);
      AssertThrow(result != nullptr,
                  ExcMessage("ROLReducedObjective requires an L2-metric reduced gradient vector."));
      return *result;
    }



    template <int dim>
    double
    ROLReducedObjective<dim>::extract_scalar_objective(
      const std::map<std::string, double> &objectives)
    {
      AssertThrow(!objectives.empty(),
                  ExcMessage("ROLReducedObjective requires at least one active scalar objective."));
      double total = 0.0;
      for (const auto &entry : objectives)
        total += entry.second;
      return total;
    }



    template <int dim>
    double
    ROLReducedObjective<dim>::regularization_value(
      const ROLReducedL2Vector &control) const
    {
      if (initial_temperature_regularization == 0.0)
        return 0.0;

      AssertThrow(!manager.density_field_optimization_enabled(),
                  ExcMessage("Initial-temperature regularization is unavailable for density controls."));
      const auto &space = *initial_temperature_control_space;
      LinearAlgebra::Vector regularization_covector(control.get_vector());
      space.apply_h1_regularization_operator(control.get_vector(),
                                             regularization_length_scale,
                                             regularization_covector);
      const double coefficient = initial_temperature_regularization
                                 / (space.control_domain_volume()
                                    * regularization_temperature_scale
                                    * regularization_temperature_scale);
      return 0.5 * coefficient * (control.get_vector() * regularization_covector);
    }



    template <int dim>
    void
    ROLReducedObjective<dim>::add_regularization_gradient(
      const ROLReducedL2Vector &control,
      ROLReducedL2Vector &gradient) const
    {
      if (initial_temperature_regularization == 0.0)
        return;

      AssertThrow(!manager.density_field_optimization_enabled(),
                  ExcMessage("Initial-temperature regularization is unavailable for density controls."));
      const auto &space = *initial_temperature_control_space;
      LinearAlgebra::Vector regularization_covector(control.get_vector());
      space.apply_h1_regularization_operator(control.get_vector(),
                                             regularization_length_scale,
                                             regularization_covector);
      const double coefficient = initial_temperature_regularization
                                 / (space.control_domain_volume()
                                    * regularization_temperature_scale
                                    * regularization_temperature_scale);
      regularization_covector *= coefficient;
      LinearAlgebra::Vector regularization_l2_gradient(control.get_vector());
      space.solve_metric_riesz(regularization_covector, regularization_l2_gradient);
      regularization_l2_gradient *= l2_gradient_scale;
      gradient.get_vector() += regularization_l2_gradient;
    }



    template <int dim>
    double
    ROLReducedObjective<dim>::total_objective(const ROLReducedL2Vector &control,
                                               const double raw_objective) const
    {
      return objective_normalization * raw_objective + regularization_value(control);
    }



    template <int dim>
    bool
    ROLReducedObjective<dim>::has_cached_control(const ROLReducedL2Vector &control) const
    {
      if (cached_control == nullptr
          || cached_control->size() != control.get_vector().size()
          || cached_control->locally_owned_elements()
          != control.get_vector().locally_owned_elements())
        return false;

      // Cache identity is exact rather than tolerance-based. A trajectory is
      // the discrete forward solution for one concrete coefficient vector;
      // reusing it for a merely close trust-region trial would return a
      // gradient of a different reduced functional. MPI sum makes the answer
      // identical on every rank.
      unsigned int local_difference = 0;
      for (const auto index : control.get_vector().locally_owned_elements())
        if ((*cached_control)[index] != control.get_vector()[index])
          {
            local_difference = 1;
            break;
          }

      return dealii::Utilities::MPI::sum(
               local_difference, control.get_vector().get_mpi_communicator()) == 0;
    }



    template <int dim>
    void
    ROLReducedObjective<dim>::invalidate_live_forward_if_control_changed(
      const ROLReducedL2Vector &control)
    {
      if (!has_cached_control(control))
        forward_trajectory_is_live = false;
    }



    template <int dim>
    void
    ROLReducedObjective<dim>::begin_generation(const ROLReducedL2Vector &control,
                                               const double objective)
    {
      // A generation is the complete forward trajectory associated with one
      // control. ROL may ask for value and gradient separately; preserving
      // this identity lets gradient() run the reverse sweep on this exact
      // trajectory instead of silently evaluating a second forward solve.
      if (cached_control == nullptr)
        cached_control = std::make_unique<LinearAlgebra::Vector>(control.get_vector());
      else
        *cached_control = control.get_vector();

      cached_objective = objective;
      cached_value_is_valid = true;
      cached_gradient_is_valid = false;
      cached_l2_gradient.reset();
      forward_trajectory_is_live = true;
      current_generation_id = ++next_generation_id;
    }



    template <int dim>
    void
    ROLReducedObjective<dim>::save_accepted_generation()
    {
      // A trust-region trial can be reverted. Preserve the last accepted
      // value/gradient pair before invalidating the live trajectory, so the
      // Revert event restores a mathematically consistent callback cache.
      if (accepted_value_is_valid || !cached_value_is_valid)
        return;

      accepted_control = std::make_unique<LinearAlgebra::Vector>(*cached_control);
      accepted_l2_gradient = cached_l2_gradient == nullptr
                             ? nullptr
                             : std::make_unique<LinearAlgebra::Vector>(*cached_l2_gradient);
      accepted_objective = cached_objective;
      accepted_value_is_valid = true;
      accepted_gradient_is_valid = cached_gradient_is_valid;
      accepted_generation_id = current_generation_id;
    }



    template <int dim>
    void
    ROLReducedObjective<dim>::restore_accepted_generation()
    {
      // The restored trajectory itself is not live: a later gradient request
      // must rebuild it unless it already has a cached L2 representative.
      if (!accepted_value_is_valid)
        return;

      cached_control = std::make_unique<LinearAlgebra::Vector>(*accepted_control);
      cached_l2_gradient = accepted_l2_gradient == nullptr
                           ? nullptr
                           : std::make_unique<LinearAlgebra::Vector>(*accepted_l2_gradient);
      cached_objective = accepted_objective;
      cached_value_is_valid = true;
      cached_gradient_is_valid = accepted_gradient_is_valid;
      forward_trajectory_is_live = false;
      current_generation_id = accepted_generation_id;
      discard_accepted_generation();
    }



    template <int dim>
    void
    ROLReducedObjective<dim>::discard_accepted_generation()
    {
      accepted_control.reset();
      accepted_l2_gradient.reset();
      accepted_value_is_valid = false;
      accepted_gradient_is_valid = false;
      accepted_generation_id = 0;
    }



    template <int dim>
    void
    ROLReducedObjective<dim>::update(const ROL::Vector<double> &x,
                                     const ROL::UpdateType type,
                                     const int)
    {
      const ROLReducedL2Vector &control = as_l2_control(x);
      switch (type)
        {
          case ROL::UpdateType::Initial:
            ++n_initial_updates;
            cached_control.reset();
            cached_l2_gradient.reset();
            cached_value_is_valid = false;
            cached_gradient_is_valid = false;
            forward_trajectory_is_live = false;
            current_generation_id = 0;
            discard_accepted_generation();
            break;

          case ROL::UpdateType::Trial:
            ++n_trial_updates;
          case ROL::UpdateType::Temp:
            // ROL uses both Trial and Temp while probing a trust region. Both
            // are provisional and therefore preserve the accepted cache.
            save_accepted_generation();
            invalidate_live_forward_if_control_changed(control);
            report_trial_state(control, "trial");
            break;

          case ROL::UpdateType::Revert:
            ++n_revert_updates;
            report_trial_state(control, "revert");
            restore_accepted_generation();
            invalidate_live_forward_if_control_changed(control);
            break;

          case ROL::UpdateType::Accept:
            ++n_accept_updates;
            // Acceptance changes the optimizer's reference point. The next
            // callback may reuse the matching cache, but any old accepted
            // backup is now obsolete.
            invalidate_live_forward_if_control_changed(control);
            report_trial_state(control, "accept");
            if (accepted_control_writer)
              accepted_control_writer(control.get_vector(), cached_objective, n_accept_updates);
            discard_accepted_generation();
            break;
        }
    }



    template <int dim>
    void
    ROLReducedObjective<dim>::update(const ROL::Vector<double> &x,
                                     const bool flag,
                                     const int)
    {
      if (flag)
        invalidate_live_forward_if_control_changed(as_l2_control(x));
    }



    template <int dim>
    double
    ROLReducedObjective<dim>::value(const ROL::Vector<double> &x, double & /* tolerance */)
    {
      const ROLReducedL2Vector &control = as_l2_control(x);
      ++n_value_calls;
      if (cached_value_is_valid && has_cached_control(control))
        {
          ++n_cache_hits;
          return cached_objective;
        }

      // A miss performs the forward half of the reduced map
      // c -> T_0(c) -> trajectory -> J. Manager intentionally leaves that
      // trajectory live so an immediately following gradient callback can
      // execute only the reverse half.
      ++n_cache_misses;
      ++n_forward_evaluations;
      double raw_objective = 0.0;
      if (accepted_value_is_valid)
        {
          // A trust-region trial step can drive the state into a stiff regime
          // where the forward linear solver fails to converge. Synchronize the
          // failure collectively and return a large finite penalty so Lin-More
          // rejects and shrinks the trust-region radius instead of aborting.
          unsigned int local_failed = 0;
          std::string local_error;
          try
            {
              raw_objective = extract_scalar_objective(
                                manager.density_field_optimization_enabled()
                                ? manager.evaluate_density_field_control(control.get_vector())
                                : manager.evaluate_initial_temperature_control(control.get_vector()));
            }
          catch (const QuietException &)
            {
              // Non-root MPI ranks throw QuietException from
              // Utilities::throw_linear_solver_failure_exception(); catch it
              // alongside std::exception so every rank reaches MPI::max().
              local_failed = 1;
              local_error = "forward_solver_quiet_exception";
            }
          catch (const std::exception &exc)
            {
              local_failed = 1;
              local_error = exc.what();
            }
          const unsigned int any_failed =
            dealii::Utilities::MPI::max(local_failed,
                                        control.get_vector().get_mpi_communicator());
          if (any_failed != 0)
            {
              forward_trajectory_is_live = false;
              cached_value_is_valid = false;
              cached_gradient_is_valid = false;
              const double penalty =
                1.0e20 * std::max(1.0, std::abs(accepted_objective));
              this->manager.get_pcout()
                  << "ASPECT_O6_TRIAL_SOLVER_FAILURE penalty=" << penalty
                  << " accepted_objective=" << accepted_objective
                  << (local_error.empty() ? "" : " detail=forward_solver_exception")
                  << std::endl;
              return penalty;
            }
        }
      else
        {
          raw_objective = extract_scalar_objective(
                            manager.density_field_optimization_enabled()
                            ? manager.evaluate_density_field_control(control.get_vector())
                            : manager.evaluate_initial_temperature_control(control.get_vector()));
        }
      const double objective = total_objective(control, raw_objective);
      this->manager.get_pcout()
        << "ASPECT_O6_REDUCED_OBJECTIVE raw=" << raw_objective
        << " normalized=" << objective_normalization * raw_objective
        << " regularization=" << regularization_value(control)
        << " total=" << objective << std::endl;
      begin_generation(control, objective);
      return objective;
    }



    template <int dim>
    void
    ROLReducedObjective<dim>::gradient(ROL::Vector<double> &g,
                                       const ROL::Vector<double> &x,
                                       double & /* tolerance */)
    {
      const ROLReducedL2Vector &control = as_l2_control(x);
      ROLReducedL2Vector &gradient = as_l2_control(g);
      AssertThrow(gradient.has_same_layout(control)
                  && gradient.mass_matrix() == control.mass_matrix()
                  && gradient.metric_scale() == control.metric_scale(),
                  ExcMessage("ROLReducedObjective requires control and gradient vectors "
                             "with the same reduced L2 metric."));
      if (cached_gradient_is_valid && has_cached_control(control))
        {
          gradient.get_vector() = *cached_l2_gradient;
          ++n_cache_hits;
          ++n_gradient_calls;
          return;
        }

      LinearAlgebra::Vector l2_gradient;
      if (cached_value_is_valid && forward_trajectory_is_live && has_cached_control(control))
        {
          // Reuse the exact forward generation created by value(). The manager
          // returns the L2 Riesz representative g satisfying
          // dJ(c)[s]=s^T M_c g, not the raw Euclidean covector P^T dJ/dT_0.
          ++n_cache_hits;
          if (manager.density_field_optimization_enabled())
            manager.complete_density_field_control_gradient(l2_gradient);
          else
            manager.complete_initial_temperature_control_gradient(l2_gradient);
          forward_trajectory_is_live = false;
        }
      else
        {
          // The live trajectory was consumed, reverted, or belongs to another
          // control. Evaluate forward and reverse as one transaction; this is
          // more expensive but preserves the reduced-gradient identity.
          ++n_cache_misses;
          ++n_forward_evaluations;
          const double raw_objective = extract_scalar_objective(
            manager.density_field_optimization_enabled()
            ? manager.evaluate_density_field_control(control.get_vector(), &l2_gradient)
            : manager.evaluate_initial_temperature_control(control.get_vector(), &l2_gradient));
          const double objective = total_objective(control, raw_objective);
          this->manager.get_pcout()
            << "ASPECT_O6_REDUCED_OBJECTIVE raw=" << raw_objective
            << " normalized=" << objective_normalization * raw_objective
            << " regularization=" << regularization_value(control)
            << " total=" << objective << std::endl;
          begin_generation(control, objective);
          forward_trajectory_is_live = false;
        }
      AssertThrow(l2_gradient.size() == gradient.get_vector().size()
                  && l2_gradient.locally_owned_elements()
                  == gradient.get_vector().locally_owned_elements(),
                  ExcMessage("The O3 L2 gradient does not match the ROL reduced layout."));
      l2_gradient *= objective_normalization * l2_gradient_scale;
      gradient.get_vector() = l2_gradient;
      add_regularization_gradient(control, gradient);
      // The gradient vector is tied to the same generation as cached_objective
      // and can be reused even after its on-disk trajectory is no longer live.
      // Cache the complete gradient of the reduced functional, including the
      // objective scale and the initial-temperature prior.  Caching only the
      // physical-adjoint contribution here would make repeated gradient calls
      // at one ROL iterate silently omit the regularization term.
      cached_l2_gradient = std::make_unique<LinearAlgebra::Vector>(gradient.get_vector());
      cached_gradient_is_valid = true;
      ++n_gradient_calls;
      ++n_reverse_evaluations;
    }



    template <int dim>
    void
    ROLReducedObjective<dim>::hessVec(ROL::Vector<double> &,
                                      const ROL::Vector<double> &,
                                      const ROL::Vector<double> &,
                                      double &)
    {
      ++n_hessvec_calls;
      AssertThrow(false,
                  ExcMessage("ROLReducedObjective::hessVec is intentionally unsupported; "
                             "Lin-More must use its external L-BFGS secant model."));
    }



    template <int dim>
    void
    ROLReducedObjective<dim>::invHessVec(ROL::Vector<double> &,
                                         const ROL::Vector<double> &,
                                         const ROL::Vector<double> &,
                                         double &)
    {
      ++n_inverse_hessvec_calls;
      AssertThrow(false,
                  ExcMessage("ROLReducedObjective::invHessVec is intentionally unsupported."));
    }



    template <int dim>
    void
    ROLReducedObjective<dim>::precond(ROL::Vector<double> &pv,
                                      const ROL::Vector<double> &v,
                                      const ROL::Vector<double> &,
                                      double &)
    {
      // ROL vectors already encode the reduced L2 metric through dot() and
      // dual(). At this objective layer the natural preconditioner is thus the
      // identity in that Hilbert space; applying another mass inverse would
      // double-count the Riesz map.
      ++n_preconditioner_calls;
      as_l2_control(pv).set(as_l2_control(v));
    }



    template <int dim>
    unsigned int ROLReducedObjective<dim>::value_calls() const
    {
      return n_value_calls;
    }

    template <int dim>
    unsigned int ROLReducedObjective<dim>::gradient_calls() const
    {
      return n_gradient_calls;
    }

    template <int dim>
    unsigned int ROLReducedObjective<dim>::forward_evaluations() const
    {
      return n_forward_evaluations;
    }

    template <int dim>
    unsigned int ROLReducedObjective<dim>::reverse_evaluations() const
    {
      return n_reverse_evaluations;
    }

    template <int dim>
    unsigned int ROLReducedObjective<dim>::cache_hits() const
    {
      return n_cache_hits;
    }

    template <int dim>
    unsigned int ROLReducedObjective<dim>::cache_misses() const
    {
      return n_cache_misses;
    }

    template <int dim>
    unsigned int ROLReducedObjective<dim>::generation_id() const
    {
      return current_generation_id;
    }

    template <int dim> unsigned int ROLReducedObjective<dim>::initial_updates() const
    {
      return n_initial_updates;
    }
    template <int dim> unsigned int ROLReducedObjective<dim>::trial_updates() const
    {
      return n_trial_updates;
    }
    template <int dim> unsigned int ROLReducedObjective<dim>::revert_updates() const
    {
      return n_revert_updates;
    }
    template <int dim> unsigned int ROLReducedObjective<dim>::accept_updates() const
    {
      return n_accept_updates;
    }
    template <int dim> unsigned int ROLReducedObjective<dim>::preconditioner_calls() const
    {
      return n_preconditioner_calls;
    }
    template <int dim> unsigned int ROLReducedObjective<dim>::hessvec_calls() const
    {
      return n_hessvec_calls;
    }
    template <int dim> unsigned int ROLReducedObjective<dim>::inverse_hessvec_calls() const
    {
      return n_inverse_hessvec_calls;
    }

  }
}

namespace aspect
{
#define INSTANTIATE(dim) template class Adjoint::ROLReducedObjective<dim>;
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}
