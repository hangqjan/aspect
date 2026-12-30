/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.

  ASPECT is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2, or (at your option)
  any later version.
*/

#include <aspect/adjoint/optimization/initial_temperature_optimization.h>

#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/optimization/optimization_parameters.h>
#include <aspect/adjoint/optimization/rol_reduced_objective.h>
#include <aspect/adjoint/optimization/rol_vector.h>

#include <ROL_TypeB_LinMoreAlgorithm.hpp>
#include <ROL_lBFGS.hpp>

#include <deal.II/base/quadrature_lib.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <sstream>
#include <vector>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    void
    InitialTemperatureOptimization<dim>::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      {
        prm.declare_entry("Solve mode", "kernel", Patterns::Selection("kernel|forward only|optimize|layered viscosity optimize|density field optimize|joint density viscosity optimize"),
                          "Run the ordinary adjoint kernel, Mode-B forward-only evaluation "
                          "(recording without reverse propagation), or an opt-in optimization.");
        prm.enter_subsection("Optimization");
        {
          prm.declare_entry("Maximum iterations", "1", Patterns::Integer(0));
          prm.declare_entry("Gradient tolerance", "1e-8", Patterns::Double(0.0),
                            "Tolerance for ROL's projected-gradient mapping. For temperature "
                            "inversion this mapping is evaluated in the volume-normalized "
                            "temperature RMS metric.");
          prm.declare_entry("Step tolerance", "1e-12", Patterns::Double(0.0));
          prm.declare_entry("Initial trust-region radius", "1e-3", Patterns::Double(0.0),
                            "For temperature inversion, the radius is specified in the "
                            "physical integrated L2 norm (K times sqrt(volume)) and is "
                            "converted internally to a temperature RMS norm. Density-field "
                            "optimization retains its native control-space interpretation.");
          prm.declare_entry("L-BFGS history size", "3", Patterns::Integer(1));
          prm.declare_entry("Lower bound", "-1e-2", Patterns::Double());
          prm.declare_entry("Upper bound", "1e-2", Patterns::Double());
          prm.declare_entry("Physical temperature lower bound", "0", Patterns::Double(),
                            "Lower bound for the physical initial temperature when "
                            "Use physical temperature bounds is true. Units are those "
                            "of the temperature field.");
          prm.declare_entry("Physical temperature upper bound", "1", Patterns::Double(),
                            "Upper bound for the physical initial temperature when "
                            "Use physical temperature bounds is true. Units are those "
                            "of the temperature field.");
          prm.declare_entry("Output verbosity", "0", Patterns::Integer(0));
          prm.declare_entry("Directional derivative check initial RMS step", "1e-3", Patterns::Double(0.0),
                            "Initial temperature-RMS perturbation for the optional final "
                            "adjoint directional-derivative (Taylor) check. The check is "
                            "run only when Output verbosity is positive; successive levels "
                            "halve this step.");
          prm.declare_entry("Directional derivative check levels", "5", Patterns::Integer(2),
                            "Number of halved perturbation levels used by the optional final "
                            "adjoint directional-derivative (Taylor) check.");
          prm.declare_entry("Trust-region diagnostics verbosity", "2", Patterns::Integer(0, 2),
                            "ROL Lin-More diagnostic level. Level 1 reports accepted-step "
                            "sizes and trust-region radii; level 2 additionally reports the "
                            "actual/predicted reduction ratio for every trial.");
          prm.declare_entry("Use physical temperature bounds", "false", Patterns::Bool(),
                            "Use the per-control bounds induced by the configured physical "
                            "temperature interval instead of uniform increment bounds.");
          prm.declare_entry("Temperature objective normalization", "1", Patterns::Double(0.0),
                            "Positive factor multiplying the terminal temperature objective and "
                            "its adjoint gradient. Set this to 1/J_ref to optimize a dimensionless "
                            "temperature misfit J_T/J_ref. The default preserves the unnormalized "
                            "objective.");
          prm.declare_entry("Initial temperature regularization", "0", Patterns::Double(0.0),
                            "Dimensionless coefficient lambda of the initial-temperature H1 "
                            "Tikhonov prior. The prior is 0.5 lambda/(V T_s^2) times the integral "
                            "of (delta_T^2 + ell^2 |grad delta_T|^2), where delta_T is the reduced "
                            "initial-temperature perturbation. Zero disables regularization.");
          prm.declare_entry("Initial temperature regularization temperature scale", "1000", Patterns::Double(0.0),
                            "Positive temperature scale T_s in the dimensionless initial-temperature "
                            "regularization. Units are those of the temperature field.");
          prm.declare_entry("Initial temperature regularization length scale", "0", Patterns::Double(0.0),
                            "Non-negative smoothing length ell in the H1 initial-temperature "
                            "regularization. Zero gives an L2-only prior.");
          prm.declare_entry("Control metric length scale", "0", Patterns::Double(0.0),
                            "Non-negative Sobolev H1 smoothing length ell_m defining the "
                            "initial-temperature ROL control-space inner product "
                            "(M + ell_m^2 K)/V and its exact Riesz gradient "
                            "(M + ell_m^2 K) g = dJ/dT_0. Zero selects the standard L2 metric M/V.");
          prm.declare_entry("Optimization state directory", "", Patterns::Anything(),
                            "Optional directory for atomically published accepted initial-temperature "
                            "controls. Each MPI rank writes its owned control values. The saved state "
                            "is a warm restart: it restores the last accepted control but intentionally "
                            "rebuilds the Lin-More trust-region and L-BFGS runtime state.");
          prm.declare_entry("Resume optimization state", "false", Patterns::Bool(),
                            "Start from the latest accepted control in Optimization state directory. "
                            "The same fixed mesh is required. The state is redistributed by global "
                            "control index, so a different MPI rank count may be used for a resumed run.");
          prm.declare_entry("Density correction lower bound", "-300", Patterns::Double(),
                            "Physical lower bound in kg/m^3 for the density_correction field when "
                            "Solve mode is density field optimize.");
          prm.declare_entry("Density correction upper bound", "300", Patterns::Double(),
                            "Physical upper bound in kg/m^3 for the density_correction field when "
                            "Solve mode is density field optimize.");
          prm.declare_entry("Density correction L2 regularization", "0", Patterns::Double(0),
                            "Coefficient lambda of the density-field quadratic prior. Together "
                            "with Density correction smoothing length it defines 0.5 lambda "
                            "integral(delta_rho^2 + ell^2 |grad delta_rho|^2) dV. A nonzero "
                            "value is strongly recommended for a full-field geoid inversion.");
          prm.declare_entry("Density correction smoothing length", "0", Patterns::Double(0),
                            "Length scale ell in the density prior 0.5 lambda integral "
                            "(delta_rho^2 + ell^2 |grad delta_rho|^2) dV. A positive value "
                            "enables the H1 smoothing term without reducing the number of control DoFs.");
          prm.declare_entry("Density correction initial RMS step", "5", Patterns::Double(0),
                            "Initial trust-region radius expressed as an RMS density correction in "
                            "kg/m^3 for density field optimize. It is converted internally to the "
                            "finite-element L2 norm used by ROL.");
          prm.declare_entry("Density objective normalization", "1e17", Patterns::Double(0.0),
                            "Positive multiplier applied to the complete density-field objective "
                            "and gradient before ROL. Density kernels have SI-volume units, so a "
                            "large multiplier puts Lin-More's unit initial Hessian on the same "
                            "scale as the configured RMS trust-region step. It does not change "
                            "the stationary point when the density prior is included.");
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();
    }



    template <int dim>
    void
    InitialTemperatureOptimization<dim>::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      {
        const std::string solve_mode = prm.get("Solve mode");
        optimization_enabled = (solve_mode == "optimize");
        forward_only_mode = (solve_mode == "forward only");
        density_field_optimization_enabled = (solve_mode == "density field optimize"
                                              || solve_mode == "joint density viscosity optimize");
        AssertThrow(solve_mode == "kernel" || solve_mode == "forward only"
                    || solve_mode == "optimize"
                    || solve_mode == "layered viscosity optimize"
                    || solve_mode == "density field optimize"
                    || solve_mode == "joint density viscosity optimize",
                    ExcMessage("Unknown adjoint solve mode."));

        prm.enter_subsection("Optimization");
        {
          maximum_iterations = prm.get_integer("Maximum iterations");
          gradient_tolerance = prm.get_double("Gradient tolerance");
          step_tolerance = prm.get_double("Step tolerance");
          initial_trust_region_radius = prm.get_double("Initial trust-region radius");
          lbfgs_history_size = prm.get_integer("L-BFGS history size");
          lower_bound = prm.get_double("Lower bound");
          upper_bound = prm.get_double("Upper bound");
          physical_temperature_lower_bound = prm.get_double("Physical temperature lower bound");
          physical_temperature_upper_bound = prm.get_double("Physical temperature upper bound");
          output_verbosity = prm.get_integer("Output verbosity");
          directional_derivative_check_initial_rms_step =
            prm.get_double("Directional derivative check initial RMS step");
          directional_derivative_check_levels =
            prm.get_integer("Directional derivative check levels");
          trust_region_diagnostics_verbosity =
            prm.get_integer("Trust-region diagnostics verbosity");
          use_physical_temperature_bounds = prm.get_bool("Use physical temperature bounds");
          temperature_objective_normalization = prm.get_double("Temperature objective normalization");
          initial_temperature_regularization = prm.get_double("Initial temperature regularization");
          initial_temperature_regularization_temperature_scale =
            prm.get_double("Initial temperature regularization temperature scale");
          initial_temperature_regularization_length_scale =
            prm.get_double("Initial temperature regularization length scale");
          control_metric_length_scale =
            prm.get_double("Control metric length scale");
          optimization_state_directory = prm.get("Optimization state directory");
          resume_optimization_state = prm.get_bool("Resume optimization state");
          density_lower_bound = prm.get_double("Density correction lower bound");
          density_upper_bound = prm.get_double("Density correction upper bound");
          density_l2_regularization = prm.get_double("Density correction L2 regularization");
          density_h1_length_scale = prm.get_double("Density correction smoothing length");
          density_initial_rms_step = prm.get_double("Density correction initial RMS step");
          density_objective_normalization = prm.get_double("Density objective normalization");
          validate_initial_temperature_optimization_parameters(
            lbfgs_history_size,
            gradient_tolerance,
            step_tolerance,
            initial_trust_region_radius,
            lower_bound,
            upper_bound,
            physical_temperature_lower_bound,
            physical_temperature_upper_bound);
        }
        prm.leave_subsection();
      }
      AssertThrow(!resume_optimization_state || !optimization_state_directory.empty(),
                  ExcMessage("Resuming initial-temperature optimization requires an "
                             "Optimization state directory."));
      AssertThrow(density_lower_bound < density_upper_bound,
                  ExcMessage("Density correction lower bound must be smaller than upper bound."));
      AssertThrow(density_objective_normalization > 0.0,
                  ExcMessage("Density objective normalization must be positive."));
      AssertThrow(temperature_objective_normalization > 0.0,
                  ExcMessage("Temperature objective normalization must be positive."));
      AssertThrow(directional_derivative_check_initial_rms_step > 0.0,
                  ExcMessage("The directional derivative check initial RMS step must be positive."));
      AssertThrow(initial_temperature_regularization_temperature_scale > 0.0,
                  ExcMessage("Initial temperature regularization temperature scale must be positive."));
      AssertThrow(!density_field_optimization_enabled || initial_temperature_regularization == 0.0,
                  ExcMessage("Initial-temperature regularization is unavailable for density field optimize."));
      prm.leave_subsection();
    }



    template <int dim>
    bool
    InitialTemperatureOptimization<dim>::enabled() const
    {
      return optimization_enabled;
    }

    template <int dim>
    bool
    InitialTemperatureOptimization<dim>::forward_only_enabled() const
    {
      return forward_only_mode;
    }

    template <int dim>
    bool
    InitialTemperatureOptimization<dim>::density_field_enabled() const
    {
      return density_field_optimization_enabled;
    }



    template <int dim>
    void
    InitialTemperatureOptimization<dim>::run(Manager<dim> &adjoint_manager) const
    {
      AssertThrow((optimization_enabled || density_field_optimization_enabled)
                  && adjoint_manager.has_optimization_initial_state(),
                  ExcMessage("Optimization requires a captured canonical baseline."));

      // Optimize the reduced functional j(c)=J(T_0=T_fixed+P c). The vector
      // space uses <x,y>=x^T(P^T M_T P)y, so ROL norms, gradients, and trust-
      // region radii all have the physical temperature L2 interpretation.
      const auto &space = (density_field_optimization_enabled
                           ? adjoint_manager.get_density_field_control_space()
                           : adjoint_manager.get_initial_temperature_control_space());
      if (!density_field_optimization_enabled)
        {
          const QGauss<dim> metric_quadrature(this->get_fe().degree + 1);
          if (initial_temperature_regularization > 0.0)
            control_space->assemble_stiffness_matrix(this->get_mapping(),
                                                     metric_quadrature);
          if (control_metric_length_scale > 0.0)
            control_space->assemble_sobolev_metric_matrix(this->get_mapping(),
                                                          metric_quadrature,
                                                          control_metric_length_scale);
        }
      const auto mass = space.metric_matrix();
      // The physical metric matrix (M or M+ell_m^2 K) has entries in volume
      // units. Dividing by V makes all norms temperature RMS values, avoiding
      // both catastrophic x-g cancellation in ROL's projected-gradient test
      // and scale-dependent L-BFGS curvature-pair rejection.
      const double control_metric_scale =
        density_field_optimization_enabled ? 1.0 : 1.0 / space.control_domain_volume();
      const double l2_gradient_scale = 1.0 / control_metric_scale;
      ROLReducedL2Vector x(space.locally_owned_control_dofs(),
                           this->get_mpi_communicator(), mass,
                           control_metric_scale);
      ROLReducedL2Vector gradient(space.locally_owned_control_dofs(),
                                  this->get_mpi_communicator(), mass,
                                  control_metric_scale);
      x.setScalar(0.0);
      double effective_initial_radius = initial_trust_region_radius;
      if (density_field_optimization_enabled)
        {
          ROLReducedL2Vector constant_density(space.locally_owned_control_dofs(),
                                              this->get_mpi_communicator(), mass,
                                              control_metric_scale);
          constant_density.setScalar(density_initial_rms_step);
          effective_initial_radius = constant_density.norm();
        }
      else
        {
          // Keep the parameter's established physical-L2 interpretation
          // while presenting the ROL algorithm with an RMS-temperature norm.
          effective_initial_radius /= std::sqrt(space.control_domain_volume());
          this->get_pcout() << "ASPECT_O6_CONTROL_METRIC type="
                            << (control_metric_length_scale > 0.0 ? "temperature_h1_rms" : "temperature_rms")
                            << " volume=" << space.control_domain_volume()
                            << " metric_scale=" << control_metric_scale
                            << " metric_length_scale=" << control_metric_length_scale
                            << " initial_radius_physical_l2=" << initial_trust_region_radius
                            << " initial_radius_rms=" << effective_initial_radius
                            << std::endl;
        }

      // The optimizer proper is an in-memory ROL object, but an accepted
      // control is sufficient to continue safely in a new Slurm allocation.
      // Publish rank-local payloads in a new generation and advance `latest`
      // only after every rank has closed its payload. Thus a killed process
      // can leave an orphaned generation, never a partially valid restart.
      const MPI_Comm communicator = this->get_mpi_communicator();
      const unsigned int rank = dealii::Utilities::MPI::this_mpi_process(communicator);
      const unsigned int n_ranks = dealii::Utilities::MPI::n_mpi_processes(communicator);
      const bool is_root = rank == 0;
      const auto rank_filename = [](const unsigned int payload_rank)
      {
        std::ostringstream name;
        name << "control_rank_" << std::setw(5) << std::setfill('0') << payload_rank << ".bin";
        return name.str();
      };
      unsigned int latest_state_generation = 0;
      const std::filesystem::path state_root(optimization_state_directory);

      const auto read_latest_state = [&]()
      {
        int metadata_is_valid = 1;
        unsigned int generation = 0;
        double objective_value = 0.0;
        std::vector<double> restored_control(x.get_vector().size());
        if (is_root)
          try
            {
              std::ifstream latest(state_root / "latest");
              std::string label;
              if (!(latest >> label >> generation) || label != "generation")
                throw std::runtime_error("missing latest generation marker");
              std::ifstream metadata(state_root / ("generation_" + std::to_string(generation))
                                     / "metadata");
              unsigned int stored_generation = 0, stored_ranks = 0;
              std::uint64_t stored_size = 0;
              if (!(metadata >> label >> stored_generation)
                  || label != "ASPECT_INITIAL_TEMPERATURE_WARM_STATE"
                  || stored_generation != generation
                  || !(metadata >> label >> stored_ranks) || label != "mpi_ranks"
                  || !(metadata >> label >> stored_size) || label != "global_control_size"
                  || !(metadata >> label >> objective_value) || label != "objective")
                throw std::runtime_error("invalid optimization-state metadata");
              if (stored_size != x.get_vector().size()
                  || stored_size > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
                throw std::runtime_error("optimization-state mesh differs from this run");

              std::vector<bool> restored_index(stored_size, false);
              for (unsigned int stored_rank = 0; stored_rank < stored_ranks; ++stored_rank)
                {
                  std::ifstream payload(state_root / ("generation_" + std::to_string(generation))
                                        / rank_filename(stored_rank), std::ios::binary);
                  constexpr std::uint64_t magic = 0x4f3654434f4e5452ULL;
                  std::uint64_t file_magic = 0, payload_generation = 0, stored_count = 0;
                  if (!payload.read(reinterpret_cast<char *>(&file_magic), sizeof(file_magic))
                      || !payload.read(reinterpret_cast<char *>(&payload_generation), sizeof(payload_generation))
                      || !payload.read(reinterpret_cast<char *>(&stored_count), sizeof(stored_count))
                      || file_magic != magic || payload_generation != generation
                      || stored_count > stored_size)
                    throw std::runtime_error("invalid optimization-state payload");
                  for (std::uint64_t entry = 0; entry < stored_count; ++entry)
                    {
                      std::uint64_t index = 0;
                      double value = 0.0;
                      if (!payload.read(reinterpret_cast<char *>(&index), sizeof(index))
                          || !payload.read(reinterpret_cast<char *>(&value), sizeof(value))
                          || index >= stored_size || restored_index[index])
                        throw std::runtime_error("invalid or duplicate optimization-state control index");
                      restored_control[index] = value;
                      restored_index[index] = true;
                    }
                }
              if (std::find(restored_index.begin(), restored_index.end(), false) != restored_index.end())
                throw std::runtime_error("incomplete optimization-state payload set");
            }
          catch (const std::exception &exception)
            {
              metadata_is_valid = 0;
              this->get_pcout() << "ASPECT_O6_STATE action=read_failed reason="
                                << exception.what() << std::endl;
            }
        MPI_Bcast(&metadata_is_valid, 1, MPI_INT, 0, communicator);
        AssertThrow(metadata_is_valid == 1,
                    ExcMessage("Could not read a valid initial-temperature optimization state."));
        MPI_Bcast(&generation, 1, MPI_UNSIGNED, 0, communicator);
        MPI_Bcast(&objective_value, 1, MPI_DOUBLE, 0, communicator);

        MPI_Bcast(restored_control.data(), static_cast<int>(restored_control.size()), MPI_DOUBLE, 0, communicator);
        for (const auto index : x.get_vector().locally_owned_elements())
          x.get_vector()[index] = restored_control[index];
        x.get_vector().compress(dealii::VectorOperation::insert);
        latest_state_generation = generation;
        this->get_pcout() << "ASPECT_O6_STATE action=read generation=" << generation
                          << " objective=" << std::setprecision(17) << objective_value
                          << " continuation=warm" << std::endl;
      };

      const auto write_accepted_state = [&](const LinearAlgebra::Vector &control,
                                            const double objective_value,
                                            const unsigned int accepted_updates)
      {
        if (optimization_state_directory.empty())
          return;
        unsigned int generation = latest_state_generation + 1;
        if (is_root)
          {
            std::error_code error;
            while (std::filesystem::exists(state_root / ("generation_" + std::to_string(generation)),
                                            error)
                   || std::filesystem::exists(state_root / (".generation_" + std::to_string(generation) + ".tmp"),
                                              error))
              {
                AssertThrow(!error, ExcMessage("Could not inspect optimization-state generations."));
                ++generation;
              }
            AssertThrow(!error, ExcMessage("Could not inspect optimization-state generations."));
          }
        MPI_Bcast(&generation, 1, MPI_UNSIGNED, 0, communicator);
        latest_state_generation = generation;
        const std::filesystem::path temporary_directory =
          state_root / (".generation_" + std::to_string(generation) + ".tmp");
        const std::filesystem::path committed_directory =
          state_root / ("generation_" + std::to_string(generation));
        int setup_is_valid = 1;
        if (is_root)
          try
            {
              std::error_code error;
              std::filesystem::create_directories(state_root, error);
              if (error)
                throw std::runtime_error("could not create optimization-state directory");
              std::filesystem::remove_all(temporary_directory, error);
              if (error)
                throw std::runtime_error("could not remove stale temporary optimization state");
              std::filesystem::create_directory(temporary_directory, error);
              if (error)
                throw std::runtime_error("could not create temporary optimization state");
            }
          catch (const std::exception &)
            {
              setup_is_valid = 0;
            }
        MPI_Bcast(&setup_is_valid, 1, MPI_INT, 0, communicator);
        AssertThrow(setup_is_valid == 1,
                    ExcMessage("Could not create an initial-temperature optimization-state generation."));
        MPI_Barrier(communicator);

        int local_payload_is_valid = 1;
        try
          {
            std::ofstream payload(temporary_directory / rank_filename(rank),
                                  std::ios::binary | std::ios::trunc);
            constexpr std::uint64_t magic = 0x4f3654434f4e5452ULL;
            const std::uint64_t stored_generation = generation;
            const std::uint64_t stored_count = control.locally_owned_size();
            payload.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
            payload.write(reinterpret_cast<const char *>(&stored_generation), sizeof(stored_generation));
            payload.write(reinterpret_cast<const char *>(&stored_count), sizeof(stored_count));
            for (const auto index : control.locally_owned_elements())
              {
                const std::uint64_t stored_index = index;
                const double value = control[index];
                payload.write(reinterpret_cast<const char *>(&stored_index), sizeof(stored_index));
                payload.write(reinterpret_cast<const char *>(&value), sizeof(value));
              }
            payload.close();
            if (!payload)
              throw std::runtime_error("could not finish rank-local optimization-state payload");
          }
        catch (const std::exception &)
          {
            local_payload_is_valid = 0;
          }
        const int payloads_are_valid = dealii::Utilities::MPI::min(local_payload_is_valid, communicator);
        AssertThrow(payloads_are_valid == 1,
                    ExcMessage("Could not write every rank-local initial-temperature optimization-state payload."));
        MPI_Barrier(communicator);

        int publication_is_valid = 1;
        if (is_root)
          try
            {
              std::ofstream metadata(temporary_directory / "metadata");
              metadata << "ASPECT_INITIAL_TEMPERATURE_WARM_STATE " << generation << '\n'
                       << "mpi_ranks " << n_ranks << '\n'
                       << "global_control_size " << control.size() << '\n'
                       << "objective " << std::setprecision(17) << objective_value << '\n'
                       << "accepted_updates " << accepted_updates << '\n';
              metadata.close();
              if (!metadata)
                throw std::runtime_error("could not write optimization-state metadata");
              std::error_code error;
              std::filesystem::rename(temporary_directory, committed_directory, error);
              if (error)
                throw std::runtime_error("could not commit optimization-state generation");
              const std::filesystem::path temporary_latest = state_root / ".latest.tmp";
              std::ofstream latest(temporary_latest);
              latest << "generation " << generation << '\n';
              latest.close();
              if (!latest)
                throw std::runtime_error("could not write optimization-state latest marker");
              std::filesystem::rename(temporary_latest, state_root / "latest", error);
              if (error)
                throw std::runtime_error("could not publish optimization-state latest marker");
            }
          catch (const std::exception &)
            {
              publication_is_valid = 0;
            }
        MPI_Bcast(&publication_is_valid, 1, MPI_INT, 0, communicator);
        AssertThrow(publication_is_valid == 1,
                    ExcMessage("Could not publish initial-temperature optimization state."));
        MPI_Barrier(communicator);
        this->get_pcout() << "ASPECT_O6_STATE action=write generation=" << generation
                          << " objective=" << std::setprecision(17) << objective_value
                          << " accepted_updates=" << accepted_updates
                          << " continuation=warm directory=" << optimization_state_directory
                          << std::endl;
      };

      if (resume_optimization_state)
        read_latest_state();

      LinearAlgebra::Vector lower(x.get_vector()), upper(x.get_vector());
      if (density_field_optimization_enabled)
        {
          const auto physical_bounds = adjoint_manager.density_field_control_physical_bounds(
            density_lower_bound, density_upper_bound);
          lower = physical_bounds.first;
          upper = physical_bounds.second;
        }
      else if (use_physical_temperature_bounds)
        {
          // Convert T_min<=T_fixed+P c<=T_max into per-free-coordinate
          // bounds. With uniform increment bounds, the user instead bounds c
          // directly.
          const auto physical_bounds =
            adjoint_manager.initial_temperature_control_physical_bounds(
              physical_temperature_lower_bound,
              physical_temperature_upper_bound);
          lower = physical_bounds.first;
          upper = physical_bounds.second;
        }
      else
        {
          lower = lower_bound;
          upper = upper_bound;
        }

      ROLDistributedBoundConstraint bounds(lower, upper);
      AssertThrow(bounds.isFeasible(x),
                  ExcMessage("The initial reduced control violates optimization bounds."));

      ROL::ParameterList parameters;
      // Lin-More is a bound-constrained trust-region method. The reduced
      // objective intentionally supplies first derivatives only; L-BFGS builds
      // a secant Hessian approximation from accepted (s,y) pairs and is not
      // also installed as a preconditioner.
      parameters.sublist("Status Test").set("Iteration Limit",
                                            static_cast<int>(maximum_iterations));
      parameters.sublist("Status Test").set("Gradient Tolerance", gradient_tolerance);
      parameters.sublist("Status Test").set("Step Tolerance", step_tolerance);
      parameters.sublist("Step").sublist("Trust Region").set(
        "Initial Radius", effective_initial_radius);
      parameters.sublist("General").set("Output Level",
                                        static_cast<int>(trust_region_diagnostics_verbosity));
      parameters.sublist("General").sublist("Secant").set(
        "Type", std::string("Limited-Memory BFGS"));
      parameters.sublist("General").sublist("Secant").set(
        "Maximum Storage", static_cast<int>(lbfgs_history_size));
      parameters.sublist("General").sublist("Secant").set("Use as Hessian", true);
      parameters.sublist("General").sublist("Secant").set("Use as Preconditioner", false);

      // The first Lin-More step uses the initial L-BFGS Hessian before any
      // secant pair exists.  Scaling J by s must therefore also scale that
      // Hessian by s: with B_0=s I, the corresponding inverse model is
      // B_0^{-1}=I/s and an objective normalization cannot shrink the first
      // physical control update by s.  Later L-BFGS pairs add their
      // curvature corrections on top of this fixed, scale-consistent base.
      const double objective_normalization =
        density_field_optimization_enabled ? density_objective_normalization
                                           : temperature_objective_normalization;
      // For temperature inversion, objective_normalization = 1/J_ref is a
      // dimensionless rescaling that must also scale B_0 = s I so the first
      // step is invariant to s. For density-field optimization,
      // density_objective_normalization (typically 1e17) rescales the raw
      // physical gradient into O(1) control-space magnitude against B_0 = I;
      // scaling B_0 by 1e17 would cancel that normalization and shrink trial
      // steps by 1e-17.
      const double initial_hessian_scale =
        density_field_optimization_enabled ? 1.0 : objective_normalization;
      auto lbfgs = ROL::makePtr<ROL::lBFGS<double>>(lbfgs_history_size,
                                                     false,
                                                     initial_hessian_scale);
      ROL::Ptr<ROL::Secant<double>> secant = lbfgs;
      ROL::TypeB::LinMoreAlgorithm<double> algorithm(parameters, secant);
      ROLReducedObjective<dim> objective(
        adjoint_manager,
        &lower,
        &upper,
        objective_normalization,
        density_field_optimization_enabled ? 0.0 : initial_temperature_regularization,
        initial_temperature_regularization_temperature_scale,
        initial_temperature_regularization_length_scale,
        l2_gradient_scale,
        [&write_accepted_state](const LinearAlgebra::Vector &control,
                                const double objective_value,
                                const unsigned int accepted_updates)
        {
          write_accepted_state(control, objective_value, accepted_updates);
        },
        density_field_optimization_enabled ? nullptr : &space);
      std::ostringstream output;
      algorithm.run(x, gradient, objective, bounds, output);

      if (trust_region_diagnostics_verbosity > 0)
        this->get_pcout() << "ASPECT_O6_LINMORE_TRACE_BEGIN\n"
                          << output.str()
                          << "ASPECT_O6_LINMORE_TRACE_END" << std::endl;

      // Report callback counts as lifecycle invariants: a cached value/gradient
      // pair should share one forward generation, reverted trials must not
      // silently consume another trajectory, and hessVec must remain unused.
      const auto state = algorithm.getState();
      const unsigned int lbfgs_pairs =
        static_cast<unsigned int>(std::max(0,
                                           static_cast<const ROL::Secant<double> &>(*lbfgs)
                                           .get_state()->current + 1));
      write_accepted_state(x.get_vector(), state->value, objective.accept_updates());
      if (!density_field_optimization_enabled && !optimization_state_directory.empty())
        {
          const std::string vtu_path =
            (state_root / "optimized_initial_temperature.vtu").string();
          adjoint_manager.write_optimized_initial_temperature_vtu(x.get_vector(), vtu_path);
          this->get_pcout() << "ASPECT_O6_STATE action=write_vtu path=" << vtu_path << std::endl;
        }
      this->get_pcout() << "ASPECT_O6_OPTIMIZE iter=" << state->iter
                        << " value=" << state->value
                        << " gnorm=" << state->gnorm
                        << " forward=" << objective.forward_evaluations()
                        << " reverse=" << objective.reverse_evaluations()
                        << " lbfgs_pairs=" << lbfgs_pairs
                        << " update_initial=" << objective.initial_updates()
                        << " update_trial=" << objective.trial_updates()
                        << " update_revert=" << objective.revert_updates()
                        << " update_accept=" << objective.accept_updates()
                        << " precond=" << objective.preconditioner_calls()
                        << " hessvec=" << objective.hessvec_calls()
                        << " inv_hessvec=" << objective.inverse_hessvec_calls()
                        << " cache_hits=" << objective.cache_hits()
                        << " cache_misses=" << objective.cache_misses() << std::endl;

      if (output_verbosity == 0)
        return;

      // A new adapter deliberately cannot reuse the optimizer callback cache.
      // Its value/gradient pair therefore qualifies the final accepted state
      // through an independent forward and reverse evaluation.
      ROLReducedObjective<dim> fresh_objective(
        adjoint_manager,
        nullptr,
        nullptr,
        objective_normalization,
        density_field_optimization_enabled ? 0.0 : initial_temperature_regularization,
        initial_temperature_regularization_temperature_scale,
        initial_temperature_regularization_length_scale,
        l2_gradient_scale,
        {},
        density_field_optimization_enabled ? nullptr : &space);
      ROLReducedL2Vector fresh_gradient(x.get_vector(), mass, control_metric_scale);
      double tolerance = 1e-14;
      const double fresh_value = fresh_objective.value(x, tolerance);
      fresh_objective.gradient(fresh_gradient, x, tolerance);

      const auto *final_gradient =
        dynamic_cast<const ROLReducedL2Vector *>(state->gradientVec.get());
      AssertThrow(final_gradient != nullptr,
                  ExcMessage("Lin-More did not retain an L2 final gradient."));
      ROLReducedL2Vector gradient_difference(final_gradient->get_vector(),
                                             mass,
                                             control_metric_scale);
      gradient_difference.axpy(-1.0, fresh_gradient);
      double local_max_coefficient_difference = 0.0;
      for (const auto index : gradient_difference.get_vector().locally_owned_elements())
        local_max_coefficient_difference =
          std::max(local_max_coefficient_difference,
                   std::abs(gradient_difference.get_vector()[index]));
      const double max_coefficient_difference =
        Utilities::MPI::max(local_max_coefficient_difference,
                            this->get_mpi_communicator());
      const double gradient_relative_difference =
        gradient_difference.norm()
        / std::max(fresh_gradient.norm(), std::numeric_limits<double>::min());
      AssertThrow(gradient_relative_difference <= 1e-11,
                  ExcMessage("The final optimizer gradient differs from a fresh ROL evaluation."));

      // The normalized negative adjoint gradient is the relevant direction
      // for diagnosing a Lin--More stall: its predicted directional
      // derivative is -||g||, so finite forward differences directly reveal
      // whether the remaining descent signal rises above the model's
      // discrete objective noise floor.
      ROLReducedL2Vector direction(fresh_gradient.get_vector(), mass, control_metric_scale);
      const double fresh_gradient_norm = direction.norm();
      AssertThrow(fresh_gradient_norm > 0.0,
                  ExcMessage("The final optimizer point has a zero gradient; "
                             "a directional derivative check is undefined."));
      direction.scale(-1.0 / fresh_gradient_norm);

      double local_maximum_feasible_step = std::numeric_limits<double>::max();
      for (const auto index : direction.get_vector().locally_owned_elements())
        if (direction.get_vector()[index] > 0.0)
          local_maximum_feasible_step =
            std::min(local_maximum_feasible_step,
                     (upper[index] - x.get_vector()[index]) / direction.get_vector()[index]);
        else if (direction.get_vector()[index] < 0.0)
          local_maximum_feasible_step =
            std::min(local_maximum_feasible_step,
                     (lower[index] - x.get_vector()[index]) / direction.get_vector()[index]);
      const double maximum_feasible_step =
        Utilities::MPI::min(local_maximum_feasible_step,
                            this->get_mpi_communicator());
      const double initial_taylor_step =
        std::min(directional_derivative_check_initial_rms_step,
                 0.25 * maximum_feasible_step);
      AssertThrow(initial_taylor_step > 0.0,
                  ExcMessage("The final optimizer point admits no feasible Taylor perturbation."));

      this->get_pcout() << "ASPECT_O6_FRESH_GRADIENT value=" << fresh_value
                        << " relative_l2_difference=" << gradient_relative_difference
                        << " max_coefficient_difference=" << max_coefficient_difference
                        << " norm=" << fresh_gradient_norm
                        << std::endl;

      // The L2 vector dot product gives j'(c)[d]=<grad_L2 j,d>_L2. For a correct
      // discrete adjoint, the Taylor remainder
      //   |j(c+h d)-j(c)-h j'(c)[d]|
      // decreases as O(h^2) while the active bound set remains unchanged.
      const double directional_derivative = fresh_gradient.dot(direction);
      std::vector<double> remainders;
      remainders.reserve(directional_derivative_check_levels);
      for (unsigned int level = 0; level < directional_derivative_check_levels; ++level)
        {
          const double step = std::ldexp(initial_taylor_step,
                                         -static_cast<int>(level));
          ROLReducedL2Vector perturbed(x.get_vector(), mass, control_metric_scale);
          perturbed.axpy(step, direction);
          const double perturbed_value = fresh_objective.value(perturbed, tolerance);
          const double delta = perturbed_value - fresh_value;
          const double linear = step * directional_derivative;
          const double remainder = std::abs(delta - linear);
          remainders.push_back(remainder);
          const double observed_order =
            (level == 0 ? 0.0
             : std::log(remainders[level-1] / remainder) / std::log(2.0));
          this->get_pcout() << "ASPECT_O6_TAYLOR h=" << step
                            << " delta=" << delta
                            << " linear=" << linear
                            << " remainder=" << remainder
                            << " order=" << observed_order << std::endl;
        }
      const unsigned int final_level = directional_derivative_check_levels - 1;
      const double final_observed_order =
        std::log(remainders[final_level-1] / remainders[final_level]) / std::log(2.0);
      this->get_pcout() << "ASPECT_O6_TAYLOR_SUMMARY direction=negative_gradient"
                        << " initial_rms_step=" << initial_taylor_step
                        << " levels=" << directional_derivative_check_levels
                        << " final_order=" << final_observed_order << std::endl;
      AssertThrow(remainders[final_level-1] > remainders[final_level]
                  && final_observed_order >= 1.5,
                  ExcMessage("The final production ROL Taylor check is not second order."));
    }
  }
}

namespace aspect
{
#define INSTANTIATE(dim) template class Adjoint::InitialTemperatureOptimization<dim>;
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}
