/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.
*/

#include <aspect/adjoint/optimization/layered_viscosity_optimization.h>

#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/optimization/rol_vector.h>

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <sstream>
#include <utility>
#include <vector>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    void LayeredViscosityOptimization<dim>::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      {
        prm.enter_subsection("Layered viscosity optimization");
        {
          prm.declare_entry("Optimization algorithm", "L-BFGS",
                            Patterns::Selection("steepest descent|L-BFGS"),
                            "Search-direction algorithm for the scalar controls. "
                            "L-BFGS uses accepted control/gradient pairs and "
                            "Armijo backtracking chooses its step length.");
          prm.declare_entry("Maximum iterations", "1", Patterns::Integer(0));
          prm.declare_entry("Gradient tolerance", "1e-8", Patterns::Double(0.0));
          prm.declare_entry("Initial step length", "0.1", Patterns::Double(0.0));
          prm.declare_entry("Backtracking factor", "0.5", Patterns::Double(0.0, 1.0));
          prm.declare_entry("Armijo constant", "1e-4", Patterns::Double(0.0, 1.0));
          prm.declare_entry("Lower log10 viscosity bound", "18", Patterns::Double());
          prm.declare_entry("Upper log10 viscosity bound", "24", Patterns::Double());
          prm.declare_entry("Maximum backtracking steps", "8", Patterns::Integer(0));
          prm.declare_entry("L-BFGS history size", "5", Patterns::Integer(1));
          prm.declare_entry("Adjacent-layer smoothness weights", "", Patterns::Anything(),
                            "Optional comma-separated nonnegative weights w_i for the "
                            "quadratic penalty 0.5 sum_i w_i (q_{i+1}-q_i)^2. "
                            "When supplied, it must have one fewer entry than the "
                            "viscosity-control vector. Set a weight to zero across a "
                            "physical discontinuity that should not be smoothed.");
          prm.declare_entry("Prior viscosity weight", "0", Patterns::Double(0.0),
                            "Weight lambda of the optional quadratic prior "
                            "0.5 lambda sum_i (q_i-q_prior,i)^2.");
          prm.declare_entry("Prior log10 viscosities", "", Patterns::Anything(),
                            "Optional comma-separated q_prior vector for Prior viscosity "
                            "weight. It must have the same length as the viscosity-control "
                            "vector when the prior weight is nonzero.");
          prm.declare_entry("Optimization state file", "", Patterns::Anything(),
                            "Optional path for an atomically written L-BFGS restart state. "
                            "The state contains the controls, reduced objective, gradient, "
                            "accepted curvature pairs, completed iteration count, and the "
                            "last accepted line-search step length.");
          prm.declare_entry("Resume optimization state", "false", Patterns::Bool(),
                            "Load the L-BFGS state from Optimization state file instead of "
                            "re-evaluating the initial control. The material-model controls "
                            "in this input file must equal the controls stored in that state.");
          prm.declare_entry("Joint density RMS step", "5", Patterns::Double(0.0),
                            "RMS size in kg/m^3 of the density-field component of one "
                            "unit joint steepest-descent step. Used only when Solve mode "
                            "is joint density viscosity optimize.");
          prm.declare_entry("Joint optimization state directory", "", Patterns::Anything(),
                            "Optional directory for atomically published accepted states of "
                            "the joint density-viscosity optimization. A state contains the "
                            "five viscosity controls, the distributed density correction, "
                            "the completed accepted-update count, and the next Armijo step. "
                            "Only the most recent complete state is retained.");
          prm.declare_entry("Resume joint optimization state", "false", Patterns::Bool(),
                            "Resume joint density-viscosity optimization from the latest "
                            "accepted state in Joint optimization state directory. The same "
                            "mesh and MPI rank count are required.");
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();
    }

    template <int dim>
    void LayeredViscosityOptimization<dim>::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      {
        optimization_enabled = (prm.get("Solve mode") == "layered viscosity optimize");
        joint_density_viscosity_optimization_enabled =
          (prm.get("Solve mode") == "joint density viscosity optimize");
        prm.enter_subsection("Layered viscosity optimization");
        {
          optimization_algorithm = prm.get("Optimization algorithm");
          maximum_iterations = prm.get_integer("Maximum iterations");
          gradient_tolerance = prm.get_double("Gradient tolerance");
          initial_step_length = prm.get_double("Initial step length");
          backtracking_factor = prm.get_double("Backtracking factor");
          armijo_constant = prm.get_double("Armijo constant");
          lower_bound = prm.get_double("Lower log10 viscosity bound");
          upper_bound = prm.get_double("Upper log10 viscosity bound");
          maximum_backtracking_steps = prm.get_integer("Maximum backtracking steps");
          lbfgs_history_size = prm.get_integer("L-BFGS history size");
          const std::string smoothness_weights = prm.get("Adjacent-layer smoothness weights");
          adjacent_layer_smoothness_weights =
            smoothness_weights.empty()
            ? std::vector<double>()
            : Utilities::string_to_double(Utilities::split_string_list(smoothness_weights));
          prior_viscosity_weight = prm.get_double("Prior viscosity weight");
          const std::string prior_viscosities = prm.get("Prior log10 viscosities");
          prior_log10_viscosities =
            prior_viscosities.empty()
            ? std::vector<double>()
            : Utilities::string_to_double(Utilities::split_string_list(prior_viscosities));
          optimization_state_file = prm.get("Optimization state file");
          resume_optimization_state = prm.get_bool("Resume optimization state");
          joint_density_rms_step = prm.get_double("Joint density RMS step");
          joint_optimization_state_directory = prm.get("Joint optimization state directory");
          resume_joint_optimization_state = prm.get_bool("Resume joint optimization state");
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();
      AssertThrow(lower_bound < upper_bound,
                  ExcMessage("Layered-viscosity lower bound must be smaller than upper bound."));
      AssertThrow(backtracking_factor > 0.0 && backtracking_factor < 1.0,
                  ExcMessage("Layered-viscosity backtracking factor must lie in (0,1)."));
      AssertThrow(!resume_optimization_state || !optimization_state_file.empty(),
                  ExcMessage("Resuming layered-viscosity optimization requires an Optimization state file."));
      AssertThrow(!resume_joint_optimization_state || !joint_optimization_state_directory.empty(),
                  ExcMessage("Resuming joint density-viscosity optimization requires a "
                             "Joint optimization state directory."));
      for (const double weight : adjacent_layer_smoothness_weights)
        AssertThrow(weight >= 0.0,
                    ExcMessage("Adjacent-layer smoothness weights must be nonnegative."));
    }

    template <int dim>
    bool LayeredViscosityOptimization<dim>::enabled() const { return optimization_enabled; }

    template <int dim>
    bool
    LayeredViscosityOptimization<dim>::joint_density_viscosity_enabled() const
    {
      return joint_density_viscosity_optimization_enabled;
    }

    template <int dim>
    void
    LayeredViscosityOptimization<dim>::run_joint_density_viscosity(
      Manager<dim> &manager) const
    {
      AssertThrow(joint_density_viscosity_optimization_enabled
                  && manager.has_optimization_initial_state(),
                  ExcMessage("Joint density-viscosity optimization requires a captured baseline."));
      AssertThrow(adjacent_layer_smoothness_weights.empty()
                  && prior_viscosity_weight == 0.0,
                  ExcMessage("The joint density-viscosity pilot currently supports the "
                             "density-field prior only; disable layered-viscosity priors."));
      AssertThrow(!resume_optimization_state,
                  ExcMessage("Use Resume joint optimization state, rather than Resume optimization "
                             "state, for a joint density-viscosity optimization."));

      const auto &density_space = manager.get_density_field_control_space();
      const auto density_mass = density_space.mass_matrix();
      const double density_volume = density_space.control_domain_volume();
      AssertThrow(density_volume > 0.0, ExcInternalError());
      const auto density_bounds = manager.density_field_control_physical_bounds(-300.0, 300.0);

      std::vector<double> viscosity = manager.layered_viscosity_controls();
      LinearAlgebra::Vector density(density_space.locally_owned_control_dofs(),
                                    this->get_mpi_communicator());
      density = 0.0;
      double next_step = initial_step_length;

      // A joint state is deliberately a rank-local payload set, rather than a
      // root-gathered vector: the density control has tens of millions of
      // entries. The `latest` marker is published only after every payload and
      // the metadata have been committed, so a walltime kill can at most leave
      // an orphaned generation. Restart therefore always sees an accepted,
      // complete control pair, never a line-search trial.
      const MPI_Comm communicator = this->get_mpi_communicator();
      const unsigned int rank = dealii::Utilities::MPI::this_mpi_process(communicator);
      const unsigned int n_ranks = dealii::Utilities::MPI::n_mpi_processes(communicator);
      const bool is_root = rank == 0;
      const std::filesystem::path state_root(joint_optimization_state_directory);
      const auto rank_filename = [](const unsigned int payload_rank)
      {
        std::ostringstream name;
        name << "density_rank_" << std::setw(5) << std::setfill('0') << payload_rank << ".bin";
        return name.str();
      };
      unsigned int latest_state_generation = 0;
      unsigned int completed_iterations = 0;

      const auto write_accepted_state = [&](const double objective_value)
      {
        if (joint_optimization_state_directory.empty())
          return;

        unsigned int generation = latest_state_generation + 1;
        if (is_root)
          {
            std::error_code error;
            while (std::filesystem::exists(state_root / ("generation_" + std::to_string(generation)), error)
                   || std::filesystem::exists(state_root / (".generation_" + std::to_string(generation) + ".tmp"), error))
              {
                AssertThrow(!error, ExcMessage("Could not inspect joint optimization-state generations."));
                ++generation;
              }
            AssertThrow(!error, ExcMessage("Could not inspect joint optimization-state generations."));
          }
        MPI_Bcast(&generation, 1, MPI_UNSIGNED, 0, communicator);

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
                throw std::runtime_error("could not create joint optimization-state directory");
              std::filesystem::remove_all(temporary_directory, error);
              if (error)
                throw std::runtime_error("could not remove stale temporary joint optimization state");
              std::filesystem::create_directory(temporary_directory, error);
              if (error)
                throw std::runtime_error("could not create temporary joint optimization state");
            }
          catch (const std::exception &)
            {
              setup_is_valid = 0;
            }
        MPI_Bcast(&setup_is_valid, 1, MPI_INT, 0, communicator);
        AssertThrow(setup_is_valid == 1,
                    ExcMessage("Could not create a joint optimization-state generation."));
        MPI_Barrier(communicator);

        int local_payload_is_valid = 1;
        try
          {
            std::ofstream payload(temporary_directory / rank_filename(rank),
                                  std::ios::binary | std::ios::trunc);
            constexpr std::uint64_t magic = 0x4a44565354415445ULL;
            const std::uint64_t stored_generation = generation;
            const std::uint64_t stored_count = density.locally_owned_size();
            payload.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
            payload.write(reinterpret_cast<const char *>(&stored_generation), sizeof(stored_generation));
            payload.write(reinterpret_cast<const char *>(&stored_count), sizeof(stored_count));
            for (const auto index : density.locally_owned_elements())
              {
                const std::uint64_t stored_index = index;
                const double value = density[index];
                payload.write(reinterpret_cast<const char *>(&stored_index), sizeof(stored_index));
                payload.write(reinterpret_cast<const char *>(&value), sizeof(value));
              }
            payload.close();
            if (!payload)
              throw std::runtime_error("could not finish rank-local joint optimization-state payload");
          }
        catch (const std::exception &)
          {
            local_payload_is_valid = 0;
          }
        const int payloads_are_valid = dealii::Utilities::MPI::min(local_payload_is_valid, communicator);
        AssertThrow(payloads_are_valid == 1,
                    ExcMessage("Could not write every rank-local joint optimization-state payload."));
        MPI_Barrier(communicator);

        int publication_is_valid = 1;
        if (is_root)
          try
            {
              std::ofstream metadata(temporary_directory / "metadata");
              metadata << "ASPECT_JOINT_DENSITY_VISCOSITY_STATE 1\n"
                       << "mpi_ranks " << n_ranks << '\n'
                       << "global_density_size " << density.size() << '\n'
                       << "viscosity_control " << viscosity.size();
              for (const double control : viscosity)
                metadata << ' ' << std::setprecision(17) << control;
              metadata << '\n'
                       << "objective " << std::setprecision(17) << objective_value << '\n'
                       << "completed_iterations " << completed_iterations << '\n'
                       << "next_step " << std::setprecision(17) << next_step << "\nend\n";
              metadata.close();
              if (!metadata)
                throw std::runtime_error("could not write joint optimization-state metadata");
              std::error_code error;
              std::filesystem::rename(temporary_directory, committed_directory, error);
              if (error)
                throw std::runtime_error("could not commit joint optimization-state generation");
              const std::filesystem::path temporary_latest = state_root / ".latest.tmp";
              std::ofstream latest(temporary_latest);
              latest << "generation " << generation << '\n';
              latest.close();
              if (!latest)
                throw std::runtime_error("could not write joint optimization-state latest marker");
              std::filesystem::rename(temporary_latest, state_root / "latest", error);
              if (error)
                throw std::runtime_error("could not publish joint optimization-state latest marker");
            }
          catch (const std::exception &)
            {
              publication_is_valid = 0;
            }
        MPI_Bcast(&publication_is_valid, 1, MPI_INT, 0, communicator);
        AssertThrow(publication_is_valid == 1,
                    ExcMessage("Could not publish joint density-viscosity optimization state."));
        latest_state_generation = generation;
        MPI_Barrier(communicator);

        // Old committed generations are no longer needed after `latest` is
        // durable. Failure to clean them is harmless: a subsequent save will
        // retry, and the newest state remains valid.
        if (is_root)
          {
            std::error_code error;
            for (const auto &entry : std::filesystem::directory_iterator(state_root, error))
              if (!error && entry.is_directory()
                  && entry.path() != committed_directory
                  && entry.path().filename().string().rfind("generation_", 0) == 0)
                std::filesystem::remove_all(entry.path(), error);
          }
        MPI_Barrier(communicator);
        this->get_pcout() << "ASPECT_JOINT_DENSITY_VISCOSITY_STATE action=write generation="
                          << generation << " objective=" << std::setprecision(17) << objective_value
                          << " completed_iterations=" << completed_iterations
                          << " next_step=" << next_step
                          << " directory=" << joint_optimization_state_directory << std::endl;
      };

      const auto read_latest_state = [&]()
      {
        int metadata_is_valid = 1;
        unsigned int generation = 0;
        std::uint64_t global_density_size = 0;
        std::vector<double> restored_viscosity;
        double restored_next_step = 0.0;
        unsigned int restored_completed_iterations = 0;
        if (is_root)
          try
            {
              std::ifstream latest(state_root / "latest");
              std::string label;
              if (!(latest >> label >> generation) || label != "generation")
                throw std::runtime_error("missing latest generation marker");
              std::ifstream metadata(state_root / ("generation_" + std::to_string(generation)) / "metadata");
              unsigned int version = 0, stored_ranks = 0, stored_viscosity_size = 0;
              if (!(metadata >> label >> version)
                  || label != "ASPECT_JOINT_DENSITY_VISCOSITY_STATE" || version != 1
                  || !(metadata >> label >> stored_ranks) || label != "mpi_ranks" || stored_ranks != n_ranks
                  || !(metadata >> label >> global_density_size) || label != "global_density_size"
                  || global_density_size != density.size()
                  || !(metadata >> label >> stored_viscosity_size) || label != "viscosity_control")
                throw std::runtime_error("incompatible joint optimization-state metadata");
              restored_viscosity.resize(stored_viscosity_size);
              for (double &control : restored_viscosity)
                if (!(metadata >> control))
                  throw std::runtime_error("truncated joint viscosity controls");
              double ignored_objective = 0.0;
              if (!(metadata >> label >> ignored_objective) || label != "objective"
                  || !(metadata >> label >> restored_completed_iterations) || label != "completed_iterations"
                  || !(metadata >> label >> restored_next_step) || label != "next_step"
                  || restored_next_step <= 0.0
                  || !(metadata >> label) || label != "end")
                throw std::runtime_error("truncated joint optimization-state metadata");
            }
          catch (const std::exception &exception)
            {
              metadata_is_valid = 0;
              this->get_pcout() << "ASPECT_JOINT_DENSITY_VISCOSITY_STATE action=read_failed reason="
                                << exception.what() << std::endl;
            }
        MPI_Bcast(&metadata_is_valid, 1, MPI_INT, 0, communicator);
        AssertThrow(metadata_is_valid == 1,
                    ExcMessage("Could not read a valid joint density-viscosity optimization state."));
        MPI_Bcast(&generation, 1, MPI_UNSIGNED, 0, communicator);
        MPI_Bcast(&restored_completed_iterations, 1, MPI_UNSIGNED, 0, communicator);
        MPI_Bcast(&restored_next_step, 1, MPI_DOUBLE, 0, communicator);
        unsigned int viscosity_size = is_root ? restored_viscosity.size() : 0;
        MPI_Bcast(&viscosity_size, 1, MPI_UNSIGNED, 0, communicator);
        if (!is_root)
          restored_viscosity.resize(viscosity_size);
        if (viscosity_size > 0)
          MPI_Bcast(restored_viscosity.data(), viscosity_size, MPI_DOUBLE, 0, communicator);
        AssertThrow(restored_viscosity.size() == viscosity.size(),
                    ExcMessage("Joint optimization state has incompatible viscosity-control dimensions."));

        int payload_is_valid = 1;
        LinearAlgebra::Vector restored_density(density);
        restored_density = 0.0;
        try
          {
            std::ifstream payload(state_root / ("generation_" + std::to_string(generation))
                                  / rank_filename(rank), std::ios::binary);
            constexpr std::uint64_t magic = 0x4a44565354415445ULL;
            std::uint64_t file_magic = 0, payload_generation = 0, stored_count = 0;
            if (!payload.read(reinterpret_cast<char *>(&file_magic), sizeof(file_magic))
                || !payload.read(reinterpret_cast<char *>(&payload_generation), sizeof(payload_generation))
                || !payload.read(reinterpret_cast<char *>(&stored_count), sizeof(stored_count))
                || file_magic != magic || payload_generation != generation
                || stored_count != restored_density.locally_owned_size())
              throw std::runtime_error("invalid rank-local joint optimization-state payload");
            for (std::uint64_t entry = 0; entry < stored_count; ++entry)
              {
                std::uint64_t stored_index = 0;
                double value = 0.0;
                if (!payload.read(reinterpret_cast<char *>(&stored_index), sizeof(stored_index))
                    || !payload.read(reinterpret_cast<char *>(&value), sizeof(value))
                    || !restored_density.locally_owned_elements().is_element(stored_index))
                  throw std::runtime_error("invalid joint density-control index in payload");
                restored_density[stored_index] = value;
              }
            restored_density.compress(dealii::VectorOperation::insert);
          }
        catch (const std::exception &)
          {
            payload_is_valid = 0;
          }
        const int payloads_are_valid = dealii::Utilities::MPI::min(payload_is_valid, communicator);
        AssertThrow(payloads_are_valid == 1,
                    ExcMessage("Could not read every rank-local joint optimization-state payload."));
        viscosity = std::move(restored_viscosity);
        density = std::move(restored_density);
        latest_state_generation = generation;
        completed_iterations = restored_completed_iterations;
        next_step = restored_next_step;
        this->get_pcout() << "ASPECT_JOINT_DENSITY_VISCOSITY_STATE action=read generation="
                          << generation << " completed_iterations=" << completed_iterations
                          << " next_step=" << next_step
                          << " directory=" << joint_optimization_state_directory << std::endl;
      };

      if (resume_joint_optimization_state)
        read_latest_state();
      else
        write_accepted_state(/* objective is not yet evaluated */ 0.0);

      this->get_pcout() << "ASPECT_JOINT_DENSITY_VISCOSITY_BEGIN controls="
                        << viscosity.size()
                        << " density_rms_step=" << joint_density_rms_step
                        << " viscosity_step=" << initial_step_length
                        << " maximum_iterations=" << maximum_iterations << std::endl;

      for (unsigned int local_iteration = 0; local_iteration < maximum_iterations; ++local_iteration)
        {
          const unsigned int iteration = completed_iterations;
          auto evaluation =
            manager.evaluate_joint_density_viscosity_control(viscosity, density);
          const double value = std::get<0>(evaluation);
          const std::vector<double> viscosity_gradient = std::get<1>(evaluation);
          const LinearAlgebra::Vector density_gradient = std::get<2>(evaluation);

          double viscosity_gradient_norm_sq = 0.0;
          for (const double entry : viscosity_gradient)
            viscosity_gradient_norm_sq += entry * entry;
          const double viscosity_gradient_norm = std::sqrt(viscosity_gradient_norm_sq);
          ROLReducedL2Vector density_gradient_metric(density_gradient, density_mass, 1.0);
          const double density_gradient_norm = density_gradient_metric.norm();

          this->get_pcout() << "ASPECT_JOINT_DENSITY_VISCOSITY_GRADIENT iter="
                            << iteration << " value=" << std::setprecision(17) << value
                            << " viscosity_gradient_norm=" << viscosity_gradient_norm
                            << " density_gradient_rms="
                            << density_gradient_norm / std::sqrt(density_volume)
                            << std::endl;

          if (viscosity_gradient_norm <= gradient_tolerance
              && density_gradient_norm / std::sqrt(density_volume) <= gradient_tolerance)
            break;

          std::vector<double> viscosity_direction(viscosity_gradient);
          if (viscosity_gradient_norm > 0.0)
            for (double &entry : viscosity_direction)
              entry /= -viscosity_gradient_norm;

          ROLReducedL2Vector density_direction(density_gradient, density_mass, 1.0);
          if (density_gradient_norm > 0.0)
            density_direction.scale(-1.0 / density_gradient_norm);
          else
            density_direction.setScalar(0.0);

          const double directional_derivative =
            -initial_step_length * viscosity_gradient_norm
            -joint_density_rms_step * std::sqrt(density_volume) * density_gradient_norm;
          AssertThrow(directional_derivative < 0.0,
                      ExcMessage("Joint density-viscosity direction is not descending."));

          bool accepted = false;
          double step = next_step;
          for (unsigned int trial = 0; trial <= maximum_backtracking_steps; ++trial)
            {
              std::vector<double> candidate_viscosity(viscosity);
              for (unsigned int i = 0; i < candidate_viscosity.size(); ++i)
                candidate_viscosity[i] =
                  std::max(lower_bound,
                           std::min(upper_bound,
                                    viscosity[i] + step * initial_step_length * viscosity_direction[i]));

              LinearAlgebra::Vector candidate_density(density);
              const double density_step =
                step * joint_density_rms_step * std::sqrt(density_volume);
              candidate_density.add(density_step, density_direction.get_vector());
              for (const auto index : candidate_density.locally_owned_elements())
                {
                  const double candidate_value = candidate_density[index];
                  candidate_density[index] =
                    std::max(density_bounds.first[index],
                             std::min(density_bounds.second[index], candidate_value));
                }
              candidate_density.compress(dealii::VectorOperation::insert);

              auto candidate_evaluation =
                manager.evaluate_joint_density_viscosity_control(candidate_viscosity,
                                                                  candidate_density);
              const double candidate_value = std::get<0>(candidate_evaluation);
              this->get_pcout() << "ASPECT_JOINT_DENSITY_VISCOSITY_TRIAL iter="
                                << iteration << " trial=" << trial
                                << " step=" << step << " value=" << candidate_value
                                << " armijo_rhs="
                                << value + armijo_constant * step * directional_derivative
                                << std::endl;
              if (candidate_value <= value + armijo_constant * step * directional_derivative)
                {
                  viscosity = std::move(candidate_viscosity);
                  density = std::move(candidate_density);
                  next_step = step;
                  accepted = true;
                  this->get_pcout() << "ASPECT_JOINT_DENSITY_VISCOSITY_ACCEPT iter="
                                    << iteration << " value=" << candidate_value
                                    << " step=" << step << " viscosities=";
                  for (unsigned int i = 0; i < viscosity.size(); ++i)
                    this->get_pcout() << (i == 0 ? "" : ",") << viscosity[i];
                  this->get_pcout() << std::endl;
                  ++completed_iterations;
                  write_accepted_state(candidate_value);
                  break;
                }
              step *= backtracking_factor;
            }

          if (!accepted)
            {
              // The last rejected trial is still installed in the simulator.
              // Restore the last accepted pair before returning to ASPECT.
              manager.evaluate_joint_density_viscosity_control(viscosity, density);
              this->get_pcout() << "ASPECT_JOINT_DENSITY_VISCOSITY_STOP iter="
                                << iteration << " reason=line_search_failed" << std::endl;
              break;
            }
        }

      // Reinstall the accepted pair even if the final iteration stopped on a
      // gradient tolerance, so ordinary ASPECT output represents the result.
      const auto final_evaluation =
        manager.evaluate_joint_density_viscosity_control(viscosity, density);
      this->get_pcout() << "ASPECT_JOINT_DENSITY_VISCOSITY_FINAL value="
                        << std::setprecision(17) << std::get<0>(final_evaluation)
                        << " viscosities=";
      for (unsigned int i = 0; i < viscosity.size(); ++i)
        this->get_pcout() << (i == 0 ? "" : ",") << viscosity[i];
      this->get_pcout() << std::endl;
    }

    template <int dim>
    void LayeredViscosityOptimization<dim>::run(Manager<dim> &manager) const
    {
      AssertThrow(optimization_enabled && manager.has_optimization_initial_state(),
                  ExcMessage("Layered-viscosity optimization requires a captured baseline."));

      struct CurvaturePair
      {
        std::vector<double> s;
        std::vector<double> y;
        double rho;
      };
      std::deque<CurvaturePair> history;
      std::vector<double> control = manager.layered_viscosity_controls();
      double value = 0.0;
      std::vector<double> gradient;
      unsigned int completed_iterations = 0;
      // Each accepted Armijo step becomes the starting step for the following
      // iteration. Persist it so a walltime-bounded continuation preserves
      // the same line-search policy.
      double next_initial_step_length = initial_step_length;
      const MPI_Comm communicator = this->get_mpi_communicator();
      const bool is_root = (dealii::Utilities::MPI::this_mpi_process(communicator) == 0);

      AssertThrow(adjacent_layer_smoothness_weights.empty()
                  || adjacent_layer_smoothness_weights.size() + 1 == control.size(),
                  ExcMessage("Adjacent-layer smoothness weights must be empty or have "
                             "one fewer entry than the viscosity-control vector."));
      AssertThrow(prior_viscosity_weight == 0.0
                  || prior_log10_viscosities.size() == control.size(),
                  ExcMessage("A nonzero Prior viscosity weight requires one Prior log10 "
                             "viscosity for every control."));

      struct RegularizedEvaluation
      {
        double geoid_value = 0.0;
        double smoothness_value = 0.0;
        double prior_value = 0.0;
        std::vector<double> gradient;

        double value() const
        {
          return geoid_value + smoothness_value + prior_value;
        }
      };

      const auto evaluate = [&](const std::vector<double> &candidate)
      {
        const auto geoid_evaluation = manager.evaluate_layered_viscosity_control(candidate);
        RegularizedEvaluation result;
        result.geoid_value = geoid_evaluation.first;
        result.gradient = geoid_evaluation.second;

        for (unsigned int i = 0; i + 1 < candidate.size(); ++i)
          if (!adjacent_layer_smoothness_weights.empty())
            {
              const double difference = candidate[i + 1] - candidate[i];
              const double weight = adjacent_layer_smoothness_weights[i];
              result.smoothness_value += 0.5 * weight * difference * difference;
              result.gradient[i] -= weight * difference;
              result.gradient[i + 1] += weight * difference;
            }

        if (prior_viscosity_weight > 0.0)
          for (unsigned int i = 0; i < candidate.size(); ++i)
            {
              const double difference = candidate[i] - prior_log10_viscosities[i];
              result.prior_value += 0.5 * prior_viscosity_weight * difference * difference;
              result.gradient[i] += prior_viscosity_weight * difference;
            }

        this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_REGULARIZATION geoid="
                          << std::setprecision(17) << result.geoid_value
                          << " smoothness=" << result.smoothness_value
                          << " prior=" << result.prior_value
                          << " total=" << result.value() << std::endl;
        return result;
      };

      const auto write_vector = [](std::ostream &stream,
                                   const std::string &label,
                                   const std::vector<double> &entries)
      {
        stream << label << ' ' << entries.size();
        for (const double entry : entries)
          stream << ' ' << std::setprecision(17) << entry;
        stream << '\n';
      };

      const auto save_state = [&]()
      {
        if (optimization_state_file.empty() || !is_root)
          return;

        const std::string temporary_file = optimization_state_file + ".tmp";
        std::ofstream stream(temporary_file, std::ios::out | std::ios::trunc);
        AssertThrow(stream,
                    ExcMessage("Could not open layered-viscosity optimization state file <"
                               + temporary_file + "> for writing."));
        stream << "ASPECT_LAYERED_VISCOSITY_LBFGS_STATE 1\n";
        write_vector(stream, "control", control);
        stream << "value " << std::setprecision(17) << value << '\n';
        write_vector(stream, "gradient", gradient);
        stream << "history " << history.size() << '\n';
        for (const CurvaturePair &pair : history)
          {
            stream << "pair\n";
            write_vector(stream, "s", pair.s);
            write_vector(stream, "y", pair.y);
            stream << "rho " << std::setprecision(17) << pair.rho << '\n';
          }
        stream << "completed_iterations " << completed_iterations << '\n';
        stream << "next_initial_step_length " << std::setprecision(17)
               << next_initial_step_length << "\nend\n";
        stream.close();
        AssertThrow(stream,
                    ExcMessage("Could not finish writing layered-viscosity optimization state file <"
                               + temporary_file + ">."));
        AssertThrow(std::rename(temporary_file.c_str(), optimization_state_file.c_str()) == 0,
                    ExcMessage("Could not atomically install layered-viscosity optimization state file <"
                               + optimization_state_file + ">."));
        this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_STATE action=write completed_iterations="
                          << completed_iterations << " history_pairs=" << history.size()
                          << " next_initial_step_length=" << next_initial_step_length
                          << " file=" << optimization_state_file << std::endl;
      };

      if (resume_optimization_state)
        {
          int valid_state = 1;
          if (is_root)
            try
              {
                std::ifstream stream(optimization_state_file);
                if (!stream)
                  throw std::runtime_error("could not open state file");
                std::string label;
                unsigned int version = 0;
                if (!(stream >> label >> version)
                    || label != "ASPECT_LAYERED_VISCOSITY_LBFGS_STATE" || version != 1)
                  throw std::runtime_error("unrecognized state-file header");
                const auto read_vector = [&stream](const std::string &expected_label)
                {
                  std::string vector_label;
                  unsigned int size = 0;
                  if (!(stream >> vector_label >> size) || vector_label != expected_label)
                    throw std::runtime_error("missing " + expected_label + " vector");
                  std::vector<double> result(size);
                  for (double &entry : result)
                    if (!(stream >> entry))
                      throw std::runtime_error("truncated " + expected_label + " vector");
                  return result;
                };
                control = read_vector("control");
                if (!(stream >> label >> value) || label != "value")
                  throw std::runtime_error("missing objective value");
                gradient = read_vector("gradient");
                unsigned int number_of_pairs = 0;
                if (!(stream >> label >> number_of_pairs) || label != "history")
                  throw std::runtime_error("missing curvature-pair count");
                history.clear();
                for (unsigned int pair_index = 0; pair_index < number_of_pairs; ++pair_index)
                  {
                    if (!(stream >> label) || label != "pair")
                      throw std::runtime_error("missing curvature pair");
                    CurvaturePair pair;
                    pair.s = read_vector("s");
                    pair.y = read_vector("y");
                    if (!(stream >> label >> pair.rho) || label != "rho")
                      throw std::runtime_error("missing curvature-pair rho");
                    history.push_back(std::move(pair));
                  }
                if (!(stream >> label >> completed_iterations) || label != "completed_iterations")
                  throw std::runtime_error("missing completed iteration count");
                if (!(stream >> label))
                  throw std::runtime_error("missing state-file terminator");
                if (label == "next_initial_step_length")
                  {
                    if (!(stream >> next_initial_step_length) || next_initial_step_length <= 0.0)
                      throw std::runtime_error("invalid next initial step length");
                    if (!(stream >> label))
                      throw std::runtime_error("missing state-file terminator");
                  }
                if (label != "end")
                  throw std::runtime_error("missing state-file terminator");
              }
            catch (const std::exception &exception)
              {
                valid_state = 0;
                this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_STATE action=read_failed reason="
                                  << exception.what() << std::endl;
              }
          MPI_Bcast(&valid_state, 1, MPI_INT, 0, communicator);
          AssertThrow(valid_state == 1,
                      ExcMessage("Could not read a valid layered-viscosity optimization state file."));

          const auto broadcast_vector = [communicator, is_root](std::vector<double> &entries)
          {
            unsigned int size = is_root ? entries.size() : 0;
            MPI_Bcast(&size, 1, MPI_UNSIGNED, 0, communicator);
            if (!is_root)
              entries.resize(size);
            if (size > 0)
              MPI_Bcast(entries.data(), size, MPI_DOUBLE, 0, communicator);
          };
          broadcast_vector(control);
          MPI_Bcast(&value, 1, MPI_DOUBLE, 0, communicator);
          broadcast_vector(gradient);
          unsigned int number_of_pairs = is_root ? history.size() : 0;
          MPI_Bcast(&number_of_pairs, 1, MPI_UNSIGNED, 0, communicator);
          if (!is_root)
            history.resize(number_of_pairs);
          for (CurvaturePair &pair : history)
            {
              broadcast_vector(pair.s);
              broadcast_vector(pair.y);
              MPI_Bcast(&pair.rho, 1, MPI_DOUBLE, 0, communicator);
            }
          MPI_Bcast(&completed_iterations, 1, MPI_UNSIGNED, 0, communicator);
          MPI_Bcast(&next_initial_step_length, 1, MPI_DOUBLE, 0, communicator);

          const std::vector<double> input_control = manager.layered_viscosity_controls();
          AssertThrow(control.size() == input_control.size() && gradient.size() == control.size(),
                      ExcMessage("Layered-viscosity optimization state has incompatible control dimensions."));
          AssertThrow(history.size() <= lbfgs_history_size,
                      ExcMessage("Layered-viscosity optimization state has more curvature pairs than requested."));
          for (unsigned int i = 0; i < control.size(); ++i)
            AssertThrow(std::abs(control[i] - input_control[i]) <= 1e-12,
                        ExcMessage("Material-model controls in the input file do not match the "
                                   "layered-viscosity optimization state."));
          this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_STATE action=read completed_iterations="
                            << completed_iterations << " history_pairs=" << history.size()
                            << " next_initial_step_length=" << next_initial_step_length
                            << " file=" << optimization_state_file << std::endl;
        }
      else
        {
          const RegularizedEvaluation evaluation = evaluate(control);
          value = evaluation.value();
          gradient = evaluation.gradient;
          save_state();
        }

      const auto dot = [](const std::vector<double> &left,
                          const std::vector<double> &right)
      {
        AssertDimension(left.size(), right.size());
        double result = 0.0;
        for (unsigned int i = 0; i < left.size(); ++i)
          result += left[i] * right[i];
        return result;
      };

      for (unsigned int local_iteration = 0; local_iteration < maximum_iterations; ++local_iteration)
        {
          const unsigned int iteration = completed_iterations;
          double squared_norm = 0.0;
          for (const double entry : gradient) squared_norm += entry * entry;
          const double gradient_norm = std::sqrt(squared_norm);
          this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_OPTIMIZATION iter=" << iteration
                            << " value=" << std::setprecision(17) << value
                            << " gnorm=" << gradient_norm << std::endl;
          if (gradient_norm <= gradient_tolerance)
            break;

          std::vector<double> direction(gradient.size());
          bool used_lbfgs_direction = false;
          if (optimization_algorithm == "L-BFGS" && !history.empty())
            {
              // Standard L-BFGS two-loop recursion for H_k * gradient.
              std::vector<double> q = gradient;
              std::vector<double> alpha(history.size());
              for (unsigned int offset = 0; offset < history.size(); ++offset)
                {
                  const unsigned int index = history.size() - 1 - offset;
                  alpha[index] = history[index].rho * dot(history[index].s, q);
                  for (unsigned int i = 0; i < q.size(); ++i)
                    q[i] -= alpha[index] * history[index].y[i];
                }

              const CurvaturePair &last_pair = history.back();
              const double yy = dot(last_pair.y, last_pair.y);
              const double gamma = yy > 0.0 ? dot(last_pair.s, last_pair.y) / yy : 1.0;
              std::vector<double> r(q);
              for (double &entry : r)
                entry *= gamma;
              for (unsigned int index = 0; index < history.size(); ++index)
                {
                  const double beta = history[index].rho * dot(history[index].y, r);
                  for (unsigned int i = 0; i < r.size(); ++i)
                    r[i] += history[index].s[i] * (alpha[index] - beta);
                }
              for (unsigned int i = 0; i < direction.size(); ++i)
                direction[i] = -r[i];
              used_lbfgs_direction = true;
            }
          else
            for (unsigned int i = 0; i < direction.size(); ++i)
              direction[i] = -gradient[i];

          // Bounds are inactive in the present cases. If a numerically bad
          // secant update produces a non-descent direction, discard its
          // history and take the guaranteed descent direction instead.
          if (dot(gradient, direction) >= 0.0)
            {
              history.clear();
              used_lbfgs_direction = false;
              for (unsigned int i = 0; i < direction.size(); ++i)
                direction[i] = -gradient[i];
            }
          const double direction_norm = std::sqrt(dot(direction, direction));
          AssertThrow(direction_norm > 0.0,
                      ExcMessage("Layered-viscosity optimizer produced a zero search direction."));
          for (double &entry : direction)
            entry /= direction_norm;
          this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_LBFGS iter=" << iteration
                            << " history_pairs=" << history.size()
                            << " direction=" << (used_lbfgs_direction ? "lbfgs" : "steepest-descent")
                            << std::endl;
          double step = next_initial_step_length;
          bool accepted = false;
          for (unsigned int trial = 0; trial <= maximum_backtracking_steps; ++trial)
            {
              std::vector<double> candidate(control);
              for (unsigned int i = 0; i < candidate.size(); ++i)
                candidate[i] = std::max(lower_bound, std::min(upper_bound,
                                                               control[i] + step * direction[i]));
              double projected_directional_derivative = 0.0;
              for (unsigned int i = 0; i < candidate.size(); ++i)
                projected_directional_derivative += gradient[i] * (candidate[i] - control[i]);
              if (projected_directional_derivative >= 0.0)
                break;
              const RegularizedEvaluation candidate_evaluation = evaluate(candidate);
              if (candidate_evaluation.value() <= value + armijo_constant * projected_directional_derivative)
                {
                  if (optimization_algorithm == "L-BFGS")
                    {
                      CurvaturePair pair;
                      pair.s.resize(control.size());
                      pair.y.resize(control.size());
                      for (unsigned int i = 0; i < control.size(); ++i)
                        {
                          pair.s[i] = candidate[i] - control[i];
                          pair.y[i] = candidate_evaluation.gradient[i] - gradient[i];
                        }
                      const double ss = dot(pair.s, pair.s);
                      double sy = dot(pair.s, pair.y);
                      bool damped_pair = false;
                      if (ss > 0.0 && sy <= 0.2 * ss)
                        {
                          // Armijo guarantees decrease but, unlike a strong-Wolfe
                          // line search, does not guarantee positive s^T y. Add
                          // the smallest isotropic curvature shift that enforces
                          // s^T y = 0.2 ||s||^2, preserving a positive-definite
                          // L-BFGS inverse-Hessian approximation in non-convex
                          // regions of the geoid objective.
                          const double shift = (0.2 * ss - sy) / ss;
                          for (unsigned int i = 0; i < pair.y.size(); ++i)
                            pair.y[i] += shift * pair.s[i];
                          sy = dot(pair.s, pair.y);
                          damped_pair = true;
                        }
                      if (ss > 0.0 && sy > 0.0)
                        {
                          pair.rho = 1.0 / sy;
                          if (history.size() == lbfgs_history_size)
                            history.pop_front();
                          history.push_back(std::move(pair));
                          this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_LBFGS_UPDATE iter="
                                            << iteration << " accepted_pair=1 damped_pair="
                                            << damped_pair << " sy=" << sy
                                            << " history_pairs=" << history.size() << std::endl;
                        }
                      else
                        this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_LBFGS_UPDATE iter="
                                          << iteration << " accepted_pair=0 damped_pair="
                                          << damped_pair << " sy=" << sy
                                          << " history_pairs=" << history.size() << std::endl;
                    }
                  control = candidate;
                  value = candidate_evaluation.value();
                  gradient = candidate_evaluation.gradient;
                  next_initial_step_length = step;
                  accepted = true;
                  ++completed_iterations;
                  this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_STEP iter=" << iteration
                                    << " trial=" << trial << " step=" << step << std::endl;
                  this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_ACCEPTED_CONTROLS iter="
                                    << iteration << " value=" << std::setprecision(17) << value
                                    << " controls=";
                  for (unsigned int i = 0; i < control.size(); ++i)
                    this->get_pcout() << (i == 0 ? "" : ",") << control[i];
                  this->get_pcout() << std::endl;
                  save_state();
                  break;
                }
              step *= backtracking_factor;
            }
          AssertThrow(accepted,
                      ExcMessage("Layered-viscosity Armijo line search found no acceptable step."));
        }

      this->get_pcout() << "ASPECT_LAYERED_VISCOSITY_OPTIMIZATION_FINAL value="
                        << std::setprecision(17) << value << " controls=";
      for (unsigned int i = 0; i < control.size(); ++i)
        this->get_pcout() << (i == 0 ? "" : ",") << control[i];
      this->get_pcout() << std::endl;
    }
  }
}

namespace aspect
{
#define INSTANTIATE(dim) template class Adjoint::LayeredViscosityOptimization<dim>;
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}
