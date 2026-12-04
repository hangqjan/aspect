/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/pressure_normalization.h>
#include <aspect/postprocess/interface.h>
#include "../../adjoint_consistency/normalization_audit.h"
#include <fstream>
#include <iomanip>

namespace
{
  using namespace dealii;
  namespace LA = aspect::LinearAlgebra;

  template <int dim>
  class NormalizationCheck : public aspect::Postprocess::Interface<dim>,
                             public aspect::SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        deal_II_exceptions::suppress_stacktrace_in_exceptions();
        auto &simulator = const_cast<aspect::Simulator<dim>&>(this->get_simulator());
        aspect::Adjoint::PressureNormalization<dim> op(simulator);
        LA::BlockVector original(this->introspection().index_sets.system_partitioning,
                                 this->get_mpi_communicator());
        original = this->get_solution();
        discrete_graph::audit_normalization(simulator, *this);

        bool bad_layout_rejected = false;
        try
          {
            LA::BlockVector empty;
            op.vjp(empty);
          }
        catch (const ExceptionBase &)
          {
            bad_layout_rejected = true;
          }
        AssertThrow(bad_layout_rejected, ExcMessage("Normalization admitted an empty vector."));

        bool ghost_rejected = false;
        const bool mpi = Utilities::MPI::n_mpi_processes(this->get_mpi_communicator()) > 1;
        if (mpi)
          {
            // Use an explicitly overlapping read view: a tiny coarse mesh
            // may leave ranks empty, so its natural relevant sets need not
            // contain any ghosts. Scalar initialization preserves this fixture.
            std::vector<IndexSet> all_relevant;
            for (const auto &owned : this->introspection().index_sets.system_partitioning)
              {
                IndexSet all(owned.size());
                all.add_range(0, owned.size());
                all_relevant.push_back(all);
              }
            LA::BlockVector ghost(this->introspection().index_sets.system_partitioning,
                                  all_relevant,
                                  this->get_mpi_communicator());
            ghost = 0;
            AssertThrow(ghost.has_ghost_elements(), ExcMessage("The ghost-rejection fixture is not ghosted."));
            try
              {
                op.jvp(ghost);
              }
            catch (const ExceptionBase &)
              {
                ghost_rejected = true;
              }
            AssertThrow(ghost_rejected, ExcMessage("Normalization admitted ghosted input on MPI ranks."));
          }

        LA::BlockVector after(this->introspection().index_sets.system_partitioning,
                              this->get_mpi_communicator());
        after = this->get_solution();
        auto unchanged = original;
        unchanged -= after;
        const double state_error = unchanged.l2_norm();
        auto normalized = op.forward(original);
        auto idempotence = op.forward(normalized);
        idempotence -= normalized;
        const double idempotence_error = idempotence.l2_norm();
        const double mean_error = std::abs(op.mean_functional()*normalized-op.target_pressure());
        const auto mode = op.constant_pressure_mode();
        const auto annihilated = op.jvp(mode);
        const double constant_error = annihilated.l2_norm();
        AssertThrow(state_error == 0 && idempotence_error < 1e-10
                    && mean_error < 1e-12 && constant_error < 1e-11,
                    ExcMessage("Normalization integration invariants failed."));
        if (Utilities::MPI::this_mpi_process(this->get_mpi_communicator()) == 0)
          {
            std::ofstream out(this->get_output_directory()+"normalization-api.json");
            out << std::setprecision(17)
                << "{\"bad_layout_rejected\":true,\"ghost_rejected\":" << (ghost_rejected ? "true" : "false")
                << ",\"ghost_test_applicable\":" << (mpi ? "true" : "false")
                << ",\"primal_state_error\":" << state_error
                << ",\"idempotence_error\":" << idempotence_error
                << ",\"target_mean_error\":" << mean_error
                << ",\"constant_direction_error\":" << constant_error
                << ",\"checks_passed\":true}\n";
          }
        return {"Formal pressure normalization", "native FD/transpose/API checks passed"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(NormalizationCheck,
                                "pressure normalization integration audit",
                                "Native forward, derivative and ownership checks for the formal normalization operator.")
}
