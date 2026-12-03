/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#include <aspect/adjoint/core/manager.h>
#include <aspect/simulator.h>
#include <aspect/simulator/assemblers/interface.h>

#include <cstdlib>

namespace
{
  template <int dim>
  aspect::Assemblers::Manager<dim> *&active_assemblers()
  {
    static aspect::Assemblers::Manager<dim> *manager = nullptr;
    return manager;
  }

  bool insert_probe()
  {
    const char *value = std::getenv("ASPECT_M1A_INSERT_PROBE");
    return value != nullptr && std::string(value) == "1";
  }

  /** Test-only unknown physical term with an identically zero contribution. */
  template <int dim>
  class Probe : public aspect::Assemblers::Interface<dim>, public aspect::SimulatorAccess<dim>
  {
    public:
      void initialize_simulator(const aspect::Simulator<dim> &simulator) override
      {
        aspect::SimulatorAccess<dim>::initialize_simulator(simulator);
        initialized = true;
      }

      void execute(aspect::internal::Assembly::Scratch::ScratchBase<dim> &,
                   aspect::internal::Assembly::CopyData::CopyDataBase<dim> &) const override
      {}

      bool initialized = false;
  };

  template <int dim>
  void modify_assemblers(const aspect::SimulatorAccess<dim> &,
                         aspect::Assemblers::Manager<dim> &manager)
  {
    active_assemblers<dim>() = &manager;
    if (insert_probe())
      manager.stokes_system.push_back(std::make_unique<Probe<dim>>());
  }

  template <int dim>
  void verify_capture(const aspect::SimulatorAccess<dim> &simulator)
  {
    const auto *manager = active_assemblers<dim>();
    AssertThrow(manager != nullptr, dealii::ExcMessage("Assembler signal was not called."));
    const auto &captured = simulator.get_adjoint_manager().get_stokes_assembler_inventory();
    const auto expected = aspect::Adjoint::inspect_stokes_terms(
                            *manager, {}, aspect::Adjoint::standard_stokes_term_registry<dim>());
    AssertThrow(captured.matches(*manager), dealii::ExcMessage("Stale post-signal inventory."));
    AssertThrow(captured.canonical_description() == expected.canonical_description(),
                dealii::ExcMessage("Captured inventory differs from actual forward lists."));
    AssertThrow(captured.collectively_consistent(simulator.get_mpi_communicator()),
                dealii::ExcMessage("Rank-dependent assembler inventory."));
    if (insert_probe())
      {
        const auto *probe = dynamic_cast<const Probe<dim> *>(manager->stokes_system.back().get());
        AssertThrow(probe != nullptr && probe->initialized,
                    dealii::ExcMessage("Inventory capture must follow plugin initialization."));
        AssertThrow(captured.issues.size() == 1 && !captured.entries[manager->stokes_system.size()-1].recognized,
                    dealii::ExcMessage("Unknown signal contribution was not identified."));
      }
    else
      AssertThrow(captured.issues.empty(), dealii::ExcMessage("Unexpected baseline inventory issue."));
    simulator.get_pcout() << "M1a post-signal inventory verified (probe=" << insert_probe()
                          << ", generation=" << captured.generation << ")." << std::endl;
  }

  template <int dim>
  void connect(aspect::SimulatorSignals<dim> &signals)
  {
    signals.set_assemblers.connect(&modify_assemblers<dim>);
    signals.post_set_initial_state.connect(&verify_capture<dim>);
  }

  ASPECT_REGISTER_SIGNALS_CONNECTOR(connect<2>, connect<3>)
}
