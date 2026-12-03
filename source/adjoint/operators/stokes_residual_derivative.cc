/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#include <aspect/adjoint/operators/stokes_residual_derivative.h>
#include <aspect/simulator/assemblers/stokes.h>

#include <deal.II/base/mpi.h>

#include <algorithm>
#include <sstream>

namespace aspect
{
  namespace Adjoint
  {
    void StokesTermRegistry::add(const std::type_index &type,
                                 const StokesTermDescriptor &descriptor)
    {
      AssertThrow(!descriptor.stable_id.empty() && !descriptor.version.empty(),
                  ExcMessage("Stokes term registrations require an ID and version."));
      AssertThrow(descriptors.find(type) == descriptors.end(),
                  ExcMessage("Duplicate exact-type Stokes term registration."));
      for (const auto &existing : descriptors)
        AssertThrow(existing.second.stable_id != descriptor.stable_id,
                    ExcMessage("Duplicate stable Stokes term ID: " + descriptor.stable_id));
      descriptors.emplace(type, descriptor);
    }



    const StokesTermDescriptor *StokesTermRegistry::find(const std::type_index &type) const
    {
      const auto entry = descriptors.find(type);
      return entry == descriptors.end() ? nullptr : &entry->second;
    }



    template <int dim>
    StokesTermRegistry standard_stokes_term_registry()
    {
      StokesTermRegistry registry;
      registry.add(typeid(Assemblers::StokesIncompressibleTerms<dim>),
      {"stokes.base", "1", StokesAssemblerList::cell, StokesTermDomain::cell});
      registry.add(typeid(Assemblers::StokesCompressibleStrainRateViscosityTerm<dim>),
      {"stokes.compressible_strain", "1", StokesAssemblerList::cell, StokesTermDomain::cell});
      registry.add(typeid(Assemblers::StokesImplicitReferenceDensityCompressibilityTerm<dim>),
      {"stokes.implicit_reference_density", "1", StokesAssemblerList::cell, StokesTermDomain::cell});
      registry.add(typeid(Assemblers::StokesConservativeReferenceDensityTerm<dim>),
      {"stokes.conservative_reference_density", "1", StokesAssemblerList::cell, StokesTermDomain::cell});
      registry.add(typeid(Assemblers::StokesPressureRHSCompatibilityModification<dim>),
      {"stokes.pressure_rhs_compatibility", "1", StokesAssemblerList::cell, StokesTermDomain::global_auxiliary});
      registry.add(typeid(Assemblers::StokesPreconditioner<dim>),
      {"stokes.preconditioner", "1", StokesAssemblerList::preconditioner, StokesTermDomain::solver_auxiliary});
      registry.add(typeid(Assemblers::StokesCompressiblePreconditioner<dim>),
      {"stokes.compressible_preconditioner", "1", StokesAssemblerList::preconditioner, StokesTermDomain::solver_auxiliary});
      return registry;
    }



    template <int dim>
    StokesTermInventory inspect_stokes_terms(const Assemblers::Manager<dim> &manager,
                                             const StokesAssemblyOptions &options,
                                             const StokesTermRegistry &registry)
    {
      StokesTermInventory inventory;
      inventory.owner = &manager;
      inventory.generation = manager.get_generation();
      inventory.dimension = dim;

      const auto inspect_list = [&](const auto &assemblers, const StokesAssemblerList list)
      {
        std::map<std::type_index, unsigned int> counts;
        std::map<std::type_index, unsigned int> occurrences;
        for (const auto &assembler : assemblers)
          if (assembler != nullptr)
            ++counts[typeid(*assembler)];

        for (unsigned int position = 0; position < assemblers.size(); ++position)
          {
            const auto &assembler = assemblers[position];
            inventory.instances.push_back(assembler.get());
            if (assembler == nullptr)
              {
                inventory.entries.push_back({list, StokesTermDomain::cell, position,
                                             0, 0, "unregistered.null", "", "null", false
                                            });
                inventory.issues.push_back("Null assembler in list " + std::to_string(static_cast<unsigned int>(list))
                                           + " at position " + std::to_string(position));
                continue;
              }

            const std::type_index type(typeid(*assembler));
            const auto *descriptor = registry.find(type);
            const bool recognized = descriptor != nullptr && descriptor->forward_list == list;
            const unsigned int occurrence = occurrences[type]++;
            const StokesTermDomain domain = descriptor != nullptr ? descriptor->domain
                                            : (list == StokesAssemblerList::boundary_face ? StokesTermDomain::boundary_face
                                               : (list == StokesAssemblerList::preconditioner ? StokesTermDomain::solver_auxiliary
                                                  : StokesTermDomain::cell));
            inventory.entries.push_back({list, domain, position, occurrence, counts[type],
                                         descriptor != nullptr ? descriptor->stable_id : "unregistered",
                                         descriptor != nullptr ? descriptor->version : "",
                                         type.name(), recognized
                                        });
            if (!recognized)
              inventory.issues.push_back("Unrecognized Stokes assembler or list: " + std::string(type.name())
                                         + " in list " + std::to_string(static_cast<unsigned int>(list))
                                         + " at position " + std::to_string(position));
            if (counts[type] > 1 && occurrence == 0)
              inventory.issues.push_back("Repeated Stokes assembler: " + std::string(type.name())
                                         + " (" + std::to_string(counts[type]) + " occurrences)");
          }
      };

      inspect_list(manager.stokes_system, StokesAssemblerList::cell);
      inspect_list(manager.stokes_system_on_boundary_face, StokesAssemblerList::boundary_face);
      inspect_list(manager.stokes_preconditioner, StokesAssemblerList::preconditioner);

      if (options.equal_order_stabilization)
        inventory.issues.emplace_back("Unverified base-assembler option: equal-order stabilization");
      if (options.additional_stokes_rhs)
        inventory.issues.emplace_back("Unverified base-assembler option: additional Stokes RHS");
      if (options.prescribed_dilation)
        inventory.issues.emplace_back("Unverified base-assembler option: prescribed dilation");
      if (options.elasticity)
        inventory.issues.emplace_back("Unverified base-assembler option: elasticity");
      return inventory;
    }



    std::string StokesTermInventory::canonical_description() const
    {
      std::ostringstream description;
      description << "stokes-inventory-v1 " << dimension << ' ' << generation << '\n';
      const auto field = [&](const std::string &value)
      {
        description << value.size() << ':' << value << ' ';
      };
      for (const auto &entry : entries)
        {
          description << static_cast<unsigned int>(entry.forward_list) << ' '
                      << static_cast<unsigned int>(entry.domain) << ' ' << entry.position << ' '
                      << entry.occurrence << ' ' << entry.multiplicity << ' ' << entry.recognized << ' ';
          field(entry.stable_id);
          field(entry.version);
          field(entry.exact_type);
          description << '\n';
        }
      for (const auto &issue : issues)
        {
          field(issue);
          description << '\n';
        }
      return description.str();
    }



    bool StokesTermInventory::collectively_consistent(const MPI_Comm communicator) const
    {
      const auto descriptions = dealii::Utilities::MPI::all_gather(communicator, canonical_description());
      return std::all_of(descriptions.begin(), descriptions.end(),
                         [&](const std::string &value)
      {
        return value == descriptions.front();
      });
    }



    template <int dim>
    bool StokesTermInventory::matches(const Assemblers::Manager<dim> &manager) const
    {
      if (owner != &manager || dimension != dim || generation != manager.get_generation())
        return false;
      std::vector<const void *> current;
      for (const auto &assembler : manager.stokes_system)
        current.push_back(assembler.get());
      for (const auto &assembler : manager.stokes_system_on_boundary_face)
        current.push_back(assembler.get());
      for (const auto &assembler : manager.stokes_preconditioner)
        current.push_back(assembler.get());
      // Check list boundaries too: moving an instance between lists changes
      // its meaning even if the flattened pointer order happens to match.
      if (current != instances)
        return false;
      const unsigned int n_cell = std::count_if(entries.begin(), entries.end(),
                                                [](const StokesTermEntry &e)
      {
        return e.forward_list == StokesAssemblerList::cell;
      });
      const unsigned int n_face = std::count_if(entries.begin(), entries.end(),
                                                [](const StokesTermEntry &e)
      {
        return e.forward_list == StokesAssemblerList::boundary_face;
      });
      return n_cell == manager.stokes_system.size() && n_face == manager.stokes_system_on_boundary_face.size();
    }
  }
}

namespace aspect
{
#define INSTANTIATE(dim) \
  template Adjoint::StokesTermRegistry Adjoint::standard_stokes_term_registry<dim>(); \
  template Adjoint::StokesTermInventory Adjoint::inspect_stokes_terms( \
                                                                       const Assemblers::Manager<dim> &, const Adjoint::StokesAssemblyOptions &, const Adjoint::StokesTermRegistry &); \
  template bool Adjoint::StokesTermInventory::matches(const Assemblers::Manager<dim> &) const;

  ASPECT_INSTANTIATE(INSTANTIATE)

#undef INSTANTIATE
}
