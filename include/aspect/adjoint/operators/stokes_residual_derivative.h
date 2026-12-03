/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#ifndef _aspect_adjoint_operators_stokes_residual_derivative_h
#define _aspect_adjoint_operators_stokes_residual_derivative_h

#include <aspect/global.h>

#include <cstdint>
#include <map>
#include <string>
#include <typeindex>
#include <vector>

namespace aspect
{
  namespace Assemblers
  {
    template <int dim> class Manager;
  }

  namespace Adjoint
  {
    /** Actual forward list, distinct from the physical domain of a term. */
    enum class StokesAssemblerList
    {
      cell, boundary_face, preconditioner
    };

    /** The compatibility helper is called on cells but is a global auxiliary. */
    enum class StokesTermDomain
    {
      cell, boundary_face, global_auxiliary, solver_auxiliary
    };

    /**
     * Identification only. Recognition does not promise a derivative, a
     * supported material model, or permission to run compressible adjoints.
     */
    struct StokesTermDescriptor
    {
      std::string stable_id;
      std::string version;
      StokesAssemblerList forward_list;
      StokesTermDomain domain;
    };

    /** Exact dynamic-type lookup: subclasses must register separately. */
    class StokesTermRegistry
    {
      public:
        void add(const std::type_index &type, const StokesTermDescriptor &descriptor);
        const StokesTermDescriptor *find(const std::type_index &type) const;

      private:
        std::map<std::type_index, StokesTermDescriptor> descriptors;
    };

    /** Options which add physics inside the standard base assembler. */
    struct StokesAssemblyOptions
    {
      bool equal_order_stabilization = false;
      bool additional_stokes_rhs = false;
      bool prescribed_dilation = false;
      bool elasticity = false;
    };

    /** One entry per occurrence, including duplicates and preconditioners. */
    struct StokesTermEntry
    {
      StokesAssemblerList forward_list;
      StokesTermDomain domain;
      unsigned int position;
      unsigned int occurrence;
      unsigned int multiplicity;
      std::string stable_id;
      std::string version;
      /** RTTI name for diagnostics only, not a portable plugin identifier. */
      std::string exact_type;
      bool recognized;
    };

    /**
     * Value snapshot of the post-signal forward lists. It owns no assemblers
     * and cannot execute them or change forward activation. Reset invalidates
     * its generation; direct list insertion/replacement is also detected by
     * matches(). Never use recognition as a substitute for capability checks.
     */
    class StokesTermInventory
    {
      public:
        std::uint64_t generation = 0;
        unsigned int dimension = 0;
        std::vector<StokesTermEntry> entries;
        std::vector<std::string> issues;

        /** Deterministic within the same executable; contains no addresses. */
        std::string canonical_description() const;

        /** Collective diagnostic, deliberately not called by forward setup. */
        bool collectively_consistent(const MPI_Comm communicator) const;

        template <int dim>
        bool matches(const Assemblers::Manager<dim> &manager) const;

      private:
        const void *owner = nullptr;
        std::vector<const void *> instances;

        template <int dim>
        friend StokesTermInventory inspect_stokes_terms(
          const Assemblers::Manager<dim> &, const StokesAssemblyOptions &,
          const StokesTermRegistry &);
    };

    template <int dim>
    StokesTermRegistry standard_stokes_term_registry();

    /** Capture actual lists rather than reconstructing them from enums. */
    template <int dim>
    StokesTermInventory inspect_stokes_terms(const Assemblers::Manager<dim> &manager,
                                             const StokesAssemblyOptions &options,
                                             const StokesTermRegistry &registry);
  }
}

#endif
