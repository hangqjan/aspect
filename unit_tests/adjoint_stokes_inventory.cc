/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#include "common.h"

#include <aspect/adjoint/operators/stokes_residual_derivative.h>
#include <aspect/adjoint/operators/stokes_strain_pair.h>
#include <aspect/simulator/assemblers/stokes.h>

#include <deal.II/base/mpi.h>

#include <random>
#include <sstream>

namespace
{
  template <typename Action>
  void expect_registration_error(const Action &action, const std::string &expected)
  {
    bool caught = false;
    try
      {
        action();
      }
    catch (const dealii::ExceptionBase &error)
      {
        caught = true;
        // Check the actual diagnostic without platform-dependent stack-trace
        // formatting (ExceptionBase::what() can be very costly on macOS).
        std::ostringstream message;
        error.print_info(message);
        REQUIRE_THAT(message.str(), Contains(expected));
      }
    REQUIRE(caught);
  }

  template <int dim>
  double embedded_stress_oracle(const dealii::SymmetricTensor<2,dim> &first,
                                const dealii::SymmetricTensor<2,dim> &second)
  {
    // Independent component-wise 3D plane-motion embedding. Include all
    // three diagonal deviatoric stresses, also for a 2D velocity field.
    double eu[3][3] = {}, ev[3][3] = {};
    double tr_u = 0.0, tr_v = 0.0;
    for (unsigned int i = 0; i < dim; ++i)
      {
        tr_u += first[i][i];
        tr_v += second[i][i];
        for (unsigned int j = 0; j < dim; ++j)
          {
            eu[i][j] = first[i][j];
            ev[i][j] = second[i][j];
          }
      }
    for (unsigned int i = 0; i < 3; ++i)
      {
        eu[i][i] -= tr_u / 3.0;
        ev[i][i] -= tr_v / 3.0;
      }
    double result = 0.0;
    for (unsigned int i = 0; i < 3; ++i)
      for (unsigned int j = 0; j < 3; ++j)
        result += eu[i][j] * ev[i][j];
    return result;
  }



  template <int dim>
  void check_strain_pairs()
  {
    std::mt19937 generator(1729 + dim);
    std::uniform_real_distribution<double> random(-2.0, 2.0);
    for (unsigned int sample = 0; sample < 32; ++sample)
      {
        dealii::SymmetricTensor<2,dim> eu, ev;
        double ordinary_pair = 0.0;
        for (unsigned int i = 0; i < dim; ++i)
          for (unsigned int j = i; j < dim; ++j)
            {
              eu[i][j] = random(generator);
              ev[i][j] = random(generator);
              ordinary_pair += (i == j ? 1.0 : 2.0) * eu[i][j] * ev[i][j];
            }
        const double du = dealii::trace(eu), dv = dealii::trace(ev);
        REQUIRE(aspect::Adjoint::stokes_strain_pair(eu, du, ev, dv, true)
                == Approx(embedded_stress_oracle(eu, ev)).margin(1.e-13));
        REQUIRE(aspect::Adjoint::stokes_strain_pair(eu, du, ev, dv, false)
                == Approx(ordinary_pair).margin(1.e-13));
      }
    dealii::SymmetricTensor<2,dim> shear;
    shear[0][1] = 2.0;
    REQUIRE(aspect::Adjoint::stokes_strain_pair(shear, 0.0, shear, 0.0, true) == Approx(8.0));
  }

  template <int dim>
  class ReplacedBase : public aspect::Assemblers::StokesIncompressibleTerms<dim>
  {};

  template <int dim>
  void check_inventory()
  {
    using namespace aspect;
    using namespace aspect::Adjoint;
    Assemblers::Manager<dim> manager;
    manager.reset();
    manager.stokes_system.push_back(std::make_unique<Assemblers::StokesIncompressibleTerms<dim>>());
    manager.stokes_system.push_back(std::make_unique<Assemblers::StokesCompressibleStrainRateViscosityTerm<dim>>());
    manager.stokes_system.push_back(std::make_unique<Assemblers::StokesImplicitReferenceDensityCompressibilityTerm<dim>>());
    manager.stokes_system.push_back(std::make_unique<Assemblers::StokesPressureRHSCompatibilityModification<dim>>());
    manager.stokes_preconditioner.push_back(std::make_unique<Assemblers::StokesPreconditioner<dim>>());
    manager.stokes_preconditioner.push_back(std::make_unique<Assemblers::StokesCompressiblePreconditioner<dim>>());
    const auto registry = standard_stokes_term_registry<dim>();
    const auto initial = inspect_stokes_terms(manager, {}, registry);
    REQUIRE(initial.entries.size() == 6);
    REQUIRE(initial.issues.empty());
    REQUIRE(initial.matches(manager));
    REQUIRE(initial.entries[3].domain == StokesTermDomain::global_auxiliary);
    REQUIRE(initial.entries[4].domain == StokesTermDomain::solver_auxiliary);
    REQUIRE(initial.collectively_consistent(MPI_COMM_WORLD));
    for (unsigned int i = 0; i < 4; ++i)
      {
        REQUIRE(initial.entries[i].recognized);
        REQUIRE(initial.entries[i].position == i);
        REQUIRE(initial.entries[i].multiplicity == 1);
      }
    const auto *base_pointer = manager.stokes_system.front().get();
    REQUIRE(inspect_stokes_terms(manager, {}, registry).canonical_description() == initial.canonical_description());
    REQUIRE(manager.stokes_system.front().get() == base_pointer);

    // A signal can insert an unknown term into a previously recognized list.
    manager.stokes_system.push_back(std::make_unique<Assemblers::StokesReferenceDensityCompressibilityTerm<dim>>());
    REQUIRE_FALSE(initial.matches(manager));
    const auto inserted = inspect_stokes_terms(manager, {}, registry);
    REQUIRE_FALSE(inserted.entries[4].recognized);
    REQUIRE(inserted.issues.size() == 1);
    manager.stokes_system.pop_back();

    // Exact type, not dynamic_cast-to-base, prevents silent plugin inheritance.
    manager.stokes_system[0] = std::make_unique<ReplacedBase<dim>>();
    const auto replaced = inspect_stokes_terms(manager, {}, registry);
    REQUIRE_FALSE(replaced.entries[0].recognized);
    REQUIRE_FALSE(initial.matches(manager));
    manager.stokes_system[0] = std::make_unique<Assemblers::StokesIncompressibleTerms<dim>>();

    manager.stokes_system.push_back(std::make_unique<Assemblers::StokesIncompressibleTerms<dim>>());
    const auto repeated = inspect_stokes_terms(manager, {}, registry);
    REQUIRE(repeated.entries.size() == 7);
    REQUIRE(repeated.entries[0].multiplicity == 2);
    REQUIRE(repeated.entries[4].multiplicity == 2);
    REQUIRE(repeated.entries[0].occurrence == 0);
    REQUIRE(repeated.entries[4].occurrence == 1);
    REQUIRE(repeated.issues.size() == 1);

    // Moving the same pointers across a list boundary must invalidate a view.
    manager.stokes_system_on_boundary_face.push_back(std::move(manager.stokes_system.back()));
    manager.stokes_system.pop_back();
    REQUIRE_FALSE(repeated.matches(manager));
    const auto moved = inspect_stokes_terms(manager, {}, registry);
    REQUIRE_FALSE(moved.entries[4].recognized);
    REQUIRE(moved.entries[4].forward_list == StokesAssemblerList::boundary_face);

    StokesAssemblyOptions options;
    options.equal_order_stabilization = options.additional_stokes_rhs = true;
    options.prescribed_dilation = options.elasticity = true;
    const auto option_inventory = inspect_stokes_terms(manager, options, registry);
    REQUIRE(option_inventory.issues.size() == moved.issues.size() + 4);
    REQUIRE(option_inventory.canonical_description() != moved.canonical_description());

    const auto generation = manager.get_generation();
    manager.reset();
    REQUIRE(manager.get_generation() == generation + 1);
    REQUIRE_FALSE(moved.matches(manager));
    REQUIRE(inspect_stokes_terms(manager, {}, registry).entries.empty());
    // Resetting even an empty manager invalidates a prior empty snapshot.
    const auto empty = inspect_stokes_terms(manager, {}, registry);
    manager.reset();
    REQUIRE_FALSE(empty.matches(manager));

    Assemblers::Manager<dim> other;
    REQUIRE_FALSE(empty.matches(other));
  }
}

TEST_CASE("adjoint Stokes strain pair preserves 3D plane-motion stress", "[adjoint][stokes-inventory]")
{
  check_strain_pairs<2>();
  check_strain_pairs<3>();
  dealii::SymmetricTensor<2,2> identity;
  identity[0][0] = identity[1][1] = 1.0;
  REQUIRE(aspect::Adjoint::stokes_strain_pair(identity, 2.0, identity, 2.0, true) == Approx(2.0 / 3.0));
  const auto wrong_deviator = identity - (2.0 / 3.0) * identity;
  REQUIRE(wrong_deviator * wrong_deviator == Approx(2.0 / 9.0));
}

TEST_CASE("adjoint Stokes inventory records actual lists and reset generations", "[adjoint][stokes-inventory]")
{
  check_inventory<2>();
  check_inventory<3>();
}

TEST_CASE("adjoint Stokes registry requires unique exact types and stable IDs", "[adjoint][stokes-inventory]")
{
  using namespace aspect;
  using namespace aspect::Adjoint;
  auto registry = standard_stokes_term_registry<2>();
  const StokesTermDescriptor description
  {"plugin.test", "1", StokesAssemblerList::cell, StokesTermDomain::cell
  };
  expect_registration_error([&]() { registry.add(typeid(Assemblers::StokesIncompressibleTerms<2>), description); },
                            "Duplicate exact-type");
  registry.add(typeid(ReplacedBase<2>), description);
  expect_registration_error([&]() { registry.add(typeid(ReplacedBase<3>), description); }, "Duplicate stable");
  expect_registration_error([&]() { registry.add(typeid(int), {"", "1", StokesAssemblerList::cell, StokesTermDomain::cell}); },
                            "require an ID and version");
  Assemblers::Manager<2> manager;
  manager.stokes_system.push_back(std::make_unique<ReplacedBase<2>>());
  REQUIRE(inspect_stokes_terms(manager, {}, registry).entries[0].recognized);
}

TEST_CASE("adjoint Stokes inventory detects MPI disagreement collectively", "[adjoint][stokes-inventory]")
{
  using namespace aspect;
  using namespace aspect::Adjoint;
  Assemblers::Manager<2> manager;
  const auto registry = standard_stokes_term_registry<2>();
  REQUIRE(inspect_stokes_terms(manager, {}, registry).collectively_consistent(MPI_COMM_WORLD));
  if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    manager.stokes_system.push_back(std::make_unique<Assemblers::StokesIncompressibleTerms<2>>());
  const bool agrees = inspect_stokes_terms(manager, {}, registry).collectively_consistent(MPI_COMM_WORLD);
  REQUIRE(agrees == (dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) == 1));
}
