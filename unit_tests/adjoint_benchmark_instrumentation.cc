/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.
*/

#include "common.h"

#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/time_dependent/trajectory_store.h>
#include <aspect/postprocess/geoid_harmonics.h>
#include <aspect/utilities.h>

#include <deal.II/base/index_set.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/utilities.h>

#include <cmath>
#include <filesystem>

TEST_CASE("adjoint benchmark instrumentation: trajectory store I/O byte counters")
{
  using namespace aspect::Adjoint;

  const std::filesystem::path directory =
    std::filesystem::temp_directory_path() / "aspect-adjoint-bench-io-unit-test";
  std::error_code error;
  std::filesystem::remove_all(directory, error);
  REQUIRE_FALSE(error);
  std::filesystem::create_directories(directory, error);
  REQUIRE_FALSE(error);

  dealii::IndexSet owned(8);
  owned.add_range(0, 8);
  owned.compress();
  std::vector<dealii::IndexSet> partitioning(3, owned);

  aspect::LinearAlgebra::BlockVector state(partitioning, MPI_COMM_SELF);
  for (unsigned int b = 0; b < 3; ++b)
    for (unsigned int i = 0; i < 8; ++i)
      state.block(b)(i) = static_cast<double>(10 * b + i);
  state.compress(dealii::VectorOperation::insert);

  {
    TrajectoryStore store(TrajectoryStorageMode::stokes_cached,
                          directory.string() + "/",
                          MPI_COMM_SELF,
                          false,
                          4);
    REQUIRE(store.local_bytes_written() == 0);
    REQUIRE(store.local_bytes_read() == 0);

    const std::vector<unsigned int> no_comp;
    store.store({0, 0.0, 0.0, 0.0, 0.1, true}, state, 2, no_comp, 0, 1);
    const std::uint64_t written_one = store.local_bytes_written();
    // 3 blocks (T, u, p) * (8-byte count header + 8 * 8-byte doubles) = 216 bytes
    REQUIRE(written_one == 3 * (sizeof(std::uint64_t) + 8 * sizeof(double)));
    REQUIRE(store.local_bytes_read() == 0);

    aspect::LinearAlgebra::BlockVector loaded(partitioning, MPI_COMM_SELF);
    loaded = 0.0;
    store.load(0, loaded, 2, no_comp, 0, 1);
    REQUIRE(store.local_bytes_read() == written_one);
    for (unsigned int b = 0; b < 3; ++b)
      for (unsigned int i = 0; i < 8; ++i)
        REQUIRE(loaded.block(b)(i) == Approx(state.block(b)(i)));

    store.remove_archive();
  }

  std::filesystem::remove_all(directory, error);
  REQUIRE_FALSE(error);
}

TEST_CASE("adjoint benchmark instrumentation: memory stats and forward-only parameter parsing")
{
  dealii::Utilities::System::MemoryStats stats {};
  dealii::Utilities::System::get_memory_stats(stats);
  // On Linux /proc/self/status reports positive VmHWM >= VmRSS.
  if (stats.VmHWM > 0)
    REQUIRE(stats.VmHWM >= stats.VmRSS);

  dealii::ParameterHandler prm;
  aspect::Adjoint::Manager<2>::declare_parameters(prm);
  prm.parse_input_from_string(
    "subsection Adjoint\n"
    "  set Solve mode = forward only\n"
    "  set Stokes linear solver tolerance = 1e-6\n"
    "  set Advection linear solver tolerance = 1e-9\n"
    "end\n");

  prm.enter_subsection("Adjoint");
  REQUIRE(prm.get("Solve mode") == "forward only");
  REQUIRE(prm.get_double("Stokes linear solver tolerance") == Approx(1e-6));
  REQUIRE(prm.get_double("Advection linear solver tolerance") == Approx(1e-9));
  prm.leave_subsection();
}

TEST_CASE("adjoint benchmark instrumentation: fast real spherical harmonics match Utilities")
{
  using namespace aspect::Postprocess;

  const unsigned int max_degree = 30;
  const RealSphericalHarmonicEvaluator evaluator(max_degree);
  std::vector<double> cos_y, sin_y;

  const std::vector<dealii::Point<3>> points =
  {
    dealii::Point<3>(1.2, -0.7, 0.9),
    dealii::Point<3>(-0.4, 1.5, -1.1),
    dealii::Point<3>(0.8, 0.3, 0.0),
    dealii::Point<3>(0.0, 0.0, 2.5),
    dealii::Point<3>(0.0, 0.0, -2.5),
  };

  for (const auto &p : points)
    {
      const double r = p.norm();
      const auto sph = aspect::Utilities::Coordinates::cartesian_to_spherical_coordinates(p);
      evaluator.evaluate_cartesian(p[0], p[1], p[2], r, cos_y, sin_y);

      for (unsigned int l = 0; l <= max_degree; ++l)
        for (unsigned int m = 0; m <= l; ++m)
          {
            const auto ref = aspect::Utilities::real_spherical_harmonic(l, m, sph[2], sph[1]);
            const unsigned int idx = RealSphericalHarmonicEvaluator::flat_index(l, m);
            REQUIRE(cos_y[idx] == Approx(ref.first).margin(1e-13));
            REQUIRE(sin_y[idx] == Approx(ref.second).margin(1e-13));
          }
    }
}

TEST_CASE("adjoint benchmark instrumentation: cached MPI-IO trajectory store multi-segment roundtrip")
{
  using namespace aspect::Adjoint;

  const std::filesystem::path directory =
    std::filesystem::temp_directory_path() / "aspect-adjoint-bench-multiseg-unit-test";
  std::error_code error;
  std::filesystem::remove_all(directory, error);
  REQUIRE_FALSE(error);
  std::filesystem::create_directories(directory, error);
  REQUIRE_FALSE(error);

  dealii::IndexSet owned(8);
  owned.add_range(0, 8);
  owned.compress();
  std::vector<dealii::IndexSet> partitioning(3, owned);
  const std::vector<unsigned int> no_comp;

  {
    TrajectoryStore store(TrajectoryStorageMode::stokes_cached,
                          directory.string() + "/",
                          MPI_COMM_SELF,
                          false,
                          2);
    for (unsigned int step = 0; step < 5; ++step)
      {
        aspect::LinearAlgebra::BlockVector state(partitioning, MPI_COMM_SELF);
        for (unsigned int b = 0; b < 3; ++b)
          for (unsigned int i = 0; i < 8; ++i)
            state.block(b)(i) = static_cast<double>(100 * step + 10 * b + i);
        state.compress(dealii::VectorOperation::insert);
        store.store({step, 0.1 * step, 0.1, 0.1, 0.1, true}, state, 2, no_comp, 0, 1);
      }
    store.mark_last_record_terminal();
    REQUIRE(store.shared_segment_count() == 3);

    // Reverse read across segment boundaries (4 -> 0)
    for (int step = 4; step >= 0; --step)
      {
        aspect::LinearAlgebra::BlockVector loaded(partitioning, MPI_COMM_SELF);
        loaded = 0.0;
        store.load(static_cast<unsigned int>(step), loaded, 2, no_comp, 0, 1);
        for (unsigned int b = 0; b < 3; ++b)
          for (unsigned int i = 0; i < 8; ++i)
            REQUIRE(loaded.block(b)(i) == Approx(static_cast<double>(100 * step + 10 * b + i)));
      }
  }

  {
    TrajectoryStore reopened(TrajectoryStorageMode::stokes_cached,
                             directory.string() + "/",
                             MPI_COMM_SELF,
                             true,
                             2);
    REQUIRE(reopened.size() == 5);
    REQUIRE(reopened.shared_segment_count() == 3);
    aspect::LinearAlgebra::BlockVector loaded(partitioning, MPI_COMM_SELF);
    reopened.load(3, loaded, 2, no_comp, 0, 1);
    REQUIRE(loaded.block(2)(5) == Approx(325.0));
    reopened.remove_archive();
  }

  std::filesystem::remove_all(directory, error);
  REQUIRE_FALSE(error);
}
