/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.
*/

#include "common.h"

#include <aspect/adjoint/time_dependent/trajectory_store.h>

#include <filesystem>

TEST_CASE("adjoint trajectory manifest and terminal schedule")
{
  using namespace aspect::Adjoint;

  const std::filesystem::path directory =
    std::filesystem::temp_directory_path() / "aspect-adjoint-trajectory-unit-test";
  std::error_code error;
  std::filesystem::remove_all(directory, error);
  REQUIRE_FALSE(error);
  std::filesystem::create_directories(directory, error);
  REQUIRE_FALSE(error);

  std::uint64_t fingerprint_before_terminal = 0;
  {
    TrajectoryStore trajectory(TrajectoryStorageMode::minimal,
                               directory.string() + "/",
                               MPI_COMM_SELF,
                               false,
                               2);
    trajectory.append_schedule({0, 0.0, 0.0, 0.0, 0.25, true, -4.76e10});
    trajectory.append_schedule({1, 0.25, 0.25, 0.0, 0.2, true, -4.75e10});

    REQUIRE(trajectory.size() == 2);
    REQUIRE_FALSE(trajectory.has_record(0));
    REQUIRE(trajectory.metadata(0).pressure_normalization_adjustment == Approx(-4.76e10));
    REQUIRE(trajectory.metadata(1).outgoing_time_step == Approx(0.2));
    fingerprint_before_terminal = trajectory.schedule_fingerprint();

    trajectory.mark_last_record_terminal();
    REQUIRE_FALSE(trajectory.metadata(1).has_outgoing_step);
    REQUIRE(trajectory.metadata(1).outgoing_time_step == Approx(0.0));
    REQUIRE(trajectory.schedule_fingerprint() != fingerprint_before_terminal);
  }

  {
    TrajectoryStore reopened(TrajectoryStorageMode::minimal,
                             directory.string() + "/",
                             MPI_COMM_SELF,
                             true,
                             2);
    REQUIRE(reopened.size() == 2);
    REQUIRE(reopened.metadata(0).has_outgoing_step);
    REQUIRE(reopened.metadata(0).pressure_normalization_adjustment == Approx(-4.76e10));
    REQUIRE(reopened.metadata(1).pressure_normalization_adjustment == Approx(-4.75e10));
    REQUIRE_FALSE(reopened.metadata(1).has_outgoing_step);
    REQUIRE(reopened.payload_record_count() == 0);
    reopened.remove_archive();
  }

  REQUIRE_FALSE(std::filesystem::exists(directory / "adjoint_trajectory"));
  std::filesystem::remove_all(directory, error);
  REQUIRE_FALSE(error);
}

TEST_CASE("adjoint trajectory ordinary forward restart truncates later records")
{
  using namespace aspect::Adjoint;

  const std::filesystem::path directory =
    std::filesystem::temp_directory_path() / "aspect-adjoint-forward-restart-unit-test";
  std::error_code error;
  std::filesystem::remove_all(directory, error);
  REQUIRE_FALSE(error);
  std::filesystem::create_directories(directory, error);
  REQUIRE_FALSE(error);

  {
    TrajectoryStore trajectory(TrajectoryStorageMode::minimal,
                               directory.string() + "/",
                               MPI_COMM_SELF,
                               false,
                               2);
    trajectory.append_schedule({0, 0.0, 0.0, 0.0, 0.25, true});
    trajectory.append_schedule({1, 0.25, 0.25, 0.0, 0.2, true});
    trajectory.append_schedule({2, 0.45, 0.2, 0.25, 0.1, true});

    // A simulator checkpoint at q_1 is taken after record 0 was written.
    // Remove records produced after that checkpoint and append the resumed q_1.
    trajectory.truncate_schedule_from(1);
    REQUIRE(trajectory.size() == 1);
    REQUIRE(trajectory.metadata(0).step == 0);
    trajectory.append_schedule({1, 0.25, 0.25, 0.0, 0.3, true});
    REQUIRE(trajectory.size() == 2);
    REQUIRE(trajectory.metadata(1).outgoing_time_step == Approx(0.3));
  }

  {
    TrajectoryStore reopened(TrajectoryStorageMode::minimal,
                             directory.string() + "/",
                             MPI_COMM_SELF,
                             true,
                             2);
    REQUIRE(reopened.size() == 2);
    REQUIRE(reopened.metadata(1).step == 1);
    REQUIRE(reopened.metadata(1).outgoing_time_step == Approx(0.3));
    reopened.remove_archive();
  }

  REQUIRE_FALSE(std::filesystem::exists(directory / "adjoint_trajectory"));
  std::filesystem::remove_all(directory, error);
  REQUIRE_FALSE(error);
}
