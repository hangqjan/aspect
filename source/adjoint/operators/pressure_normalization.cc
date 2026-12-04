/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/pressure_normalization.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/simulator.h>
#include <cmath>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    PressureNormalization<dim>::PressureNormalization(Simulator<dim> &simulator)
    {
      this->initialize_simulator(simulator);
      const auto &parameters = this->get_parameters();
      const auto &intro = this->introspection();
      mode = parameters.pressure_normalization;
      AssertThrow((mode == "surface" || mode == "volume")
                  && !parameters.use_locally_conservative_discretization
                  && !parameters.include_melt_transport
                  && intro.block_indices.pressure != intro.block_indices.velocities,
                  ExcMessage("Pressure normalization pullback requires surface/volume normalization, "
                             "continuous non-melt pressure and separate velocity/pressure blocks."));

      const auto pressure_block = intro.block_indices.pressure;
      types::global_dof_index pressure_offset = 0;
      for (unsigned int b=0; b<pressure_block; ++b)
        pressure_offset += intro.index_sets.system_partitioning[b].size();
      const auto pressure_end = pressure_offset + intro.index_sets.system_partitioning[pressure_block].size();
      bool unconstrained_pressure = true;
      for (const auto &line : this->get_current_constraints().get_lines())
        if (line.index >= pressure_offset && line.index < pressure_end)
          unconstrained_pressure = false;
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(unconstrained_pressure),
                                     this->get_mpi_communicator()) == 1,
                  ExcMessage("Full-state pressure normalization pullback does not yet support constrained pressure DoFs."));

      target = mode == "surface" ? parameters.surface_pressure : 0.0;
      mean = StokesAdjointSolver<dim>(simulator).pressure_mean_functional();
      constant.reinit(intro.index_sets.system_partitioning, this->get_mpi_communicator());
      constant = 0;
      constant.block(pressure_block) = 1;
      AssertThrow(std::abs(mean * constant - 1) < 1e-12,
                  ExcMessage("Native pressure mean does not preserve constants."));
    }

    template <int dim>
    void PressureNormalization<dim>::validate(const Vector &vector) const
    {
      const auto &parameters = this->get_parameters();
      const auto &partition = this->introspection().index_sets.system_partitioning;
      bool valid = vector.n_blocks() == mean.n_blocks()
                   && vector.n_blocks() == partition.size()
                   && this->get_dof_handler().n_dofs() == mean.size()
                   && parameters.pressure_normalization == mode
                   && (mode != "surface" || parameters.surface_pressure == target);
      if (valid)
        for (unsigned int b=0; b<vector.n_blocks(); ++b)
          valid = valid && !vector.block(b).has_ghost_elements()
                  && vector.block(b).locally_owned_elements() == mean.block(b).locally_owned_elements()
                  && vector.block(b).locally_owned_elements() == partition[b];
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(valid),
                                     this->get_mpi_communicator()) == 1,
                  ExcMessage("Pressure normalization needs matching owned full-system vectors and a current mean snapshot."));
    }

    template <int dim>
    typename PressureNormalization<dim>::Vector
    PressureNormalization<dim>::forward(const Vector &physical_state) const
    {
      validate(physical_state);
      const auto &sets = this->introspection().index_sets;
      Vector ghost(sets.system_partitioning, sets.system_relevant_partitioning, this->get_mpi_communicator());
      ghost = physical_state;
      this->normalize_pressure(ghost);
      auto result = physical_state;
      result = ghost;
      return result;
    }

    template <int dim>
    typename PressureNormalization<dim>::Vector
    PressureNormalization<dim>::jvp(const Vector &physical_direction) const
    {
      validate(physical_direction);
      auto result = physical_direction;
      auto correction = constant;
      correction *= mean * physical_direction;
      result -= correction;
      return result;
    }

    template <int dim>
    typename PressureNormalization<dim>::Vector
    PressureNormalization<dim>::vjp(const Vector &physical_seed) const
    {
      validate(physical_seed);
      auto result = physical_seed;
      auto correction = mean;
      correction *= constant * physical_seed;
      result -= correction;
      return result;
    }

    template <int dim>
    const typename PressureNormalization<dim>::Vector &
    PressureNormalization<dim>::mean_functional() const
    {
      return mean;
    }

    template <int dim>
    const typename PressureNormalization<dim>::Vector &
    PressureNormalization<dim>::constant_pressure_mode() const
    {
      return constant;
    }

    template <int dim>
    double PressureNormalization<dim>::target_pressure() const
    {
      return target;
    }

#define INSTANTIATE(dim) template class PressureNormalization<dim>;
    ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
  }
}
