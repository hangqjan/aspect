/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.
*/

#ifndef _aspect_adjoint_observation_volume_field_file_reader_h
#define _aspect_adjoint_observation_volume_field_file_reader_h

#include <aspect/advection_field.h>
#include <aspect/linear_algebra_types.h>
#include <aspect/simulator_access.h>
#include <aspect/structured_data.h>
#include <string>

#include <memory>

namespace aspect
{
  namespace Adjoint
  {
    namespace Observation
    {
      /**
       * Common interface for persisted terminal volume-field observations.
       * Concrete readers own their external representation and materialize it
       * in the selected ASPECT scalar finite-element field.
       */
      template <int dim>
      class VolumeFieldFileReader
      {
        public:
          virtual ~VolumeFieldFileReader() = default;

          virtual void initialize_simulator(const Simulator<dim> &simulator) = 0;
          virtual void parse_parameters(ParameterHandler &prm) = 0;
          virtual void materialize(const AdvectionField &field) = 0;
          virtual const LinearAlgebra::BlockVector &field_state() const = 0;
      };



      /**
       * Reader for ASPECT's structured volume-data convention. This reuses
       * AsciiDataInitial, including its geometry-coordinate conversion,
       * optional 3d-to-2d slice support, and StructuredDataLookup backends.
       */
      template <int dim>
      class StructuredDataVolumeFieldReader
        : public VolumeFieldFileReader<dim>,
          private Utilities::AsciiDataInitial<dim>
      {
        public:
          static void declare_parameters(ParameterHandler &prm);

          void initialize_simulator(const Simulator<dim> &simulator) override;
          void parse_parameters(ParameterHandler &prm) override;
          void materialize(const AdvectionField &field) override;
          const LinearAlgebra::BlockVector &field_state() const override;

        private:
          std::string data_column;
          unsigned int data_component = numbers::invalid_unsigned_int;
          std::unique_ptr<LinearAlgebra::BlockVector> observation;
      };
    }
  }
}

#endif
