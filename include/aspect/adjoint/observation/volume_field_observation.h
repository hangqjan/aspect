/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.
*/

#ifndef _aspect_adjoint_observation_volume_field_observation_h
#define _aspect_adjoint_observation_volume_field_observation_h

#include <aspect/advection_field.h>
#include <aspect/adjoint/observation/volume_field_file_reader.h>
#include <aspect/linear_algebra_types.h>
#include <aspect/simulator_access.h>
#include <aspect/utilities.h>

#include <deal.II/base/parsed_function.h>

#include <memory>

namespace aspect
{
  namespace Adjoint
  {
    namespace Observation
    {
      /**
       * Immutable reference data for a scalar volume field. An observation is
       * either an analytic function or a persisted file representation. File
       * readers materialize their selected scalar field once, outside
       * objective evaluation loops.
       */
      template <int dim>
      class VolumeFieldObservation : public SimulatorAccess<dim>
      {
        public:
          enum class Source
          {
            function,
            file
          };

          VolumeFieldObservation();

          static void declare_parameters(ParameterHandler &prm);
          void parse_parameters(ParameterHandler &prm);

          /** Materialize a configured file source in the selected FE field. */
          void initialize(const AdvectionField &field);

          double value(const Point<dim> &position) const;

          bool uses_materialized_file() const;
          const LinearAlgebra::BlockVector &file_state() const;

        private:
          Source source;
          Functions::ParsedFunction<dim> target_function;
          Utilities::Coordinates::CoordinateSystem coordinate_system;
          std::unique_ptr<VolumeFieldFileReader<dim>> file_reader;
      };
    }
  }
}

#endif
