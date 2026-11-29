/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.
*/

#include <aspect/adjoint/observation/volume_field_observation.h>

#include <aspect/geometry_model/interface.h>

namespace aspect
{
  namespace Adjoint
  {
    namespace Observation
    {
      template <int dim>
      VolumeFieldObservation<dim>::VolumeFieldObservation()
        : source(Source::function),
          target_function(1),
          coordinate_system(Utilities::Coordinates::cartesian)
      {}

      template <int dim>
      void VolumeFieldObservation<dim>::declare_parameters(ParameterHandler &prm)
      {
        prm.declare_entry("Observation source", "function",
                          Patterns::Selection("function|file"),
                          "Reference-data source for this terminal scalar-field "
                          "misfit. A file is read once and interpolated into the "
                          "current ASPECT finite-element space.");

        prm.declare_entry("Coordinate system", "cartesian",
                          Patterns::Selection("cartesian|spherical|depth"),
                          "Coordinate system used to evaluate the terminal target "
                          "and weight functions.");

        prm.enter_subsection("Target function");
        {
          Functions::ParsedFunction<dim>::declare_parameters(prm, 1);
          prm.declare_entry("Function expression", "0", Patterns::Anything(),
                            "Target final scalar field.");
        }
        prm.leave_subsection();

        StructuredDataVolumeFieldReader<dim>::declare_parameters(prm);
      }

      template <int dim>
      void VolumeFieldObservation<dim>::parse_parameters(ParameterHandler &prm)
      {
        const std::string source_name = prm.get("Observation source");
        if (source_name == "function")
          source = Source::function;
        else if (source_name == "file")
          source = Source::file;
        else
          AssertThrow(false,
                      ExcMessage("Unsupported terminal observation source '" + source_name +
                                 "'. Supported sources: function, file."));
        coordinate_system = Utilities::Coordinates::string_to_coordinate_system(
                              prm.get("Coordinate system"));

        prm.enter_subsection("Target function");
        {
          try
            {
              target_function.parse_parameters(prm);
            }
          catch (...)
            {
              std::cerr << "ERROR: FunctionParser failed to parse terminal target function\n"
                        << "with expression\n\t'" << prm.get("Function expression") << "'\n";
              throw;
            }
        }
        prm.leave_subsection();

        if (source == Source::file)
          {
            prm.enter_subsection("Observation file");
            const std::string format = prm.get("Format");
            prm.leave_subsection();
            AssertThrow(format == "structured data",
                        ExcMessage("Unsupported terminal observation file format '" +
                                   format + "'. Supported formats: structured data."));

            file_reader = std::make_unique<StructuredDataVolumeFieldReader<dim>>();
            file_reader->initialize_simulator(this->get_simulator());
            file_reader->parse_parameters(prm);
          }
      }

      template <int dim>
      void VolumeFieldObservation<dim>::initialize(const AdvectionField &field)
      {
        if (source != Source::file)
          return;
        AssertThrow(file_reader != nullptr, ExcInternalError());
        file_reader->materialize(field);
      }

      template <int dim>
      double VolumeFieldObservation<dim>::value(const Point<dim> &position) const
      {
        AssertThrow(source == Source::function,
                    ExcMessage("A materialized file observation must be evaluated "
                               "through FEValues, not pointwise."));
        const Utilities::NaturalCoordinate<dim> point =
          this->get_geometry_model().cartesian_to_other_coordinates(position,
                                                                     coordinate_system);
        return target_function.value(
                 Utilities::convert_array_to_point<dim>(point.get_coordinates()));
      }

      template <int dim>
      bool VolumeFieldObservation<dim>::uses_materialized_file() const
      {
        return source == Source::file;
      }

      template <int dim>
      const LinearAlgebra::BlockVector &
      VolumeFieldObservation<dim>::file_state() const
      {
        AssertThrow(source == Source::file && file_reader != nullptr,
                    ExcMessage("No terminal file observation has been configured."));
        return file_reader->field_state();
      }
    }
  }
}

namespace aspect
{
#define INSTANTIATE(dim) template class Adjoint::Observation::VolumeFieldObservation<dim>;
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}
