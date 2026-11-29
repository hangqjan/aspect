/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.
*/

#include <aspect/adjoint/observation/volume_field_file_reader.h>

#include <deal.II/numerics/vector_tools.h>

#include <algorithm>
#include <cctype>
#include <vector>
#include <iterator>

namespace aspect
{
  namespace Adjoint
  {
    namespace Observation
    {
      template <int dim>
      void
      StructuredDataVolumeFieldReader<dim>::declare_parameters(ParameterHandler &prm)
      {
        prm.enter_subsection("Observation file");
        {
          prm.declare_entry("Format", "structured data",
                            Patterns::Anything(),
                            "Persisted volume-observation format. The structured "
                            "data reader uses ASPECT's AsciiDataInitial and "
                            "StructuredDataLookup infrastructure; additional file "
                            "readers can be selected here in the future.");
          prm.declare_entry("Data column", "observation", Patterns::Anything(),
                            "Name of the scalar data column to use. Names are matched "
                            "exactly first, then case-insensitively when that gives an "
                            "unambiguous result.");
        }
        prm.leave_subsection();
        Utilities::AsciiDataInitial<dim>::declare_parameters(
          prm, ".", "observation.txt", "Observation file");
      }



      template <int dim>
      void
      StructuredDataVolumeFieldReader<dim>::initialize_simulator(
        const Simulator<dim> &simulator)
      {
        Utilities::AsciiDataInitial<dim>::initialize_simulator(simulator);
      }



      template <int dim>
      void
      StructuredDataVolumeFieldReader<dim>::parse_parameters(ParameterHandler &prm)
      {
        prm.enter_subsection("Observation file");
        data_column = prm.get("Data column");
        AssertThrow(!data_column.empty(),
                    ExcMessage("Adjoint terminal structured observation Data column "
                               "must not be empty."));
        prm.leave_subsection();
        Utilities::AsciiDataInitial<dim>::parse_parameters(prm, "Observation file");
      }



      template <int dim>
      void
      StructuredDataVolumeFieldReader<dim>::materialize(const AdvectionField &field)
      {
        if (observation != nullptr)
          return;

        AssertThrow(!field.is_discontinuous(this->introspection()),
                    ExcMessage("Structured terminal observations currently require "
                               "a continuous scalar finite element."));

        // Passing an unspecified component count lets StructuredDataLookup
        // discover the named columns in ASCII or NetCDF input.
        Utilities::AsciiDataInitial<dim>::initialize(numbers::invalid_unsigned_int);
        const std::vector<std::string> column_names =
          this->slice_data ? this->slice_lookup->get_column_names()
          : this->lookup->get_column_names();
        auto column = std::find(column_names.begin(), column_names.end(), data_column);

        // ASCII input normalizes column names to lower case, while NetCDF
        // preserves them. Prefer an exact match so the NetCDF convention is
        // respected, then accept one unambiguous case-insensitive match to
        // retain ASPECT's convenient ASCII behavior.
        if (column == column_names.end())
          {
            const auto lower_case = [](std::string name)
            {
              std::transform(name.begin(), name.end(), name.begin(),
                             [](const unsigned char character)
              {
                return std::tolower(character);
              });
              return name;
            };
            const std::string folded_name = lower_case(data_column);
            for (auto candidate = column_names.begin();
                 candidate != column_names.end(); ++candidate)
              if (lower_case(*candidate) == folded_name)
                {
                  AssertThrow(column == column_names.end(),
                              ExcMessage("More than one data column matches '" +
                                         data_column + "' ignoring case. Please use "
                                         "the exact column name."));
                  column = candidate;
                }
          }

        AssertThrow(column != column_names.end(),
                    ExcMessage("There is no data column named " + data_column +
                               " in the current data file. Please check the name and "
                               "the first line not starting with '#' of your data file."));
        data_component = static_cast<unsigned int>(
                           std::distance(column_names.begin(), column));

        LinearAlgebra::BlockVector materialized(
          this->introspection().index_sets.system_partitioning,
          this->get_mpi_communicator());
        materialized = 0.0;

        const unsigned int component = field.component_index(this->introspection());
        VectorFunctionFromScalarFunctionObject<dim> source_function(
          [this](const Point<dim> &position) -> double
        {
          return Utilities::AsciiDataInitial<dim>::get_data_component(position, data_component);
        }, component, this->introspection().n_components);

        ComponentMask component_mask(this->introspection().n_components, false);
        component_mask.set(component, true);
        VectorTools::interpolate(this->get_mapping(), this->get_dof_handler(),
                                 source_function, materialized, component_mask);
        materialized.compress(VectorOperation::insert);
        this->get_current_constraints().distribute(materialized);

        observation = std::make_unique<LinearAlgebra::BlockVector>();
        observation->reinit(this->introspection().index_sets.system_partitioning,
                            this->introspection().index_sets.system_relevant_partitioning,
                            this->get_mpi_communicator());
        *observation = materialized;
        for (unsigned int block = 0; block < observation->n_blocks(); ++block)
          observation->block(block).update_ghost_values();
      }



      template <int dim>
      const LinearAlgebra::BlockVector &
      StructuredDataVolumeFieldReader<dim>::field_state() const
      {
        AssertThrow(observation != nullptr, ExcInternalError());
        return *observation;
      }
    }
  }
}

namespace aspect
{
#define INSTANTIATE(dim) \
  template class Adjoint::Observation::VolumeFieldFileReader<dim>; \
  template class Adjoint::Observation::StructuredDataVolumeFieldReader<dim>;
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}
