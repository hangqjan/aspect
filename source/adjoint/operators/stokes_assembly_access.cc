/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/simulator.h>
#include <cmath>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    const Assemblers::Manager<dim> &StokesAdjointSolver<dim>::assembled_stokes_terms() const
    {
      return *simulator.assemblers;
    }

    template <int dim>
    LinearAlgebra::BlockVector StokesAdjointSolver<dim>::pressure_mean_functional() const
    {
      const auto &intro=this->introspection();
      const auto &fe=this->get_fe();
      const auto &mode=this->get_parameters().pressure_normalization;
      AssertThrow(mode=="surface" || mode=="volume",ExcMessage("Conservative transpose requires a surface or volume pressure gauge."));
      const auto comm=this->get_mpi_communicator();
      LinearAlgebra::BlockVector mean(intro.index_sets.system_partitioning,comm);
      mean=0;
      mean.compress(VectorOperation::insert);
      const types::global_dof_index empty_index=0;
      const double empty_value=0;
      for (unsigned int b=0; b<mean.n_blocks(); ++b)mean.block(b).add(0,&empty_index,&empty_value);
      FEValues<dim> volume(this->get_mapping(),fe,intro.quadratures.pressure,update_values|update_JxW_values);
      FEFaceValues<dim> surface(this->get_mapping(),fe,intro.face_quadratures.pressure,update_values|update_JxW_values);
      const auto top=mode=="surface" ? this->get_geometry_model().translate_symbolic_boundary_name_to_id("top") : 0;
      double measure=0;
      std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(indices);
            Vector<double> local(fe.dofs_per_cell);
            const auto integrate=[&](const FEValuesBase<dim> &values)
            {
              for (unsigned int q=0; q<values.n_quadrature_points; ++q)
                {
                  measure+=values.JxW(q);
                  for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                    local[i]+=values[intro.extractors.pressure].value(i,q)*values.JxW(q);
                }
            };
            if (mode=="volume")
              {
                volume.reinit(cell);
                integrate(volume);
              }
            else
              for (const auto f : cell->face_indices())
                if (cell->face(f)->at_boundary() && cell->face(f)->boundary_id()==top)
                  {
                    surface.reinit(cell,f);
                    integrate(surface);
                  }
            simulator.current_constraints.distribute_local_to_global(local,indices,mean);
          }
      mean.compress(VectorOperation::add);
      measure=dealii::Utilities::MPI::sum(measure,comm);
      AssertThrow(std::isfinite(measure) && measure>0,ExcMessage("Pressure gauge has zero or invalid measure."));
      mean/=measure;
      return mean;
    }
#define INSTANTIATE(dim) \
  template const Assemblers::Manager<dim> &StokesAdjointSolver<dim>::assembled_stokes_terms() const; \
  template LinearAlgebra::BlockVector StokesAdjointSolver<dim>::pressure_mean_functional() const;
    ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
  }
}
