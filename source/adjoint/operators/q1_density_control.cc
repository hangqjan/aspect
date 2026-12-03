/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/q1_density_control.h>
#include <aspect/simulator.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/base/quadrature_lib.h>
#include <cmath>
namespace aspect
{
  namespace Adjoint
  {
    template<int dim> Q1DensityControl<dim>::Q1DensityControl(const Simulator<dim> &simulator)
      :element(1)
    {
      this->initialize_simulator(simulator);
      controls.reinit(this->get_triangulation());
      controls.distribute_dofs(element);
      DoFTools::extract_locally_relevant_dofs(controls,relevant_indices);
      AffineConstraints<double> hanging(relevant_indices);
      DoFTools::make_hanging_node_constraints(controls,hanging);
      hanging.close();
      AssertThrow(Utilities::MPI::max(hanging.n_constraints(),this->get_mpi_communicator())==0 && this->get_geometry_model().get_periodic_boundary_pairs().empty(),
                  ExcMessage("Q1 density controls currently require a fixed nonperiodic mesh without hanging constraints."));
    }
    template<int dim> const DoFHandler<dim> &Q1DensityControl<dim>::dof_handler() const
    {
      return controls;
    }
    template<int dim> const IndexSet &Q1DensityControl<dim>::owned() const
    {
      return controls.locally_owned_dofs();
    }
    template<int dim> const IndexSet &Q1DensityControl<dim>::relevant() const
    {
      return relevant_indices;
    }
    template<int dim> LinearAlgebra::Vector Q1DensityControl<dim>::vector() const
    {
      return LinearAlgebra::Vector(owned(),this->get_mpi_communicator());
    }
    template<int dim> LinearAlgebra::Vector Q1DensityControl<dim>::ghosted(const LinearAlgebra::Vector &v) const
    {
      LinearAlgebra::Vector result(owned(),relevant(),this->get_mpi_communicator());
      result=v;
      return result;
    }
    template<int dim> std::vector<double> Q1DensityControl<dim>::sample(
      const typename DoFHandler<dim>::active_cell_iterator &state_cell,const std::vector<Point<dim>> &points,const LinearAlgebra::Vector &values) const
    {
      typename DoFHandler<dim>::active_cell_iterator cell(&controls.get_triangulation(),state_cell->level(),state_cell->index(),&controls);
      std::vector<types::global_dof_index> indices(element.dofs_per_cell);
      cell->get_dof_indices(indices);
      std::vector<double> result(points.size());
      for (unsigned int q=0; q<points.size(); ++q)
        {
          const auto unit=this->get_mapping().transform_real_to_unit_cell(state_cell,points[q]);
          for (unsigned int i=0; i<indices.size(); ++i)result[q]+=element.shape_value(i,unit)*values[indices[i]];
          AssertThrow(std::isfinite(result[q]),ExcMessage("Nonfinite Q1 density control sample."));
        }
      return result;
    }
    template<int dim> void Q1DensityControl<dim>::scatter(
      const typename DoFHandler<dim>::active_cell_iterator &state_cell,const std::vector<Point<dim>> &points,
      const std::vector<double> &seeds,LinearAlgebra::Vector &dual) const
    {
      AssertThrow(points.size()==seeds.size() && dual.locally_owned_elements()==owned(),ExcMessage("Q1 density pullback has mismatched samples or partition."));
      typename DoFHandler<dim>::active_cell_iterator cell(&controls.get_triangulation(),state_cell->level(),state_cell->index(),&controls);
      std::vector<types::global_dof_index> indices(element.dofs_per_cell);
      cell->get_dof_indices(indices);
      Vector<double> local(element.dofs_per_cell);
      for (unsigned int q=0; q<points.size(); ++q)
        {
          AssertThrow(std::isfinite(seeds[q]),ExcMessage("Nonfinite Q1 density sample covector."));
          const auto unit=this->get_mapping().transform_real_to_unit_cell(state_cell,points[q]);
          for (unsigned int i=0; i<indices.size(); ++i)local[i]+=element.shape_value(i,unit)*seeds[q];
        }
      dual.add(indices,local);
    }
    template<int dim> void Q1DensityControl<dim>::add_volume_samples(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                                                     const std::vector<Point<dim>> &points,const std::vector<double> &seeds,LinearAlgebra::Vector &dual) const
    {
      scatter(cell,points,seeds,dual);
    }
    template<int dim> void Q1DensityControl<dim>::add_boundary_samples(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                                                       const std::vector<Point<dim>> &points,const std::vector<double> &seeds,LinearAlgebra::Vector &dual) const
    {
      scatter(cell,points,seeds,dual);
    }
    template<int dim> void Q1DensityControl<dim>::mass_vmult(LinearAlgebra::Vector &dst,const LinearAlgebra::Vector &src) const
    {
      const auto input=ghosted(src);
      dst.reinit(owned(),this->get_mpi_communicator());
      dst=0;
      dst.compress(VectorOperation::insert);
      const types::global_dof_index index=0;
      const double zero=0;
      dst.add(0,&index,&zero);
      FEValues<dim> values(this->get_mapping(),element,QGauss<dim>(2),update_values|update_JxW_values);
      std::vector<double> field(values.n_quadrature_points);
      for (const auto &cell:controls.active_cell_iterators())if (cell->is_locally_owned())
          {
            values.reinit(cell);
            values.get_function_values(input,field);
            Vector<double> local(element.dofs_per_cell);
            for (unsigned int q=0; q<field.size(); ++q)for (unsigned int i=0; i<element.dofs_per_cell; ++i)local[i]+=values.shape_value(i,q)*field[q]*values.JxW(q);
            cell->distribute_local_to_global(local,dst);
          }
      dst.compress(VectorOperation::add);
    }
    template<int dim> LinearAlgebra::Vector Q1DensityControl<dim>::riesz(const LinearAlgebra::Vector &dual) const
    {
      struct Mass
      {
        const Q1DensityControl &space;
        void vmult(LinearAlgebra::Vector &dst,const LinearAlgebra::Vector &src) const
        {
          space.mass_vmult(dst,src);
        }
      } mass {*this};
      auto result=vector();
      result=0;
      const double norm=dual.l2_norm();
      if (norm>0)
        {
          SolverControl control(3000,1e-12*norm);
          SolverCG<LinearAlgebra::Vector> solver(control);
          solver.solve(mass,result,dual,PreconditionIdentity());
        }
      return result;
    }
#define INSTANTIATE(dim) template class Q1DensityControl<dim>;
    ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
  }
}
