/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/objective/velocity_misfit.h>
#include <deal.II/fe/fe_values.h>
#include <cmath>
namespace aspect
{
  namespace Adjoint
  {
    template <int dim> VelocityMisfit<dim>::VelocityMisfit():target(dim) {}
    template <int dim> void VelocityMisfit<dim>::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      prm.enter_subsection("Velocity misfit");
      prm.declare_entry("Weight","1",Patterns::Double(0),"Constant non-negative objective weight.");
      prm.declare_entry("Functional","squared misfit",Patterns::Selection("squared misfit|linear"),
                        "Squared L2 velocity misfit, or integral of target dot velocity for a linear sign diagnostic.");
      prm.enter_subsection("Target velocity");
      Functions::ParsedFunction<dim>::declare_parameters(prm,dim);
      prm.leave_subsection();
      prm.leave_subsection();
      prm.leave_subsection();
    }
    template <int dim> void VelocityMisfit<dim>::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      prm.enter_subsection("Velocity misfit");
      weight=prm.get_double("Weight");
      linear=prm.get("Functional")=="linear";
      AssertThrow(std::isfinite(weight),ExcMessage("Velocity objective weight must be finite."));
      prm.enter_subsection("Target velocity");
      target.parse_parameters(prm);
      prm.leave_subsection();
      prm.leave_subsection();
      prm.leave_subsection();
    }
    template <int dim> double VelocityMisfit<dim>::integrate(LinearAlgebra::BlockVector *rhs) const
    {
      const auto &intro=this->introspection();
      const auto &fe=this->get_fe();
      FEValues<dim> values(this->get_mapping(),fe,intro.quadratures.velocities,
                           update_values|update_quadrature_points|update_JxW_values);
      std::vector<Tensor<1,dim>> u(values.n_quadrature_points);
      std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
      LinearAlgebra::BlockVector assembled;
      if (rhs)
        {
          assembled.reinit(intro.index_sets.system_partitioning,this->get_mpi_communicator());
          assembled=0;
          assembled.compress(VectorOperation::insert);
          const types::global_dof_index index=0;
          const double zero=0;
          for (unsigned int b=0; b<assembled.n_blocks(); ++b)assembled.block(b).add(0,&index,&zero);
        }
      double objective=0;
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            values.reinit(cell);
            values[intro.extractors.velocities].get_function_values(this->get_solution(),u);
            Vector<double> local(fe.dofs_per_cell);
            for (unsigned int q=0; q<values.n_quadrature_points; ++q)
              {
                Tensor<1,dim> observed;
                for (unsigned int d=0; d<dim; ++d)observed[d]=target.value(values.quadrature_point(q),d);
                const auto seed=linear ? observed : u[q]-observed;
                AssertThrow(std::isfinite(seed.norm_square()),ExcMessage("Nonfinite velocity objective sample."));
                objective+=weight*(linear ? observed*u[q] : .5*seed.norm_square())*values.JxW(q);
                if (rhs)
                  for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                    local[i]+=weight*(seed*values[intro.extractors.velocities].value(i,q))*values.JxW(q);
              }
            if (rhs)
              {
                cell->get_dof_indices(indices);
                this->get_current_constraints().distribute_local_to_global(local,indices,assembled);
              }
          }
      if (rhs)
        {
          assembled.compress(VectorOperation::add);
          *rhs+=assembled;
        }
      return Utilities::MPI::sum(objective,this->get_mpi_communicator());
    }
    template <int dim> double VelocityMisfit<dim>::evaluate() const
    {
      return integrate(nullptr);
    }
    template <int dim> void VelocityMisfit<dim>::assemble_adjoint_right_hand_side(LinearAlgebra::BlockVector &rhs) const
    {
      integrate(&rhs);
    }
    ASPECT_REGISTER_ADJOINT_OBJECTIVE(VelocityMisfit,"velocity misfit",
                                      "Instantaneous Cartesian velocity functional; conservative workflow admission is checked separately.")
  }
}
