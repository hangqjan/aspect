/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/objective/velocity_misfit.h>
#include <deal.II/fe/fe_values.h>
#include <cmath>
#include <aspect/utilities.h>
#include <aspect/geometry_model/interface.h>
#include <map>
#include <sstream>
namespace aspect
{
  namespace Adjoint
  {
    template <int dim> VelocityMisfit<dim>::VelocityMisfit():target(dim) {}
    template <int dim> void VelocityMisfit<dim>::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      prm.enter_subsection("Velocity misfit");
      prm.declare_entry("Integration domain","volume",Patterns::Selection("volume|top"),
                        "Integrate the velocity objective and its derivative over the volume or top boundary.");
      prm.declare_entry("Weight","1",Patterns::Double(0),"Constant non-negative objective weight.");
      prm.declare_entry("Velocity samples file","",Patterns::Anything(),
                        "Quadrature samples in serial cell order. MPI uses exact coordinates, "
                        "one position followed by one velocity in SI units per point. Overrides Target velocity.");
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
      top_only=prm.get("Integration domain")=="top";
      const auto filename = prm.get("Velocity samples file");
      observations.clear();
      if (!filename.empty())
        {
          std::istringstream input(Utilities::read_and_distribute_file_content(filename,this->get_mpi_communicator()));
          while (input >> std::ws && !input.eof())
            {
              Point<dim> position;
              Tensor<1,dim> velocity;
              for (unsigned int d=0; d<dim; ++d)
                input >> position[d];
              for (unsigned int d=0; d<dim; ++d)
                input >> velocity[d];
              AssertThrow(input && std::isfinite(position.norm()) && std::isfinite(velocity.norm()),
                          ExcMessage("Malformed velocity samples."));
              observations.emplace_back(position,velocity);
            }
          AssertThrow(!observations.empty(),ExcMessage("Empty velocity samples file."));
        }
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
      const auto flags=update_values|update_quadrature_points|update_JxW_values;
      std::unique_ptr<FEValues<dim>> volume;
      std::unique_ptr<FEFaceValues<dim>> face;
      types::boundary_id top=numbers::invalid_boundary_id;
      if (top_only)
        {
          top=this->get_geometry_model().translate_symbolic_boundary_name_to_id("top");
          face=std::make_unique<FEFaceValues<dim>>(this->get_mapping(),fe,intro.face_quadratures.velocities,flags);
        }
      else
        volume=std::make_unique<FEValues<dim>>(this->get_mapping(),fe,intro.quadratures.velocities,flags);
      std::vector<Tensor<1,dim>> u(top_only ? face->n_quadrature_points : volume->n_quadrature_points);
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
      std::size_t sample=0;
      const auto comm=this->get_mpi_communicator();
      const bool distributed=!observations.empty() && Utilities::MPI::n_mpi_processes(comm)>1;
      // The reference file is replicated. Match exact round-trip coordinates
      // independently of the order in which p4est partitions the cells.
      const auto less=[](const Point<dim> &a,const Point<dim> &b)
      {
        for (unsigned int d=0; d<dim; ++d)
          if (a[d]!=b[d])
            return a[d]<b[d];
        return false;
      };
      std::map<Point<dim>,std::size_t,decltype(less)> lookup(less);
      std::vector<unsigned int> hits(distributed ? observations.size() : 0);
      if (distributed)
        for (std::size_t i=0; i<observations.size(); ++i)
          AssertThrow(lookup.emplace(observations[i].first,i).second,
                      ExcMessage("Duplicate velocity sample coordinate."));
      unsigned int matched=1;
      // Share the observation, quadrature weights and condensed RHS for
      // both integration domains.
      const auto integrate_samples=[&](const auto &cell, const FEValuesBase<dim> &values)
      {
        values[intro.extractors.velocities].get_function_values(this->get_solution(),u);
        Vector<double> local(fe.dofs_per_cell);
        for (unsigned int q=0; q<values.n_quadrature_points; ++q)
          {
            Tensor<1,dim> observed;
            if (observations.empty())
              for (unsigned int d=0; d<dim; ++d)
                observed[d]=target.value(values.quadrature_point(q),d);
            else if (distributed)
              {
                const auto it=lookup.find(values.quadrature_point(q));
                if (it==lookup.end())
                  matched=0;
                else
                  {
                    observed=observations[it->second].second;
                    ++hits[it->second];
                  }
              }
            else
              {
                const auto &point = values.quadrature_point(q);
                AssertThrow(sample<observations.size() &&
                            observations[sample].first.distance(point)<=1e-12*std::max(1.,point.norm()),
                            ExcMessage("Velocity sample coordinates or order do not match the mesh."));
                observed = observations[sample++].second;
              }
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
      };
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            if (top_only)
              {
                for (const unsigned int f : cell->face_indices())
                  if (cell->face(f)->at_boundary() && cell->face(f)->boundary_id()==top)
                    {
                      face->reinit(cell,f);
                      integrate_samples(cell,*face);
                    }
              }
            else
              {
                volume->reinit(cell);
                integrate_samples(cell,*volume);
              }
          }
      if (distributed)
        {
          std::vector<unsigned int> counts(hits.size());
          Utilities::MPI::sum(hits,comm,counts);
          AssertThrow(Utilities::MPI::min(matched,comm)==1 &&
                      std::all_of(counts.begin(),counts.end(),[](unsigned int n) {return n==1;}),
                      ExcMessage("Expected one global quadrature point per velocity sample."));
        }
      else
        AssertThrow(sample==observations.size(),ExcMessage("Unexpected extra velocity samples."));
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
