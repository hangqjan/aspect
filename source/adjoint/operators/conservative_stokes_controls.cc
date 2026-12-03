/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/conservative_stokes_controls.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/adjoint/operators/stokes_coefficient_vjp.h>
#include <aspect/adiabatic_conditions/function.h>
#include <aspect/simulator.h>
#include <aspect/simulator/assemblers/interface.h>
#include <cmath>
namespace aspect
{
  namespace Adjoint
  {
    template <int dim> ConservativeStokesControls<dim>::ConservativeStokesControls(const Simulator<dim> &simulator)
    {
      this->initialize_simulator(simulator);
    }
    template <int dim> ConservativeStokesControlDuals ConservativeStokesControls<dim>::evaluate(const LinearAlgebra::BlockVector &psi) const
    {
      AssertThrow(this->get_parameters().use_conservative_reference_density_discretization
                  && typeid(this->get_adiabatic_conditions())==typeid(AdiabaticConditions::Function<dim>),
                  ExcMessage("Conservative P0 controls require conservative continuity and an independently prescribed function reference profile."));
      const auto &intro=this->introspection();
      const auto &fe=this->get_fe();
      const auto &comm=this->get_mpi_communicator();
      StokesAdjointSolver<dim> solver(const_cast<Simulator<dim>&>(this->get_simulator()));
      const auto view=solver.assembled_linearization();
      const auto &terms=solver.assembled_stokes_terms();
      StokesCoefficientPullback<dim> pullback(terms, {},standard_stokes_coefficient_derivatives<dim>());
      // FE reads require ghosts; never take a global norm of this view.
      LinearAlgebra::BlockVector ghost(intro.index_sets.system_partitioning,intro.index_sets.system_relevant_partitioning,comm);
      ghost=psi;
      FEValues<dim> values(this->get_mapping(),fe,intro.quadratures.velocities,
                           update_values|update_gradients|update_quadrature_points|update_JxW_values);
      const auto nq=values.n_quadrature_points;
      std::vector<Tensor<1,dim>> u(nq),z(nq),gradp(nq);
      std::vector<SymmetricTensor<2,dim>> epsu(nq),epsz(nq);
      std::vector<double> divu(nq),divz(nq),p(nq);
      ConservativeStokesControlDuals result;
      const auto n=this->get_triangulation().n_active_cells();
      result.volumes.reinit(n);
      result.additive_viscosity.reinit(n);
      result.log_viscosity.reinit(n);
      result.buoyancy_density.reinit(n);
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            values.reinit(cell);
            MaterialModel::MaterialModelInputs<dim> in(values,cell,intro,this->get_current_linearization_point());
            in.requested_properties=MaterialModel::MaterialProperties::equation_of_state_properties|MaterialModel::MaterialProperties::additional_outputs|MaterialModel::MaterialProperties::viscosity;
            MaterialModel::MaterialModelOutputs<dim> out(nq,intro.n_compositional_fields);
            for (const auto &term : terms.stokes_system)term->create_additional_material_model_outputs(out);
            this->get_material_model().evaluate(in,out);
            values[intro.extractors.velocities].get_function_values(this->get_solution(),u);
            values[intro.extractors.velocities].get_function_symmetric_gradients(this->get_solution(),epsu);
            values[intro.extractors.velocities].get_function_divergences(this->get_solution(),divu);
            values[intro.extractors.velocities].get_function_values(ghost,z);
            values[intro.extractors.velocities].get_function_symmetric_gradients(ghost,epsz);
            values[intro.extractors.velocities].get_function_divergences(ghost,divz);
            values[intro.extractors.pressure].get_function_values(ghost,p);
            values[intro.extractors.pressure].get_function_gradients(ghost,gradp);
            std::vector<StokesCoefficientPoint<dim>> points(nq);
            std::vector<StokesResidualCotangent<dim>> seeds(nq);
            for (unsigned int q=0; q<nq; ++q)
              {
                points[q].velocity=u[q];
                points[q].strain_rate=epsu[q];
                points[q].divergence=divu[q];
                points[q].JxW=values.JxW(q);
                points[q].gravity=this->get_gravity_model().gravity_vector(values.quadrature_point(q));
                points[q].reference_density=this->get_adiabatic_conditions().density(values.quadrature_point(q));
                seeds[q].velocity=z[q];
                seeds[q].strain_rate=epsz[q];
                seeds[q].divergence=divz[q];
                seeds[q].pressure=p[q];
                seeds[q].pressure_gradient=gradp[q];
              }
            MaterialModelOutputAdjoints<dim> material(nq);
            StokesReferenceSampleAdjoints reference(nq);
            pullback.add(terms, {}, {points,seeds,view.pressure_scaling,StokesCoefficientSampling::unaveraged},material,reference);
            const auto e=cell->active_cell_index();
            for (unsigned int q=0; q<nq; ++q)
              {
                AssertThrow(std::isfinite(out.viscosities[q]) && out.viscosities[q]>0,ExcMessage("P0 log-viscosity controls require positive viscosity."));
                result.volumes[e]+=values.JxW(q);
                result.additive_viscosity[e]-=material.viscosities[q];
                result.log_viscosity[e]-=out.viscosities[q]*material.viscosities[q];
                result.buoyancy_density[e]-=material.densities[q];
              }
          }
      return result;
    }
#define INSTANTIATE(dim) template class ConservativeStokesControls<dim>;
    ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
  }
}
