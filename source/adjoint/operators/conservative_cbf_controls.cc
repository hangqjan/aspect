/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/conservative_cbf_controls.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/adjoint/operators/stokes_coefficient_vjp.h>
#include <aspect/simulator/assemblers/interface.h>
#include <aspect/simulator.h>
#include <aspect/adiabatic_conditions/function.h>
#include <cmath>
#include <aspect/geometry_model/spherical_shell.h>
namespace aspect
{
  namespace Adjoint
  {
    template<int dim> ConservativeCBFControls<dim>::ConservativeCBFControls(const Simulator<dim> &simulator):density(simulator)
    {
      this->initialize_simulator(simulator);
      AssertThrow(this->get_parameters().use_conservative_reference_density_discretization
                  && typeid(this->get_adiabatic_conditions())==typeid(AdiabaticConditions::Function<dim>),
                  ExcMessage("CBF physical controls require conservative continuity and an independently prescribed native Function reference density."));
    }
    template<int dim> const Q1DensityControl<dim> &ConservativeCBFControls<dim>::density_space() const
    {
      return density;
    }
    template<int dim> ConservativeCBFControlGradients ConservativeCBFControls<dim>::evaluate(
      const LinearAlgebra::BlockVector &positive_adjoint,const std::vector<ConservativeCBFResult<dim>> &direct_paths) const
    {
      const auto &intro=this->introspection();
      const auto &fe=this->get_fe();
      const auto comm=this->get_mpi_communicator();
      StokesAdjointSolver<dim> access(const_cast<Simulator<dim>&>(this->get_simulator()));
      const auto view=access.assembled_linearization();
      const auto &terms=access.assembled_stokes_terms();
      StokesCoefficientPullback<dim> pullback(terms, {},standard_stokes_coefficient_derivatives<dim>());
      ConservativeCBFControlGradients result;
      const auto nc=this->get_triangulation().n_active_cells();
      result.volumes.reinit(nc);
      result.additive_viscosity_dual.reinit(nc);
      result.log_viscosity_dual.reinit(nc);
      result.q1_density_dual=density.vector();
      result.q1_density_dual=0;
      result.q1_density_dual.compress(VectorOperation::insert);
      const types::global_dof_index zero_index=0;
      const double zero=0;
      result.q1_density_dual.add(0,&zero_index,&zero);
      LinearAlgebra::BlockVector ghost(intro.index_sets.system_partitioning,intro.index_sets.system_relevant_partitioning,comm);
      ghost=positive_adjoint;
      FEValues<dim> values(this->get_mapping(),fe,intro.quadratures.velocities,update_values|update_gradients|update_quadrature_points|update_JxW_values);
      const auto nq=values.n_quadrature_points;
      std::vector<Tensor<1,dim>> u(nq),z(nq),gradient(nq);
      std::vector<SymmetricTensor<2,dim>> eps_u(nq),eps_z(nq);
      std::vector<double> div_u(nq),div_z(nq),pressure(nq);
      for (const auto &cell:this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned())
          {
            values.reinit(cell);
            MaterialModel::MaterialModelInputs<dim> in(values,cell,intro,this->get_current_linearization_point());
            MaterialModel::MaterialModelOutputs<dim> out(nq,intro.n_compositional_fields);
            in.requested_properties=MaterialModel::MaterialProperties::equation_of_state_properties|MaterialModel::MaterialProperties::additional_outputs|MaterialModel::MaterialProperties::viscosity;
            for (const auto &term:terms.stokes_system)term->create_additional_material_model_outputs(out);
            this->get_material_model().evaluate(in,out);
            values[intro.extractors.velocities].get_function_values(this->get_solution(),u);
            values[intro.extractors.velocities].get_function_symmetric_gradients(this->get_solution(),eps_u);
            values[intro.extractors.velocities].get_function_divergences(this->get_solution(),div_u);
            values[intro.extractors.velocities].get_function_values(ghost,z);
            values[intro.extractors.velocities].get_function_symmetric_gradients(ghost,eps_z);
            values[intro.extractors.velocities].get_function_divergences(ghost,div_z);
            values[intro.extractors.pressure].get_function_values(ghost,pressure);
            values[intro.extractors.pressure].get_function_gradients(ghost,gradient);
            std::vector<StokesCoefficientPoint<dim>> points(nq);
            std::vector<StokesResidualCotangent<dim>> seeds(nq);
            for (unsigned int q=0; q<nq; ++q)
              {
                points[q].velocity=u[q];
                points[q].strain_rate=eps_u[q];
                points[q].divergence=div_u[q];
                points[q].JxW=values.JxW(q);
                points[q].gravity=this->get_gravity_model().gravity_vector(values.quadrature_point(q));
                points[q].reference_density=this->get_adiabatic_conditions().density(values.quadrature_point(q));
                seeds[q].velocity=z[q];
                seeds[q].strain_rate=eps_z[q];
                seeds[q].divergence=div_z[q];
                seeds[q].pressure=pressure[q];
                seeds[q].pressure_gradient=gradient[q];
              }
            MaterialModelOutputAdjoints<dim> material(nq);
            StokesReferenceSampleAdjoints reference(nq);
            pullback.add(terms, {}, {points,seeds,view.pressure_scaling,StokesCoefficientSampling::unaveraged},material,reference);
            const auto e=cell->active_cell_index();
            for (unsigned int q=0; q<nq; ++q)
              {
                result.volumes[e]+=values.JxW(q);
                result.additive_viscosity_dual[e]-=material.viscosities[q];
                AssertThrow(std::isfinite(out.viscosities[q]) && out.viscosities[q]>0,ExcMessage("CBF log-viscosity controls require positive finite eta."));
              result.log_viscosity_dual[e]-=out.viscosities[q]*material.viscosities[q];
                material.densities[q]*=-1;
              }
            density.add_volume_samples(cell,values.get_quadrature_points(),material.densities,result.q1_density_dual);
          }
      for (const auto &path:direct_paths)for (const auto &seeds:path.material)
          {
            if (!seeds.volume_points.empty())
              {
                const auto e=seeds.cell->active_cell_index();
                MaterialModel::MaterialModelInputs<dim> in(seeds.volume_points.size(),intro.n_compositional_fields);
                // Evaluate eta on the same actual CBF quadrature/state as its
                // forward postprocessor, before the log-control contraction.
                std::vector<Point<dim>> unit;
                for (const auto &point:seeds.volume_points)unit.push_back(this->get_mapping().transform_real_to_unit_cell(seeds.cell,point));
                FEValues<dim> cbf(this->get_mapping(),fe,Quadrature<dim>(unit),update_values|update_gradients|update_quadrature_points);
                cbf.reinit(seeds.cell);
                in.reinit(cbf,seeds.cell,intro,this->get_solution());
                in.requested_properties=MaterialModel::MaterialProperties::viscosity;
                MaterialModel::MaterialModelOutputs<dim> out(seeds.volume_points.size(),intro.n_compositional_fields);
                this->get_material_model().evaluate(in,out);
                for (unsigned int q=0; q<seeds.viscosity.size(); ++q)
                  {
                    result.additive_viscosity_dual[e]+=seeds.viscosity[q];
                    AssertThrow(std::isfinite(out.viscosities[q]) && out.viscosities[q]>0,ExcMessage("CBF log-viscosity controls require positive finite eta."));
                  result.log_viscosity_dual[e]+=out.viscosities[q]*seeds.viscosity[q];
                  }
                density.add_volume_samples(seeds.cell,seeds.volume_points,seeds.volume_density,result.q1_density_dual);
              }
            if (!seeds.support_points.empty())density.add_boundary_samples(seeds.cell,seeds.support_points,seeds.support_density,result.q1_density_dual);
          }
      result.q1_density_dual.compress(VectorOperation::add);
      result.q1_density_riesz=density.riesz(result.q1_density_dual);
      return result;
    }
    template<int dim> WeightedRepresentativeViscosityDuals
    ConservativeCBFControls<dim>::weighted_representative_viscosity_vjp(
      const LinearAlgebra::BlockVector &delta,const double mass_sum,const double alpha) const
    {
      AssertThrow(dim==3 && Utilities::MPI::n_mpi_processes(this->get_mpi_communicator())==1
                  && typeid(this->get_geometry_model())==typeid(GeometryModel::SphericalShell<dim>)
                  && !this->get_parameters().use_bfbt
                  && this->get_fe().base_element(this->introspection().base_elements.velocities).degree==2
                  && this->get_fe().base_element(this->introspection().base_elements.pressure).degree==1
                  && this->get_parameters().material_averaging==MaterialModel::MaterialAveraging::none,
                  ExcMessage("Weighted representative viscosity correction requires the validated serial native Q2/Q1 shell with unaveraged coefficients and standard (non-BFBT) pressure mass."));
      AssertThrow(std::isfinite(mass_sum) && mass_sum>0 && std::isfinite(alpha),
                  ExcMessage("Weighted representative viscosity correction requires finite alpha and positive finite pressure-mass pairing."));
      const auto &intro=this->introspection();
      const auto &partition=intro.index_sets.system_partitioning;
      AssertThrow(delta.n_blocks()==partition.size(),ExcMessage("Representative delta needs the owned full-system physical layout."));
      for(unsigned int b=0;b<partition.size();++b)
        {
          AssertThrow(!delta.block(b).has_ghost_elements() && delta.block(b).locally_owned_elements()==partition[b],
                      ExcMessage("Representative delta needs the owned full-system physical layout."));
          for(const auto i:partition[b])AssertThrow(std::isfinite(delta.block(b)[i]),ExcMessage("Representative delta must be finite."));
        }
      const auto view=StokesAdjointSolver<dim>(const_cast<Simulator<dim>&>(this->get_simulator())).assembled_linearization();
      WeightedRepresentativeViscosityDuals result;
      result.additive_viscosity.reinit(this->get_triangulation().n_active_cells());
      result.log_viscosity.reinit(this->get_triangulation().n_active_cells());
      FEValues<dim> values(this->get_mapping(),this->get_fe(),intro.quadratures.velocities,
                           update_values|update_gradients|update_quadrature_points|update_JxW_values);
      std::vector<double> pressure(values.n_quadrature_points);
      for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
        {
          values.reinit(cell);
          values[intro.extractors.pressure].get_function_values(delta,pressure);
          MaterialModel::MaterialModelInputs<dim> in(values,cell,intro,this->get_current_linearization_point());
          MaterialModel::MaterialModelOutputs<dim> out(values.n_quadrature_points,intro.n_compositional_fields);
          this->get_material_model().evaluate(in,out);
          const auto e=cell->active_cell_index();
          for(unsigned int q=0;q<values.n_quadrature_points;++q)
            {
              AssertThrow(std::isfinite(out.viscosities[q]) && out.viscosities[q]>0,
                          ExcMessage("Representative viscosity correction requires positive finite eta."));
              const double term=alpha*view.pressure_scaling*pressure[q]*values.JxW(q)/(mass_sum*out.viscosities[q]*out.viscosities[q]);
              AssertThrow(std::isfinite(term),ExcMessage("Nonfinite representative viscosity covector."));
              result.additive_viscosity[e]+=term;
              result.log_viscosity[e]+=out.viscosities[q]*term;
            }
        }
      return result;
    }
#define INSTANTIATE(dim) template class ConservativeCBFControls<dim>;
    ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
  }
}
