/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#pragma once
#include <aspect/adjoint/operators/stokes_coefficient_vjp.h>
#include <aspect/adjoint/operators/stokes_gauged_diagnostic.h>
#include <aspect/simulator/assemblers/stokes.h>
#include <fstream>
#include <iomanip>

namespace native_checks
{
  template <int dim> aspect::Assemblers::Manager<dim> *&manager()
  {
    static aspect::Assemblers::Manager<dim> *value=nullptr;
    return value;
  }

  template <int dim> void run(const aspect::SimulatorAccess<dim> &sim)
  {
    using namespace dealii;
    namespace LA=aspect::LinearAlgebra;
    using namespace aspect::Adjoint;
    StokesAdjointSolver<dim> access(const_cast<aspect::Simulator<dim>&>(sim.get_simulator()));
    const auto view=access.assembled_linearization();
    const auto &intro=sim.introspection();
    const auto &fe=sim.get_fe();
    const auto comm=sim.get_mpi_communicator();
    LA::BlockVector owned(intro.index_sets.system_partitioning,comm),seed(intro.index_sets.system_partitioning,intro.index_sets.system_relevant_partitioning,comm);
    owned=0;
    std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell->get_dof_indices(indices);
          for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
            if (fe.system_to_component_index(i).first==intro.component_indices.pressure
                && sim.get_dof_handler().locally_owned_dofs().is_element(indices[i]))
              {
                const auto p=sim.get_mapping().transform_unit_to_real_cell(cell,fe.get_unit_support_points()[i]);
                owned(indices[i])=std::cos(.3+p[0]+1.1*p[dim-1]);
              }
        }
    owned.compress(VectorOperation::insert);
    seed=owned;
    unsigned int nlocal=0;
    for (unsigned int i=0; i<fe.dofs_per_cell; ++i)nlocal+=intro.is_stokes_component(fe.system_to_component_index(i).first);
    aspect::internal::Assembly::Scratch::StokesSystem<dim> scratch(fe,sim.get_mapping(),intro.quadratures.velocities,intro.face_quadratures.velocities,
                                                                   update_values|update_gradients|update_quadrature_points|update_JxW_values,update_values,sim.n_compositional_fields(),nlocal,false,true,true,false,false);
    StokesCoefficientPullback<dim> pullback(*manager<dim>(), {},standard_stokes_coefficient_derivatives<dim>());
    double predicted=0,observed=0;
    LA::BlockVector mass(intro.index_sets.system_partitioning,comm);
    mass=0;
    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          scratch.reinit(cell);
          cell->get_dof_indices(scratch.local_dof_indices);
          auto &values=scratch.finite_element_values;
          const unsigned int nq=values.n_quadrature_points;
          scratch.material_model_inputs.reinit(values,cell,intro,sim.get_solution());
          scratch.material_model_inputs.requested_properties=aspect::MaterialModel::MaterialProperties::equation_of_state_properties|aspect::MaterialModel::MaterialProperties::viscosity;
          for (const auto &a : manager<dim>()->stokes_system)a->create_additional_material_model_outputs(scratch.material_model_outputs);
          sim.get_material_model().evaluate(scratch.material_model_inputs,scratch.material_model_outputs);
          values[intro.extractors.velocities].get_function_values(sim.get_solution(),scratch.velocity_values);
          std::vector<SymmetricTensor<2,dim>> strains(nq);
          std::vector<double> divergence(nq),pressure(nq);
          std::vector<Tensor<1,dim>> gradient(nq);
          values[intro.extractors.velocities].get_function_symmetric_gradients(sim.get_solution(),strains);
          values[intro.extractors.velocities].get_function_divergences(sim.get_solution(),divergence);
          values[intro.extractors.pressure].get_function_values(seed,pressure);
          values[intro.extractors.pressure].get_function_gradients(seed,gradient);
          std::vector<StokesCoefficientPoint<dim>> points(nq);
          std::vector<StokesResidualCotangent<dim>> cots(nq);
          Vector<double> local_mass(fe.dofs_per_cell);
          for (unsigned int q=0; q<nq; ++q)
            {
              const auto p=values.quadrature_point(q);
              const double rho=sim.get_adiabatic_conditions().density(p),dz=sim.get_adiabatic_conditions().density_derivative(p);
              scratch.reference_densities[q]=rho;
              scratch.reference_densities_depth_derivative[q]=dz;
              points[q].velocity=scratch.velocity_values[q];
              points[q].strain_rate=strains[q];
              points[q].divergence=divergence[q];
              points[q].JxW=values.JxW(q);
              points[q].reference_density=rho;
              points[q].reference_density_depth_derivative=dz;
              points[q].gravity=sim.get_gravity_model().gravity_vector(p);
              cots[q].pressure=pressure[q];
              cots[q].pressure_gradient=gradient[q];
              for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                local_mass[i]+=view.pressure_scaling*rho*(values[intro.extractors.pressure].gradient(i,q)*scratch.velocity_values[q])*values.JxW(q);
            }
          view.constraints.distribute_local_to_global(local_mass,scratch.local_dof_indices,mass);
          aspect::Adjoint::MaterialModelOutputAdjoints<dim> material(nq);
          StokesReferenceSampleAdjoints reference(nq);
          pullback.add(*manager<dim>(), {}, {points,cots,view.pressure_scaling,StokesCoefficientSampling::unaveraged},material,reference);
          for (unsigned int q=0; q<nq; ++q)
            {
              const double depth=sim.get_geometry_model().depth(values.quadrature_point(q));
              predicted+=reference.densities[q]*depth*points[q].reference_density
                         +reference.depth_derivatives[q]*(points[q].reference_density+depth*points[q].reference_density_depth_derivative);
            }
          const auto evaluate=[&](const double h)
          {
            aspect::internal::Assembly::Scratch::StokesSystem<dim> trial(scratch);
            trial.reinit(cell);
            aspect::internal::Assembly::CopyData::StokesSystem<dim> data(nlocal,view.pressure_rhs_compatibility);
            data.extract_stokes_dof_indices(scratch.local_dof_indices,intro,fe);
            for (unsigned int q=0; q<nq; ++q)
              {
                const double factor=std::exp(h*sim.get_geometry_model().depth(values.quadrature_point(q)));
                trial.reference_densities[q]=points[q].reference_density*factor;
                trial.reference_densities_depth_derivative[q]=(points[q].reference_density_depth_derivative+h*points[q].reference_density)*factor;
              }
            for (const auto &a : manager<dim>()->stokes_system)a->execute(trial,data);
            Vector<double> state(nlocal),dual(nlocal),residual(nlocal);
            const auto nv=view.matrix.block(0,0).m();
            for (unsigned int i=0; i<nlocal; ++i)
              {
                const auto gi=data.local_dof_indices[i];
                state[i]=sim.get_solution()(gi)/(gi>=nv ? view.pressure_scaling : 1);
                dual[i]=seed(gi);
              }
            data.local_matrix.vmult(residual,state);
            residual-=data.local_rhs;
            return dual*residual;
          };
          observed+=(evaluate(1e-4)-evaluate(-1e-4))/2e-4;
        }
    mass.compress(VectorOperation::add);
    predicted=Utilities::MPI::sum(predicted,comm);
    observed=Utilities::MPI::sum(observed,comm);
    const double error=std::abs(predicted-observed)/(1+std::abs(predicted));
    AssertThrow(error<2e-7,ExcMessage("Native reference-density VJP disagrees with actual forward assembler FD."));
    const double mass_norm=mass.block(1).l2_norm(),mass_constant=mass.block(1).mean_value()*mass.block(1).size();
    std::ofstream out;
    const bool root=Utilities::MPI::this_mpi_process(comm)==0;
    if (root)
      {
        out.open(sim.get_output_directory()+"native_checks.json");
        out<<std::setprecision(17)<<"{\"reference_vjp\":"<<predicted<<",\"reference_fd\":"<<observed<<",\"reference_error\":"<<error<<",\"mass_moment_norm\":"<<mass_norm<<",\"mass_constant_test\":"<<mass_constant;
      }
    if (sim.get_parameters().use_conservative_reference_density_discretization && Utilities::MPI::n_mpi_processes(comm)==1 && view.matrix.block(0,0).m()+view.matrix.block(1,1).m()<=1000)
      {
        LA::BlockVector mean(intro.index_sets.system_partitioning,comm);
        mean=view.pressure_shape_integrals;
        mean/=view.volume;
        if (sim.get_parameters().pressure_normalization=="surface")
          {
            mean=0;
            double area=0;
            FEFaceValues<dim> faces(sim.get_mapping(),fe,intro.face_quadratures.pressure,update_values|update_JxW_values);
            const auto top=sim.get_geometry_model().translate_symbolic_boundary_name_to_id("top");
            for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
              if (cell->is_locally_owned())
                {
                  cell->get_dof_indices(indices);
                  Vector<double> local(fe.dofs_per_cell);
                  for (const auto f : cell->face_indices())
                    if (cell->face(f)->at_boundary() && cell->face(f)->boundary_id()==top)
                      {
                        faces.reinit(cell,f);
                        for (unsigned int q=0; q<faces.n_quadrature_points; ++q)
                          {
                            area+=faces.JxW(q);
                            for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                              local[i]+=faces[intro.extractors.pressure].value(i,q)*faces.JxW(q);
                          }
                      }
                  view.constraints.distribute_local_to_global(local,indices,mean);
                }
            mean.compress(VectorOperation::add);
            mean/=area;
          }
        LA::BlockVector algebraic=owned;
        const double total=algebraic.block(1).mean_value()*algebraic.block(1).size();
        algebraic.block(1).add(-total,mean.block(1));
        algebraic.block(1)*=view.pressure_scaling;
        const auto result=solve_gauged_stokes_transpose_diagnostic(view,algebraic,mean);
        out<<",\"transpose_residual\":"<<result.relative_augmented_residual<<",\"transpose_multiplier\":"<<result.gauge_multiplier;
        const auto array=[&](const char *name,const auto &get)
        {
          out<<",\""<<name<<"\":[";
          for (unsigned int i=0; i<result.free_indices.size(); ++i)out<<(i ? "," : "")<<get(i);
          out<<"]";
        };
        array("transpose_seed",[&](unsigned int i)
        {
          return algebraic(result.free_indices[i]);
        });
        array("transpose_mean",[&](unsigned int i)
        {
          return mean(result.free_indices[i]);
        });
        array("transpose_values",[&](unsigned int i)
        {
          return result.free_values[i];
        });
      }
    if (root)out<<"}\n";
  }
}
