/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_shell_constraint_audit_h
#define _aspect_shell_constraint_audit_h
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/adiabatic_conditions/interface.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>
#include <fstream>
#include <iomanip>
#include <map>
#include <cmath>

namespace shell_constraints
{
  template<int dim>
  void run(const aspect::SimulatorAccess<dim> &access,
           const aspect::Adjoint::AssembledStokesLinearization &view)
  {
    using namespace dealii;
    namespace LA=aspect::LinearAlgebra;
    const auto &intro=access.introspection();const auto &fe=access.get_fe();
    const auto comm=access.get_mpi_communicator();
    const auto unit=fe.base_element(intro.base_elements.velocities).get_unit_face_support_points();
    FEFaceValues<dim> support(access.get_mapping(),fe,Quadrature<dim-1>(unit),update_values|update_quadrature_points|update_normal_vectors);
    FEFaceValues<dim> gauss(access.get_mapping(),fe,QGauss<dim-1>(6),update_values|update_quadrature_points|update_normal_vectors|update_JxW_values);
    LA::BlockVector flux(intro.index_sets.system_partitioning,comm);flux=0;flux.compress(VectorOperation::insert);
    const types::global_dof_index zero_index=0;const double zero=0;
    for(unsigned int b=0;b<flux.n_blocks();++b)flux.block(b).add(0,&zero_index,&zero);
    double support_radial=0,support_mapped=0,gauss_radial=0,gauss_mapped=0;
    double state_normal_squared=0,state_flux=0,state_mass_flux=0;
    std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
    const auto defect=[&](const FEFaceValues<dim> &values,unsigned int q,const Tensor<1,dim> &normal)
    {
      std::map<types::global_dof_index,double> row;
      for(unsigned int i=0;i<fe.dofs_per_cell;++i)
        if(intro.component_masks.velocities[fe.system_to_component_index(i).first])
          {
            const double a=values[intro.extractors.velocities].value(i,q)*normal;
            if(view.constraints.is_constrained(indices[i]))
              {const auto entries=view.constraints.get_constraint_entries(indices[i]);if(entries)for(const auto &entry:*entries)row[entry.first]+=a*entry.second;}
            else row[indices[i]]+=a;
          }
      double squared=0;for(const auto &entry:row)squared+=entry.second*entry.second;
      return std::sqrt(squared);
    };
    for(const auto &cell:access.get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
      {
        cell->get_dof_indices(indices);
        for(const auto f:cell->face_indices())if(cell->at_boundary(f))
          {
            support.reinit(cell,f);gauss.reinit(cell,f);
            std::vector<Tensor<1,dim>> velocity(gauss.n_quadrature_points);
            gauss[intro.extractors.velocities].get_function_values(access.get_solution(),velocity);
            for(unsigned int q=0;q<support.n_quadrature_points;++q)
              {
                Tensor<1,dim> radial=support.quadrature_point(q);radial/=radial.norm();
                support_radial=std::max(support_radial,defect(support,q,radial));
                support_mapped=std::max(support_mapped,defect(support,q,support.normal_vector(q)));
              }
            Vector<double> local(fe.dofs_per_cell);
            for(unsigned int q=0;q<gauss.n_quadrature_points;++q)
              {
                Tensor<1,dim> radial=gauss.quadrature_point(q);radial/=radial.norm();
                gauss_radial=std::max(gauss_radial,defect(gauss,q,radial));
                gauss_mapped=std::max(gauss_mapped,defect(gauss,q,gauss.normal_vector(q)));
                const double normal_velocity=velocity[q]*gauss.normal_vector(q);
                state_normal_squared+=normal_velocity*normal_velocity*gauss.JxW(q);
                state_flux+=normal_velocity*gauss.JxW(q);
                state_mass_flux+=access.get_adiabatic_conditions().density(gauss.quadrature_point(q))*normal_velocity*gauss.JxW(q);
                for(unsigned int i=0;i<fe.dofs_per_cell;++i)local[i]+=(gauss[intro.extractors.velocities].value(i,q)*gauss.normal_vector(q))*gauss.JxW(q);
              }
            view.constraints.distribute_local_to_global(local,indices,flux);
          }
      }
    flux.compress(VectorOperation::add);
    support_radial=Utilities::MPI::max(support_radial,comm);support_mapped=Utilities::MPI::max(support_mapped,comm);
    gauss_radial=Utilities::MPI::max(gauss_radial,comm);gauss_mapped=Utilities::MPI::max(gauss_mapped,comm);
    const double flux_norm=flux.l2_norm();
    state_normal_squared=Utilities::MPI::sum(state_normal_squared,comm);state_flux=Utilities::MPI::sum(state_flux,comm);state_mass_flux=Utilities::MPI::sum(state_mass_flux,comm);
    std::ofstream field(access.get_output_directory()+"boundary-flux-rank"+std::to_string(Utilities::MPI::this_mpi_process(comm))+".csv");field<<std::setprecision(17)<<"global_dof,dual\n";
    for(const auto i:flux.locally_owned_elements())if(flux(i)!=0)field<<i<<","<<flux(i)<<"\n";
    if(Utilities::MPI::this_mpi_process(comm)==0)
      {
        std::ofstream out(access.get_output_directory()+"constraints.json");out<<std::setprecision(17)
          <<"{\"pressure_scaling\":"<<view.pressure_scaling<<",\"support_radial_defect\":"<<support_radial<<",\"support_mapped_normal_defect\":"<<support_mapped<<",\"gauss_radial_defect\":"<<gauss_radial<<",\"gauss_mapped_normal_defect\":"<<gauss_mapped<<",\"condensed_integrated_boundary_flux_dual_norm\":"<<flux_norm<<",\"actual_state_normal_velocity_l2\":"<<std::sqrt(state_normal_squared)<<",\"actual_state_volume_flux\":"<<state_flux<<",\"actual_state_reference_mass_flux\":"<<state_mass_flux<<"}\n";
      }
  }
}
#endif
