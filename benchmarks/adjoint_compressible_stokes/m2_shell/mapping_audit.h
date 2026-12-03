/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_shell_mapping_audit_h
#define _aspect_shell_mapping_audit_h
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <deal.II/base/function_lib.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q_generic.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/numerics/vector_tools.h>
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <cmath>

namespace shell_mapping
{
  /** Pressure-only integration experiments. The native forward mapping and
   * matrix are untouched. For every study mapping, rebuild the native boundary
   * rule rather than silently retaining MappingQ(4)'s constraint embedding.
   */
  template<int dim>
  void run(const aspect::SimulatorAccess<dim> &access,
           const aspect::Adjoint::AssembledStokesLinearization &view,
           const double native_constant_action)
  {
    using namespace dealii;
    namespace LA=aspect::LinearAlgebra;
    const auto &intro=access.introspection();const auto &fe=access.get_fe();
    const auto comm=access.get_mpi_communicator();
    const bool free_slip=std::getenv("M2_SHELL_BOUNDARY") && std::string(std::getenv("M2_SHELL_BOUNDARY"))=="free-slip";
    const std::set<types::boundary_id> boundaries={access.get_geometry_model().translate_symbolic_boundary_name_to_id("top"),access.get_geometry_model().translate_symbolic_boundary_name_to_id("bottom")};
    IndexSet relevant;DoFTools::extract_locally_relevant_dofs(access.get_dof_handler(),relevant);
    std::vector<unsigned int> velocity,pressure;
    for(unsigned int i=0;i<fe.dofs_per_cell;++i)
      {
        const auto component=fe.system_to_component_index(i).first;
        if(intro.component_masks.velocities[component])velocity.push_back(i);
        else if(component==intro.component_indices.pressure)pressure.push_back(i);
      }
    std::ofstream out;
    if(Utilities::MPI::this_mpi_process(comm)==0)
      {out.open(access.get_output_directory()+"mapping-study.json");out<<std::setprecision(17)<<"{\"native_forward_mapping_degree\":4,\"modifies_native_matrix\":false,\"constraints_rebuilt_for_each_mapping\":true,\"cases\":[";}
    unsigned int count=0;
    for(unsigned int degree=1;degree<=4;++degree)
      {
        MappingQGeneric<dim> mapping(degree);
        AffineConstraints<double> constraints(relevant);
        DoFTools::make_hanging_node_constraints(access.get_dof_handler(),constraints);
        if(free_slip)
          VectorTools::compute_no_normal_flux_constraints(access.get_dof_handler(),intro.component_indices.velocities[0],boundaries,constraints,mapping,true);
        else for(const auto boundary:boundaries)
            VectorTools::interpolate_boundary_values(mapping,access.get_dof_handler(),boundary,Functions::ZeroFunction<dim>(fe.n_components()),constraints,intro.component_masks.velocities);
        constraints.close();
        for(unsigned int order=3;order<=6;++order)
          {
            FEValues<dim> volume(mapping,fe,QGauss<dim>(order),update_values|update_gradients|update_JxW_values);
            FEFaceValues<dim> face(mapping,fe,QGauss<dim-1>(order),update_values|update_normal_vectors|update_JxW_values);
            LA::BlockVector divergence(intro.index_sets.system_partitioning,comm),boundary(intro.index_sets.system_partitioning,comm);
            const auto begin_add=[&](auto &v)
            {v=0;v.compress(VectorOperation::insert);const types::global_dof_index index=0;const double zero=0;for(unsigned int b=0;b<v.n_blocks();++b)v.block(b).add(0,&index,&zero);};
            begin_add(divergence);begin_add(boundary);
            double local_squared=0;
            std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
            for(const auto &cell:access.get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
              {
                volume.reinit(cell);cell->get_dof_indices(indices);
                FullMatrix<double> D(velocity.size(),pressure.size()),G(velocity.size(),pressure.size()),B(velocity.size(),pressure.size()),exterior(velocity.size(),pressure.size());
                std::vector<double> p(pressure.size());std::vector<Tensor<1,dim>> dp(pressure.size());
                for(unsigned int q=0;q<volume.n_quadrature_points;++q)
                  {
                    for(unsigned int j=0;j<pressure.size();++j){p[j]=volume[intro.extractors.pressure].value(pressure[j],q);dp[j]=volume[intro.extractors.pressure].gradient(pressure[j],q);}
                    const double weight=view.pressure_scaling*volume.JxW(q);
                    for(unsigned int i=0;i<velocity.size();++i)
                      {
                        const auto v=volume[intro.extractors.velocities].value(velocity[i],q);
                        const double div=volume[intro.extractors.velocities].divergence(velocity[i],q);
                        for(unsigned int j=0;j<pressure.size();++j){D(i,j)-=div*p[j]*weight;G(i,j)+=(v*dp[j])*weight;}
                      }
                  }
                for(const auto f:cell->face_indices())
                  {
                    face.reinit(cell,f);
                    for(unsigned int q=0;q<face.n_quadrature_points;++q)
                      {
                        for(unsigned int j=0;j<pressure.size();++j)p[j]=face[intro.extractors.pressure].value(pressure[j],q);
                        const double weight=view.pressure_scaling*face.JxW(q);
                        for(unsigned int i=0;i<velocity.size();++i)
                          {
                            const double vn=face[intro.extractors.velocities].value(velocity[i],q)*face.normal_vector(q);
                            for(unsigned int j=0;j<pressure.size();++j)
                              {const double a=vn*p[j]*weight;B(i,j)+=a;if(cell->at_boundary(f))exterior(i,j)+=a;}
                          }
                      }
                  }
                Vector<double> local_div(fe.dofs_per_cell),local_boundary(fe.dofs_per_cell);
                for(unsigned int i=0;i<velocity.size();++i)for(unsigned int j=0;j<pressure.size();++j)
                  {
                    const double error=D(i,j)-G(i,j)+B(i,j);local_squared+=error*error;
                    local_div[velocity[i]]+=D(i,j);local_boundary[velocity[i]]+=exterior(i,j);
                  }
                constraints.distribute_local_to_global(local_div,indices,divergence);
                constraints.distribute_local_to_global(local_boundary,indices,boundary);
              }
            divergence.compress(VectorOperation::add);boundary.compress(VectorOperation::add);
            const double div_norm=divergence.l2_norm(),boundary_norm=boundary.l2_norm();
            divergence+=boundary;
            const double identity=divergence.l2_norm(),local_identity=std::sqrt(Utilities::MPI::sum(local_squared,comm));
            if(degree==4 && order==3 && !std::getenv("M3C_PRESSURE_PROTOTYPE"))
              AssertThrow(std::abs(div_norm-native_constant_action)<1e-10*(1+native_constant_action),ExcMessage("Reconstructed MappingQ(4) pressure coupling differs from the native matrix."));
            if(order>=degree+2)
              AssertThrow(local_identity<1e-10 && identity<1e-10,ExcMessage("Polynomially exact shell integration-by-parts identity failed."));
            if(Utilities::MPI::this_mpi_process(comm)==0)
              out<<(count ? ",":"")<<"{\"mapping_degree\":"<<degree<<",\"quadrature_order\":"<<order<<",\"local_ibp_defect\":"<<local_identity<<",\"constant_divergence_action\":"<<div_norm<<",\"constant_boundary_action\":"<<boundary_norm<<",\"constant_ibp_identity_error\":"<<identity<<"}";
            ++count;
          }
      }
    if(Utilities::MPI::this_mpi_process(comm)==0)out<<"]}\n";
  }
}
#endif
