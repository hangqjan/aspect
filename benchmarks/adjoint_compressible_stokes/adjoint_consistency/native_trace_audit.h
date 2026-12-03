/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_native_trace_audit_h
#define _aspect_native_trace_audit_h
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/postprocess/boundary_pressures.h>
#include <aspect/adjoint/operators/q1_density_control.h>
#include <aspect/gravity_model/interface.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_values.h>
#include <fstream>
#include <iomanip>

namespace native_trace
{
  /** Reproduce the existing native insert sequence using tagged values, and
   * validate it against the actual native cache. This is diagnostic only:
   * no new forward selector, normal field or observation discretization.
   */
  template<int dim> void audit(const aspect::SimulatorAccess<dim> &access,
                              const aspect::Adjoint::Q1DensityControl<dim> &density_space,
                              const aspect::LinearAlgebra::Vector &density_direction)
  {
    using namespace dealii;
    namespace LA=aspect::LinearAlgebra;
    const auto &intro=access.introspection();const auto &fe=access.get_fe();const auto comm=access.get_mpi_communicator();
    const auto rank=Utilities::MPI::this_mpi_process(comm);
    const auto &topo=access.get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::DynamicTopography<dim>>();
    const auto &means=access.get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::BoundaryPressures<dim>>();
    const auto top=access.get_geometry_model().translate_symbolic_boundary_name_to_id("top"),bottom=access.get_geometry_model().translate_symbolic_boundary_name_to_id("bottom");
    const auto unit=fe.base_element(intro.base_elements.temperature).get_unit_face_support_points();
    FEFaceValues<dim> support(access.get_mapping(),fe,Quadrature<dim-1>(unit),update_values|update_gradients|update_normal_vectors|update_quadrature_points);
    struct Node
    {
      typename DoFHandler<dim>::active_cell_iterator cell;
      unsigned int face,q;types::global_dof_index global;
      Point<dim> point;Tensor<1,dim> normal,traction;
      double density,contrast,gravity,mean,density_delta,sign,tag;
      bool bottom;
    };
    std::vector<Node> nodes;
    std::vector<types::global_dof_index> face_indices(fe.dofs_per_face);
    for(const auto &cell:access.get_dof_handler().active_cell_iterators())if(cell->is_locally_owned() && cell->at_boundary())
      {
        unsigned int f=numbers::invalid_unsigned_int;
        for(const auto candidate:cell->face_indices())
          if(cell->at_boundary(candidate) && (cell->face(candidate)->boundary_id()==top || cell->face(candidate)->boundary_id()==bottom)){f=candidate;break;}
        if(f==numbers::invalid_unsigned_int)continue;
        const bool at_bottom=cell->face(f)->boundary_id()==bottom;
        support.reinit(cell,f);cell->face(f)->get_dof_indices(face_indices);
        std::vector<Tensor<1,dim>> traction(unit.size());support[intro.extractors.velocities].get_function_values(topo.topography_vector(),traction);
        aspect::MaterialModel::MaterialModelInputs<dim> in(unit.size(),access.n_compositional_fields());
        aspect::MaterialModel::MaterialModelOutputs<dim> material(unit.size(),access.n_compositional_fields());
        in.reinit(support,cell,intro,access.get_solution());in.requested_properties=aspect::MaterialModel::MaterialProperties::density;
        access.get_material_model().evaluate(in,material);
        const auto delta=density_space.sample(cell,support.get_quadrature_points(),density_direction);
        for(unsigned int i=0;i<face_indices.size();++i)if(fe.face_system_to_component_index(i).first==intro.component_indices.temperature)
          {
            const auto q=fe.face_system_to_component_index(i).second;const auto &point=support.quadrature_point(q);
            nodes.push_back({cell,f,q,face_indices[i],point,support.normal_vector(q),traction[q],material.densities[q],material.densities[q]-(at_bottom ? topo.get_density_below():topo.get_density_above()),access.get_gravity_model().gravity_vector(point).norm(),at_bottom ? means.pressure_at_bottom():means.pressure_at_top(),delta[q],1.0,0,at_bottom});
          }
      }
    const unsigned int stride=Utilities::MPI::max(static_cast<unsigned int>(nodes.size()),comm)+1;
    for(unsigned int i=0;i<nodes.size();++i)nodes[i].tag=1.0+rank*static_cast<double>(stride)+i;
    const auto vector=[&](){return LA::BlockVector(intro.index_sets.system_partitioning,comm);};
    const auto ghost=[&](const auto &owned){LA::BlockVector result(intro.index_sets.system_partitioning,intro.index_sets.system_relevant_partitioning,comm);result=owned;return result;};
    const auto tag_forward=[&]()
    {auto result=vector();result=0;result.compress(VectorOperation::insert);for(const auto &node:nodes)result[node.global]=node.tag;result.compress(VectorOperation::insert);return result;};
    const auto tags=tag_forward();const auto selected=ghost(tags);
    double repeat_error=0;
    for(unsigned int trial=0;trial<8;++trial){auto repeat=tag_forward();repeat-=tags;repeat_error=std::max(repeat_error,repeat.linfty_norm());}
    AssertThrow(repeat_error==0,ExcMessage("Native insert arbitration is not reproducible at this fixed MPI partition."));
    const auto points=DoFTools::map_dofs_to_support_points(access.get_mapping(),access.get_dof_handler());
    auto seed=vector();seed=0;
    unsigned int owned_nodes=0;
    for(const auto i:tags.locally_owned_elements())if(tags(i)>0)
      {const auto &p=points.at(i);seed(i)=.8+.13*p[0]-.07*p[1]+.02*p[dim-1];++owned_nodes;}
    seed.compress(VectorOperation::insert);const auto imported_seed=ghost(seed);
    const auto synthetic_traction=[](const Point<dim> &p)
    {Tensor<1,dim> t;t[0]=.7+.2*p[0];t[1]=-.3+.1*p[1];t[dim-1]=.4+.15*p[dim-1];return t;};
    const auto traction_delta=[](const Point<dim> &p)
    {Tensor<1,dim> t;t[0]=1+.1*p[0];t[1]=.4-.2*p[1];t[dim-1]=.2+.3*p[dim-1];return t;};
    const auto synthetic_forward=[&](double epsilon)
    {
      auto result=vector();result=0;result.compress(VectorOperation::insert);
      for(const auto &node:nodes)
        result[node.global]=-((synthetic_traction(node.point)+epsilon*traction_delta(node.point))*node.normal)/((node.contrast+epsilon*node.sign*node.density_delta)*node.gravity);
      result.compress(VectorOperation::insert);return result;
    };
    const auto begin_add=[&](auto &v)
    {v=0;v.compress(VectorOperation::insert);const types::global_dof_index i=0;const double z=0;for(unsigned int b=0;b<v.n_blocks();++b)v.block(b).add(0,&i,&z);};
    auto replay=vector(),jvp=vector(),traction_bar=vector();begin_add(replay);begin_add(jvp);begin_add(traction_bar);
    auto density_bar=density_space.vector();density_bar=0;density_bar.compress(VectorOperation::insert);
    const types::global_dof_index index=0;const double zero=0;density_bar.add(0,&index,&zero);
    std::ofstream chosen(access.get_output_directory()+"trace-selected-rank"+std::to_string(rank)+".csv");
    chosen<<std::setprecision(17)<<"boundary,x,y,z,nx,ny,nz,cell_id,face,q,rank,tag\n";
    unsigned int local_selected=0;
    for(const auto &node:nodes)if(selected[node.global]==node.tag)
      {
        ++local_selected;support.reinit(node.cell,node.face);
        const double bar=imported_seed[node.global];const auto t=synthetic_traction(node.point),dt=traction_delta(node.point);
        const double h=-(node.traction*node.normal+node.mean)/(node.contrast*node.gravity);
        const double drho_bar=bar*(t*node.normal)*node.sign/(node.contrast*node.contrast*node.gravity);
        const double dh=-(dt*node.normal)/(node.contrast*node.gravity)+(t*node.normal)*node.sign*node.density_delta/(node.contrast*node.contrast*node.gravity);
        Vector<double> local_h(fe.dofs_per_cell),local_jvp(fe.dofs_per_cell),local_t(fe.dofs_per_cell);
        for(unsigned int i=0;i<fe.dofs_per_cell;++i)
          {
            const double phi=support[intro.extractors.temperature].value(i,node.q);
            local_h[i]=phi*h;local_jvp[i]=phi*dh;
            local_t[i]=-bar*(support[intro.extractors.velocities].value(i,node.q)*node.normal)/(node.contrast*node.gravity);
          }
        node.cell->distribute_local_to_global(local_h,replay);node.cell->distribute_local_to_global(local_jvp,jvp);node.cell->distribute_local_to_global(local_t,traction_bar);
        density_space.add_boundary_samples(node.cell,{node.point},{drho_bar},density_bar);
        chosen<<(node.bottom ? "bottom":"top")<<","<<node.point[0]<<","<<node.point[1]<<","<<node.point[dim-1]<<","<<node.normal[0]<<","<<node.normal[1]<<","<<node.normal[dim-1]<<","<<node.cell->id().to_string()<<","<<node.face<<","<<node.q<<","<<rank<<","<<node.tag<<"\n";
      }
    replay.compress(VectorOperation::add);jvp.compress(VectorOperation::add);traction_bar.compress(VectorOperation::add);density_bar.compress(VectorOperation::add);
    auto native=vector();native=topo.topography_vector();replay-=native;
    const double native_error=replay.block(intro.block_indices.temperature).linfty_norm();
    std::ofstream residuals(access.get_output_directory()+"trace-replay-rank"+std::to_string(rank)+".csv");residuals<<std::setprecision(17)<<"x,y,z,tag,native_h,replay_difference\n";
    for(const auto i:tags.locally_owned_elements())if(tags(i)>0){const auto &p=points.at(i);residuals<<p[0]<<","<<p[1]<<","<<p[dim-1]<<","<<tags(i)<<","<<native(i)<<","<<replay(i)<<"\n";}residuals.close();
    if(rank==0){std::ofstream report(access.get_output_directory()+"trace-replay.json");report<<std::setprecision(17)<<"{\"native_replay_error\":"<<native_error<<",\"repeat_error\":"<<repeat_error<<"}\n";}
    AssertThrow(native_error<1e-10,ExcMessage("Tagged replay does not reproduce actual native CBF writes."));
    const unsigned int selected_count=Utilities::MPI::sum(local_selected,comm),owner_count=Utilities::MPI::sum(owned_nodes,comm);
    AssertThrow(selected_count==owner_count,ExcMessage("Native trace reverse must select exactly one global writer per node."));
    auto direction=vector();direction=0;
    std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
    for(const auto &cell:access.get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
      {
        cell->get_dof_indices(indices);
        for(unsigned int i=0;i<indices.size();++i)if(intro.component_masks.velocities[fe.system_to_component_index(i).first] && direction.locally_owned_elements().is_element(indices[i]))
          {const auto p=access.get_mapping().transform_unit_to_real_cell(cell,fe.get_unit_support_points()[i]);direction(indices[i])=traction_delta(p)[fe.system_to_component_index(i).first-intro.component_indices.velocities[0]];}
      }
    direction.compress(VectorOperation::insert);
    auto owned_density=density_space.vector();owned_density=density_direction;
    const double lhs=seed*jvp,rhs=traction_bar*direction+density_bar*owned_density;
    AssertThrow(std::abs(lhs-rhs)<1e-10*(1+std::abs(lhs)+std::abs(rhs)),ExcMessage("Recorded native trace-edge VJP pairing failed."));
    double fd_error=0;
    for(const double step:{1e-4,1e-6})
      {
        auto fd=synthetic_forward(step);fd-=synthetic_forward(-step);fd/=2*step;
        const double error=std::abs(seed*fd-rhs);if(step==1e-6)fd_error=error;
      }
    AssertThrow(fd_error<1e-7*(1+std::abs(rhs)),ExcMessage("Native insert/denominator edge finite difference VJP failed."));
    const auto synthetic=synthetic_forward(0);
    std::ofstream owner(access.get_output_directory()+"trace-owner-rank"+std::to_string(rank)+".csv");owner<<std::setprecision(17)<<"x,y,z,tag,synthetic_h,native_h\n";
    for(const auto i:tags.locally_owned_elements())if(tags(i)>0){const auto &p=points.at(i);owner<<p[0]<<","<<p[1]<<","<<p[dim-1]<<","<<tags(i)<<","<<synthetic(i)<<","<<native(i)<<"\n";}
    if(rank==0)
      {
        std::ofstream out(access.get_output_directory()+"trace-audit.json");out<<std::setprecision(17)
          <<"{\"selected_nodes\":"<<selected_count<<",\"repeat_trials\":8,\"fixed_partition_tag_repeat_error\":"<<repeat_error<<",\"native_replay_error\":"<<native_error<<",\"trace_edge_dot_error\":"<<std::abs(lhs-rhs)<<",\"trace_edge_native_insert_fd_error\":"<<fd_error<<",\"trace_edge_prediction\":"<<rhs<<",\"full_native_CBF_vjp_implemented\":false,\"new_forward_selector_enabled\":false}\n";
      }
  }
}
#endif
