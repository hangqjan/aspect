/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/conservative_cbf.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/adjoint/operators/stokes_coefficient_vjp.h>
#include <aspect/adjoint/operators/stokes_strain_pair.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/postprocess/boundary_pressures.h>
#include <aspect/simulator.h>
#include <aspect/utilities.h>
#include <aspect/geometry_model/box.h>
#include <aspect/geometry_model/spherical_shell.h>
#include <sstream>
#include <deal.II/base/quadrature_lib.h>
#include <cmath>
#include <limits>
namespace aspect
{
  namespace Adjoint
  {
    template<int dim> ConservativeCBF<dim>::ConservativeCBF(const Simulator<dim> &simulator)
    {
      this->initialize_simulator(simulator);
    }
    template<int dim> ConservativeCBFResult<dim> ConservativeCBF<dim>::apply(const LinearAlgebra::BlockVector &seed,
                                                                             const Postprocess::DynamicTopographyBoundary boundary) const
    {
      if (typeid(this->get_geometry_model())==typeid(GeometryModel::SphericalShell<dim>))
        return apply_native_shell(&seed, boundary, nullptr, 0.);
      const auto &intro=this->introspection();
      const auto &fe=this->get_fe();
      const auto comm=this->get_mpi_communicator();
      AssertThrow(this->get_parameters().use_conservative_reference_density_discretization
                  && fe.base_element(intro.base_elements.velocities).degree==2 && fe.base_element(intro.base_elements.temperature).degree==2,
                  ExcMessage("Conservative CBF currently requires the conservative Q2 velocity/temperature envelope."));
      unsigned int minimum_level=std::numeric_limits<unsigned int>::max(),maximum_level=0;
      for (const auto &cell:this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned())
          {
            minimum_level=std::min(minimum_level,static_cast<unsigned int>(cell->level()));
            maximum_level=std::max(maximum_level,static_cast<unsigned int>(cell->level()));
          }
      AssertThrow(typeid(this->get_geometry_model())==typeid(GeometryModel::Box<dim>)
                  && this->get_geometry_model().get_periodic_boundary_pairs().empty()
                  && Utilities::MPI::min(minimum_level,comm)>=1
                  && Utilities::MPI::min(minimum_level,comm)==Utilities::MPI::max(maximum_level,comm),
                  ExcMessage("Conservative CBF requires a uniformly refined nonperiodic native box with distinct top/bottom cell layers."));
      const bool bottom=boundary==Postprocess::DynamicTopographyBoundary::cmb;
      const auto id=this->get_geometry_model().translate_symbolic_boundary_name_to_id(bottom ? "bottom":"top");
      const auto face_index=[&](const auto &cell)
      {
        for (const auto f:cell->face_indices())if (cell->at_boundary(f) && cell->face(f)->boundary_id()==id)return f;
        return numbers::invalid_unsigned_int;
      };
      const auto &native=this->get_postprocess_manager().template get_matching_active_plugin<Postprocess::DynamicTopography<dim>>();
      AssertThrow(typeid(native)==typeid(Postprocess::DynamicTopography<dim>)
                  && typeid(this->get_postprocess_manager().template get_matching_active_plugin<Postprocess::BoundaryPressures<dim>>())==typeid(Postprocess::BoundaryPressures<dim>),
                  ExcMessage("Conservative CBF requires exact native dynamic-topography and boundary-pressure postprocessors."));
      AssertThrow(native.topography_vector().size()!=0,ExcMessage("Conservative CBF requires the actual forward postprocessor cache."));
      const double exterior=bottom ? native.get_density_below():native.get_density_above();
      const auto owned=[&]()
      {
        return LinearAlgebra::BlockVector(intro.index_sets.system_partitioning,comm);
      };
      const auto begin_add=[&](auto &v)
      {
        v=0;
        v.compress(VectorOperation::insert);
        const types::global_dof_index i=0;
        const double z=0;
        for (unsigned int b=0; b<v.n_blocks(); ++b)v.block(b).add(0,&i,&z);
      };
      const auto ghost=[&](const auto &v)
      {
        LinearAlgebra::BlockVector result(intro.index_sets.system_partitioning,intro.index_sets.system_relevant_partitioning,comm);
        result=v;
        return result;
      };
      bool valid=seed.n_blocks()==intro.index_sets.system_partitioning.size();
      if (valid)for (unsigned int b=0; b<seed.n_blocks(); ++b)
          {
            valid &= seed.block(b).locally_owned_elements()==intro.index_sets.system_partitioning[b];
            for (const auto i:seed.block(b).locally_owned_elements())valid &= std::isfinite(seed.block(b)[i]) && (b==intro.block_indices.temperature || seed.block(b)[i]==0);
          }
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(valid),comm)==1,ExcMessage("CBF requires a finite owned nodal topography dual, zero outside the temperature carrier."));
      ConservativeCBFResult<dim> result;
      result.physical_state_dual=owned();
      begin_add(result.physical_state_dual);
      auto mass=owned(),bar_r=owned();
      begin_add(mass);
      begin_add(bar_r);
      QGauss<dim> quadrature(3);
      QGaussLobatto<dim-1> gll(3);
      FEValues<dim> volume(this->get_mapping(),fe,quadrature,update_values|update_gradients|update_quadrature_points|update_JxW_values);
      FEFaceValues<dim> mass_face(this->get_mapping(),fe,gll,update_values|update_JxW_values);
      FEFaceValues<dim> mean(this->get_mapping(),fe,intro.face_quadratures.pressure,update_values|update_JxW_values);
      const auto support_points=fe.base_element(intro.base_elements.temperature).get_unit_face_support_points();
      FEFaceValues<dim> support(this->get_mapping(),fe,Quadrature<dim-1>(support_points),update_values|update_gradients|update_normal_vectors|update_quadrature_points);
      struct Node
      {
        typename DoFHandler<dim>::active_cell_iterator cell;
        unsigned int face,q;
        types::global_dof_index index;
        Point<dim> point;
        Tensor<1,dim> normal;
        double density,gravity,h;
      };
      std::vector<Node> nodes;
      IndexSet query(this->get_dof_handler().n_dofs());
      std::vector<types::global_dof_index> indices(fe.dofs_per_cell),face_indices(fe.dofs_per_face);
      double area=0;
      bool finite=true;
      for (const auto &cell:this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned() && face_index(cell)!=numbers::invalid_unsigned_int)
          {
            const auto f=face_index(cell);
            cell->get_dof_indices(indices);
            cell->face(f)->get_dof_indices(face_indices);
            mass_face.reinit(cell,f);
            support.reinit(cell,f);
            mean.reinit(cell,f);
            Vector<double> local(fe.dofs_per_cell);
            for (unsigned int q=0; q<gll.size(); ++q)for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                {
                  const auto phi=mass_face[intro.extractors.velocities].value(i,q);
                  local[i]+=phi*phi*mass_face.JxW(q);
                }
            cell->distribute_local_to_global(local,mass);
            for (unsigned int q=0; q<mean.n_quadrature_points; ++q)area+=mean.JxW(q);
            MaterialModel::MaterialModelInputs<dim> in(support,cell,intro,this->get_solution());
            MaterialModel::MaterialModelOutputs<dim> out(support.n_quadrature_points,intro.n_compositional_fields);
            in.requested_properties=MaterialModel::MaterialProperties::density;
            this->get_material_model().evaluate(in,out);
            std::vector<double> h(support.n_quadrature_points);
            support[intro.extractors.temperature].get_function_values(native.topography_vector(),h);
            for (unsigned int i=0; i<face_indices.size(); ++i)if (fe.face_system_to_component_index(i).first==intro.component_indices.temperature)
                {
                  const auto q=fe.face_system_to_component_index(i).second;
                  const auto point=support.quadrature_point(q);
                  const auto normal=support.normal_vector(q);
                  const double rho=out.densities[q],g=this->get_gravity_model().gravity_vector(point).norm();
                  finite &= std::isfinite(rho) && std::isfinite(g) && std::isfinite(h[q]) && g>0
                            && std::abs(rho-exterior)>1e-10*std::max({1.0,std::abs(rho),std::abs(exterior)})
                            && std::abs(normal[dim-1]-(bottom ? -1.0:1.0))<1e-12;
                  nodes.push_back({cell,f,q,face_indices[i],point,normal,rho,g,h[q]});
                  query.add_index(face_indices[i]);
                }
          }
      mass.compress(VectorOperation::add);
      area=Utilities::MPI::sum(area,comm);
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(finite),comm)==1 && area>0,
                  ExcMessage("Conservative CBF requires finite samples, safely nonzero density contrasts/gravity and flat box boundary normals."));
      const auto owners=Utilities::MPI::compute_index_owner(this->get_dof_handler().locally_owned_dofs(),query,comm);
      std::map<types::global_dof_index,unsigned int> owner_map;
      auto owner=owners.begin();
      for (const auto i:query)owner_map[i]=*owner++;
      using Packet=std::pair<types::global_dof_index,std::pair<double,unsigned int>>;
      std::map<unsigned int,std::vector<Packet>> messages;
      for (unsigned int i=0; i<nodes.size(); ++i)messages[owner_map.at(nodes[i].index)].push_back({nodes[i].index,{nodes[i].density,i}});
      const auto incoming=Utilities::MPI::some_to_some(comm,messages);
      struct Choice
      {
        double minimum=std::numeric_limits<double>::infinity(),maximum=-std::numeric_limits<double>::infinity();
        unsigned int rank=numbers::invalid_unsigned_int,index=0;
      };
      std::map<types::global_dof_index,Choice> choices;
      for (const auto &entry:incoming)for (const auto &packet:entry.second)
          {
            auto &choice=choices[packet.first];
            choice.minimum=std::min(choice.minimum,packet.second.first);
            choice.maximum=std::max(choice.maximum,packet.second.first);
            if (entry.first<choice.rank || (entry.first==choice.rank && packet.second.second<choice.index))
              {
                choice.rank=entry.first;
                choice.index=packet.second.second;
              }
          }
      bool trace_valid=true;
      double trace_range=0;
      std::map<unsigned int,std::vector<std::pair<unsigned int,double>>> replies;
      for (const auto &entry:choices)
        {
          const auto &choice=entry.second;
          trace_range=std::max(trace_range,choice.maximum-choice.minimum);
          trace_valid &= choice.maximum-choice.minimum<=128*std::numeric_limits<double>::epsilon()*std::max({1.0,std::abs(choice.minimum),std::abs(choice.maximum)});
          replies[choice.rank].push_back({choice.index,seed(entry.first)});
        }
      result.maximum_total_density_trace_range=Utilities::MPI::max(trace_range,comm);
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(trace_valid),comm)==1,
                  ExcMessage("CBF total material density has inconsistent shared-node traces. P0/DG density with the CBF denominator is unsupported; Q1 perturbations alone cannot repair a discontinuous background."));
      result.unique_support_nodes=Utilities::MPI::sum(static_cast<unsigned int>(choices.size()),comm);
      const auto representatives=Utilities::MPI::some_to_some(comm,replies);
      const auto global_mass=ghost(mass);
      const bool backwards=(this->get_gravity_model().gravity_vector(this->get_geometry_model().representative_point(0.)) *
                            (this->get_geometry_model().representative_point(0.)-this->get_geometry_model().representative_point(this->get_geometry_model().maximal_depth())))>=0;
      const double sign=backwards ? -1:1;
      double mean_seed=0,exterior_seed=0;
      for (const auto &entry:representatives)for (const auto &representative:entry.second)
          {
            const auto &node=nodes.at(representative.first);
            const double bar_h=representative.second,contrast=node.density-exterior;
            support.reinit(node.cell,node.face);
            node.cell->get_dof_indices(indices);
            Vector<double> local(fe.dofs_per_cell);
            for (unsigned int i=0; i<fe.dofs_per_cell; ++i)if (global_mass(indices[i])>1e-15)
                local[i]-=sign*bar_h*(support[intro.extractors.velocities].value(i,node.q)*node.normal)/(contrast*node.gravity*global_mass(indices[i]));
            node.cell->distribute_local_to_global(local,bar_r);
            mean_seed-=sign*bar_h/(contrast*node.gravity);
            exterior_seed+=bar_h*node.h/contrast;
            CBFMaterialCovectors<dim> material;
            material.cell=node.cell;
            material.support_points.push_back(node.point);
            material.support_density.push_back(-bar_h*node.h/contrast);
            result.material.push_back(std::move(material));
          }
      bar_r.compress(VectorOperation::add);
      const auto bar=ghost(bar_r);
      mean_seed=Utilities::MPI::sum(mean_seed,comm);
      result.exterior_density_dual=Utilities::MPI::sum(exterior_seed,comm);
      double minimum_mass=std::numeric_limits<double>::infinity();
      for (unsigned int b=0; b<mass.n_blocks(); ++b)for (const auto i:mass.block(b).locally_owned_elements())if (mass.block(b)[i]>1e-15)minimum_mass=std::min(minimum_mass,static_cast<double>(mass.block(b)[i]));
      result.minimum_active_mass=Utilities::MPI::min(minimum_mass,comm);
      StokesAdjointSolver<dim> access(const_cast<Simulator<dim>&>(this->get_simulator()));
      const auto &terms=access.assembled_stokes_terms();
      StokesCoefficientPullback<dim> coefficient_pullback(terms, {},standard_stokes_coefficient_derivatives<dim>());
      const bool compressible=this->get_material_model().is_compressible();
      const auto nq=quadrature.size();
      std::vector<SymmetricTensor<2,dim>> eps_bar(nq);
      std::vector<double> div_bar(nq),div_u(nq);
      std::vector<Tensor<1,dim>> velocity_bar(nq);
      for (const auto &cell:this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned() && face_index(cell)!=numbers::invalid_unsigned_int)
          {
            volume.reinit(cell);
            mean.reinit(cell,face_index(cell));
            cell->get_dof_indices(indices);
            MaterialModel::MaterialModelInputs<dim> in(volume,cell,intro,this->get_solution());
            MaterialModel::MaterialModelOutputs<dim> out(nq,intro.n_compositional_fields);
            in.requested_properties=MaterialModel::MaterialProperties::density|MaterialModel::MaterialProperties::viscosity;
            this->get_material_model().evaluate(in,out);
            volume[intro.extractors.velocities].get_function_symmetric_gradients(bar,eps_bar);
            volume[intro.extractors.velocities].get_function_divergences(bar,div_bar);
            volume[intro.extractors.velocities].get_function_values(bar,velocity_bar);
            volume[intro.extractors.velocities].get_function_divergences(this->get_solution(),div_u);
            std::vector<StokesCoefficientPoint<dim>> points(nq);
            std::vector<StokesResidualCotangent<dim>> cotangents(nq);
            Vector<double> local(fe.dofs_per_cell);
            for (unsigned int q=0; q<nq; ++q)
              {
                points[q].strain_rate=in.strain_rate[q];
                points[q].divergence=div_u[q];
                points[q].velocity=in.velocity[q];
                points[q].JxW=volume.JxW(q);
                points[q].gravity=this->get_gravity_model().gravity_vector(volume.quadrature_point(q));
                points[q].reference_density=this->get_adiabatic_conditions().density(volume.quadrature_point(q));
                cotangents[q].velocity=velocity_bar[q];
                cotangents[q].strain_rate=eps_bar[q];
                cotangents[q].divergence=div_bar[q];
                cotangents[q].pressure_gradient=Tensor<1,dim>();
                for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                  local[i]+=(2*out.viscosities[q]*stokes_strain_pair(eps_bar[q],div_bar[q],volume[intro.extractors.velocities].symmetric_gradient(i,q),volume[intro.extractors.velocities].divergence(i,q),compressible)
                             -volume[intro.extractors.pressure].value(i,q)*div_bar[q])*volume.JxW(q);
              }
            for (unsigned int q=0; q<mean.n_quadrature_points; ++q)for (unsigned int i=0; i<fe.dofs_per_cell; ++i)local[i]+=mean_seed/area*mean[intro.extractors.pressure].value(i,q)*mean.JxW(q);
            cell->distribute_local_to_global(local,result.physical_state_dual);
            MaterialModelOutputAdjoints<dim> material(nq);
            StokesReferenceSampleAdjoints reference(nq);
            coefficient_pullback.add(terms, {}, {points,cotangents,access.assembled_linearization().pressure_scaling,StokesCoefficientSampling::unaveraged},material,reference);
            CBFMaterialCovectors<dim> seeds;
            seeds.cell=cell;
            seeds.volume_points=volume.get_quadrature_points();
            seeds.viscosity=std::move(material.viscosities);
            seeds.volume_density=std::move(material.densities);
            result.material.push_back(std::move(seeds));
          }
      result.physical_state_dual.compress(VectorOperation::add);
      return result;
    }

    template<int dim>
    ConservativeCBFResult<dim> ConservativeCBF<dim>::apply_reduced_stress(
      const Postprocess::SphericalHarmonicCoefficients &seed,
      const Postprocess::DynamicTopographyBoundary boundary, const double radius) const
    {
      AssertThrow(dim==3 && radius>0 && std::isfinite(radius),
                  ExcMessage("Reduced stress requires a three-dimensional shell with positive radius."));
      return apply_native_shell(nullptr,boundary,&seed,radius);
    }

    template<int dim>
    ConservativeCBFResult<dim> ConservativeCBF<dim>::apply_native_shell(
      const LinearAlgebra::BlockVector *height,
      const Postprocess::DynamicTopographyBoundary boundary,
      const Postprocess::SphericalHarmonicCoefficients *stress,
      const double radius) const
    {
      const auto &intro=this->introspection();
      const auto &fe=this->get_fe();
      const auto comm=this->get_mpi_communicator();
      AssertThrow(this->get_parameters().use_conservative_reference_density_discretization
                  && fe.base_element(intro.base_elements.velocities).degree==2 && fe.base_element(intro.base_elements.temperature).degree==2,
                  ExcMessage("Conservative CBF currently requires the conservative Q2 velocity/temperature envelope."));
      unsigned int minimum_level=std::numeric_limits<unsigned int>::max(),maximum_level=0;
      for (const auto &cell:this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned())
          {
            minimum_level=std::min(minimum_level,static_cast<unsigned int>(cell->level()));
            maximum_level=std::max(maximum_level,static_cast<unsigned int>(cell->level()));
          }
      AssertThrow(typeid(this->get_geometry_model())==typeid(GeometryModel::SphericalShell<dim>)
                  && this->get_geometry_model().get_periodic_boundary_pairs().empty()
                  && Utilities::MPI::min(minimum_level,comm)==Utilities::MPI::max(maximum_level,comm),
                  ExcMessage("Conservative CBF requires a uniformly refined nonperiodic native shell with distinct top/bottom cell layers."));
      const bool bottom=boundary==Postprocess::DynamicTopographyBoundary::cmb;
      const auto id=this->get_geometry_model().translate_symbolic_boundary_name_to_id(bottom ? "bottom":"top");
      const auto face_index=[&](const auto &cell)
      {
        for (const auto f:cell->face_indices())if (cell->at_boundary(f) && cell->face(f)->boundary_id()==id)return f;
        return numbers::invalid_unsigned_int;
      };
      const auto &native=this->get_postprocess_manager().template get_matching_active_plugin<Postprocess::DynamicTopography<dim>>();
      AssertThrow(typeid(native)==typeid(Postprocess::DynamicTopography<dim>)
                  && typeid(this->get_postprocess_manager().template get_matching_active_plugin<Postprocess::BoundaryPressures<dim>>())==typeid(Postprocess::BoundaryPressures<dim>),
                  ExcMessage("Conservative CBF requires exact native dynamic-topography and boundary-pressure postprocessors."));
      AssertThrow(native.topography_vector().size()!=0,ExcMessage("Conservative CBF requires the actual forward postprocessor cache."));
      const double exterior=bottom ? native.get_density_below():native.get_density_above();
      const auto owned=[&]()
      {
        return LinearAlgebra::BlockVector(intro.index_sets.system_partitioning,comm);
      };
      const auto begin_add=[&](auto &v)
      {
        v=0;
        v.compress(VectorOperation::insert);
        const types::global_dof_index i=0;
        const double z=0;
        for (unsigned int b=0; b<v.n_blocks(); ++b)v.block(b).add(0,&i,&z);
      };
      const auto ghost=[&](const auto &v)
      {
        LinearAlgebra::BlockVector result(intro.index_sets.system_partitioning,intro.index_sets.system_relevant_partitioning,comm);
        result=v;
        return result;
      };
      ConservativeCBFResult<dim> result;
      result.physical_state_dual=owned();
      begin_add(result.physical_state_dual);
      auto mass=owned(),bar_r=owned();
      begin_add(mass);
      begin_add(bar_r);
      QGauss<dim> quadrature(3);
      QGaussLobatto<dim-1> gll(3);
      FEValues<dim> volume(this->get_mapping(),fe,quadrature,update_values|update_gradients|update_quadrature_points|update_JxW_values);
      FEFaceValues<dim> mass_face(this->get_mapping(),fe,gll,update_values|update_JxW_values);
      FEFaceValues<dim> mean(this->get_mapping(),fe,intro.face_quadratures.pressure,update_values|update_JxW_values);
      // Both topography and reduced stress feed the same CBF residual
      // transpose. pressure_dual includes the boundary mean normalization.
      const auto finish = [&](const LinearAlgebra::BlockVector &bar, const double pressure_dual)
      {
        StokesAdjointSolver<dim> access(const_cast<Simulator<dim>&>(this->get_simulator()));
        const auto &terms=access.assembled_stokes_terms();
        StokesCoefficientPullback<dim> coefficient_pullback(terms, {},standard_stokes_coefficient_derivatives<dim>());
        const bool compressible=this->get_material_model().is_compressible();
        const auto nq=quadrature.size();
        std::vector<SymmetricTensor<2,dim>> eps_bar(nq);
        std::vector<double> div_bar(nq),div_u(nq);
        std::vector<Tensor<1,dim>> velocity_bar(nq);
        for (const auto &cell:this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned() && face_index(cell)!=numbers::invalid_unsigned_int)
            {
              volume.reinit(cell);
              mean.reinit(cell,face_index(cell));
              MaterialModel::MaterialModelInputs<dim> in(volume,cell,intro,this->get_solution());
              MaterialModel::MaterialModelOutputs<dim> out(nq,intro.n_compositional_fields);
              in.requested_properties=MaterialModel::MaterialProperties::density|MaterialModel::MaterialProperties::viscosity;
              this->get_material_model().evaluate(in,out);
              volume[intro.extractors.velocities].get_function_symmetric_gradients(bar,eps_bar);
              volume[intro.extractors.velocities].get_function_divergences(bar,div_bar);
              volume[intro.extractors.velocities].get_function_values(bar,velocity_bar);
              volume[intro.extractors.velocities].get_function_divergences(this->get_solution(),div_u);
              std::vector<StokesCoefficientPoint<dim>> points(nq);
              std::vector<StokesResidualCotangent<dim>> cotangents(nq);
              Vector<double> local(fe.dofs_per_cell);
              for (unsigned int q=0; q<nq; ++q)
                {
                  points[q].strain_rate=in.strain_rate[q];
                  points[q].divergence=div_u[q];
                  points[q].velocity=in.velocity[q];
                  points[q].JxW=volume.JxW(q);
                  points[q].gravity=this->get_gravity_model().gravity_vector(volume.quadrature_point(q));
                  points[q].reference_density=this->get_adiabatic_conditions().density(volume.quadrature_point(q));
                  cotangents[q].velocity=velocity_bar[q];
                  cotangents[q].strain_rate=eps_bar[q];
                  cotangents[q].divergence=div_bar[q];
                  cotangents[q].pressure_gradient=Tensor<1,dim>();
                  for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                    local[i]+=(2*out.viscosities[q]*stokes_strain_pair(eps_bar[q],div_bar[q],volume[intro.extractors.velocities].symmetric_gradient(i,q),volume[intro.extractors.velocities].divergence(i,q),compressible)
                               -volume[intro.extractors.pressure].value(i,q)*div_bar[q])*volume.JxW(q);
                }
              for (unsigned int q=0; q<mean.n_quadrature_points; ++q)for (unsigned int i=0; i<fe.dofs_per_cell; ++i)local[i]+=pressure_dual*mean[intro.extractors.pressure].value(i,q)*mean.JxW(q);
              cell->distribute_local_to_global(local,result.physical_state_dual);
              MaterialModelOutputAdjoints<dim> material(nq);
              StokesReferenceSampleAdjoints reference(nq);
              coefficient_pullback.add(terms, {}, {points,cotangents,access.assembled_linearization().pressure_scaling,StokesCoefficientSampling::unaveraged},material,reference);
              CBFMaterialCovectors<dim> seeds;
              seeds.cell=cell;
              seeds.volume_points=volume.get_quadrature_points();
              seeds.viscosity=std::move(material.viscosities);
              seeds.volume_density=std::move(material.densities);
              result.material.push_back(std::move(seeds));
            }
        result.physical_state_dual.compress(VectorOperation::add);
      };
      if (stress)
        {
          // The forward provider samples vector traction at Gauss points.
          // Assemble its dual there, then invert the diagonal GLL mass.
          FEFaceValues<dim> face(this->get_mapping(),fe,QGauss<dim-1>(3),
                                  update_values|update_quadrature_points|update_normal_vectors|update_JxW_values);
          double area=0., mean_seed=0.;
          for (const auto &cell:this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned() && face_index(cell)!=numbers::invalid_unsigned_int)
              {
                const auto f=face_index(cell);
                for (const auto other:cell->face_indices())
                  AssertThrow(other==f || !cell->at_boundary(other),
                              ExcMessage("Reduced stress requires distinct surface and CMB cell layers."));
                face.reinit(cell,f);
                mass_face.reinit(cell,f);
                mean.reinit(cell,f);
                Vector<double> local(fe.dofs_per_cell),diagonal(fe.dofs_per_cell);
                for (unsigned int q=0;q<face.n_quadrature_points;++q)
                  {
                    const auto pos=Utilities::Coordinates::cartesian_to_spherical_coordinates(face.quadrature_point(q));
                    const double weight=-stress->evaluate(pos[2],pos[1])*face.JxW(q)/(radius*radius);
                    mean_seed+=weight;
                    for (unsigned int i=0;i<fe.dofs_per_cell;++i)
                      local[i]+=weight*(face[intro.extractors.velocities].value(i,q)*face.normal_vector(q));
                  }
                for (unsigned int q=0;q<gll.size();++q)
                  for (unsigned int i=0;i<fe.dofs_per_cell;++i)
                    diagonal[i]+=mass_face[intro.extractors.velocities].value(i,q).norm_square()*mass_face.JxW(q);
                for (unsigned int q=0;q<mean.n_quadrature_points;++q)
                  area+=mean.JxW(q);
                cell->distribute_local_to_global(local,bar_r);
                cell->distribute_local_to_global(diagonal,mass);
              }
          mass.compress(VectorOperation::add);
          bar_r.compress(VectorOperation::add);
          area=Utilities::MPI::sum(area,comm);
          AssertThrow(area>0.,ExcMessage("Empty reduced-stress boundary."));
          double minimum=std::numeric_limits<double>::infinity();
          for (const auto index:mass.locally_owned_elements())
            {
              const double m=mass[index];
              const double v=bar_r[index];
              if (m>1.e-15) minimum=std::min(minimum,m);
              bar_r[index]=m>1.e-15 ? v/m : 0.;
            }
          bar_r.compress(VectorOperation::insert);
          result.minimum_active_mass=Utilities::MPI::min(minimum,comm);
          finish(ghost(bar_r),Utilities::MPI::sum(mean_seed,comm)/area);
          return result;
        }

      Assert(height!=nullptr,ExcInternalError());
      const auto &seed=*height;
      bool valid=seed.n_blocks()==intro.index_sets.system_partitioning.size();
      if (valid)for (unsigned int b=0; b<seed.n_blocks(); ++b)
          {
            valid &= seed.block(b).locally_owned_elements()==intro.index_sets.system_partitioning[b];
            for (const auto i:seed.block(b).locally_owned_elements())valid &= std::isfinite(seed.block(b)[i]) && (b==intro.block_indices.temperature || seed.block(b)[i]==0);
          }
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(valid),comm)==1,ExcMessage("CBF requires a finite owned nodal topography dual, zero outside the temperature carrier."));
      const auto support_points=fe.base_element(intro.base_elements.temperature).get_unit_face_support_points();
      FEFaceValues<dim> support(this->get_mapping(),fe,Quadrature<dim-1>(support_points),update_values|update_gradients|update_normal_vectors|update_quadrature_points);
      struct Node
      {
        typename DoFHandler<dim>::active_cell_iterator cell;
        unsigned int face,q;
        types::global_dof_index index;
        Point<dim> point;
        Tensor<1,dim> normal;
        double density,gravity,h;
        unsigned int native_slot;
      };
      std::vector<Node> nodes;
      IndexSet query(this->get_dof_handler().n_dofs());
      std::vector<types::global_dof_index> indices(fe.dofs_per_cell),face_indices(fe.dofs_per_face);
      // Reproduce the actual native write map, including both boundaries.
      // A tag is metadata only; no native cache or forward selector is changed.
      const auto top_id=this->get_geometry_model().translate_symbolic_boundary_name_to_id("top");
      const auto bottom_id=this->get_geometry_model().translate_symbolic_boundary_name_to_id("bottom");
      std::vector<types::global_dof_index> writes;
      std::map<unsigned int,unsigned int> starts;
      for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
        {
        unsigned int boundary_faces=0;
        for(const auto f:cell->face_indices())if(cell->at_boundary(f) && (cell->face(f)->boundary_id()==top_id || cell->face(f)->boundary_id()==bottom_id))++boundary_faces;
        AssertThrow(boundary_faces<=1,ExcMessage("Native CBF requires distinct top/bottom cell layers."));
        for(const auto f:cell->face_indices())if(cell->at_boundary(f) && (cell->face(f)->boundary_id()==top_id || cell->face(f)->boundary_id()==bottom_id))
          {
            starts[cell->active_cell_index()]=writes.size();cell->face(f)->get_dof_indices(face_indices);
            for(unsigned int i=0;i<face_indices.size();++i)if(fe.face_system_to_component_index(i).first==intro.component_indices.temperature)writes.push_back(face_indices[i]);
            break;
          }
        }
      const unsigned int stride=Utilities::MPI::max(static_cast<unsigned int>(writes.size()),comm)+1;
      const auto rank=Utilities::MPI::this_mpi_process(comm);
      auto tags=owned();tags=0;tags.compress(VectorOperation::insert);
      for(unsigned int i=0;i<writes.size();++i)tags[writes[i]]=1.0+rank*static_cast<double>(stride)+i;
      tags.compress(VectorOperation::insert);const auto selected_tags=ghost(tags);
      double area=0;
      bool finite=true;
      for (const auto &cell:this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned() && face_index(cell)!=numbers::invalid_unsigned_int)
          {
            const auto f=face_index(cell);
            cell->get_dof_indices(indices);
            cell->face(f)->get_dof_indices(face_indices);
            mass_face.reinit(cell,f);
            support.reinit(cell,f);
            mean.reinit(cell,f);
            Vector<double> local(fe.dofs_per_cell);
            for (unsigned int q=0; q<gll.size(); ++q)for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                {
                  const auto phi=mass_face[intro.extractors.velocities].value(i,q);
                  local[i]+=phi*phi*mass_face.JxW(q);
                }
            cell->distribute_local_to_global(local,mass);
            for (unsigned int q=0; q<mean.n_quadrature_points; ++q)area+=mean.JxW(q);
            MaterialModel::MaterialModelInputs<dim> in(support,cell,intro,this->get_solution());
            MaterialModel::MaterialModelOutputs<dim> out(support.n_quadrature_points,intro.n_compositional_fields);
            in.requested_properties=MaterialModel::MaterialProperties::density;
            this->get_material_model().evaluate(in,out);
            std::vector<double> h(support.n_quadrature_points);
            support[intro.extractors.temperature].get_function_values(native.topography_vector(),h);
            unsigned int slot=starts.at(cell->active_cell_index());
            for (unsigned int i=0; i<face_indices.size(); ++i)if (fe.face_system_to_component_index(i).first==intro.component_indices.temperature)
                {
                  const auto q=fe.face_system_to_component_index(i).second;
                  const auto point=support.quadrature_point(q);
                  const auto normal=support.normal_vector(q);
                  const double rho=out.densities[q],g=this->get_gravity_model().gravity_vector(point).norm();
                  finite &= std::isfinite(rho) && std::isfinite(g) && std::isfinite(h[q]) && g>0
                            && std::abs(rho-exterior)>1e-10*std::max({1.0,std::abs(rho),std::abs(exterior)})
                            ;
                  nodes.push_back({cell,f,q,face_indices[i],point,normal,rho,g,h[q],slot++});
                  query.add_index(face_indices[i]);
                }
          }
      mass.compress(VectorOperation::add);
      area=Utilities::MPI::sum(area,comm);
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(finite),comm)==1 && area>0,
                  ExcMessage("Conservative CBF requires finite samples, safely nonzero density contrasts/gravity and valid native boundary samples."));
      const auto owners=Utilities::MPI::compute_index_owner(this->get_dof_handler().locally_owned_dofs(),query,comm);
      std::map<types::global_dof_index,unsigned int> owner_map;
      auto owner=owners.begin();
      for (const auto i:query)owner_map[i]=*owner++;
      using Packet=std::pair<types::global_dof_index,std::pair<double,unsigned int>>;
      std::map<unsigned int,std::vector<Packet>> messages;
      for (unsigned int i=0; i<nodes.size(); ++i)messages[owner_map.at(nodes[i].index)].push_back({nodes[i].index,{nodes[i].density,i}});
      const auto incoming=Utilities::MPI::some_to_some(comm,messages);
      struct Choice
      {
        double minimum=std::numeric_limits<double>::infinity(),maximum=-std::numeric_limits<double>::infinity();
        unsigned int rank=numbers::invalid_unsigned_int,index=0;
      };
      std::map<types::global_dof_index,Choice> choices;
      for (const auto &entry:incoming)for (const auto &packet:entry.second)
          {
            auto &choice=choices[packet.first];
            choice.minimum=std::min(choice.minimum,packet.second.first);
            choice.maximum=std::max(choice.maximum,packet.second.first);
            if (entry.first<choice.rank || (entry.first==choice.rank && packet.second.second<choice.index))
              {
                choice.rank=entry.first;
                choice.index=packet.second.second;
              }
          }
      bool trace_valid=true;
      for(auto &entry:choices)entry.second.rank=numbers::invalid_unsigned_int;
      std::map<unsigned int,std::vector<std::pair<types::global_dof_index,unsigned int>>> winner_messages;
      for(unsigned int i=0;i<nodes.size();++i)
        if(selected_tags[nodes[i].index]==1.0+rank*static_cast<double>(stride)+nodes[i].native_slot)
          winner_messages[owner_map.at(nodes[i].index)].push_back({nodes[i].index,i});
      const auto winners=Utilities::MPI::some_to_some(comm,winner_messages);
      for(const auto &entry:winners)for(const auto &packet:entry.second)
        {
          auto &choice=choices.at(packet.first);
          AssertThrow(choice.rank==numbers::invalid_unsigned_int,ExcMessage("Native trace selected more than one writer."));
          choice.rank=entry.first;choice.index=packet.second;
        }
      double trace_range=0;
      std::map<unsigned int,std::vector<std::pair<unsigned int,double>>> replies;
      for (const auto &entry:choices)
        {
          const auto &choice=entry.second;
          AssertThrow(choice.rank!=numbers::invalid_unsigned_int,ExcMessage("Native trace lost a support node."));
          trace_range=std::max(trace_range,choice.maximum-choice.minimum);
          // Curved MappingQ real-to-unit inversion accumulates more rounding
          // than affine Cartesian sampling. The consuming fixture separately
          // requires its known continuous analytic+CG1 total-density model.
          // This numerical bound is not permission to choose a DG/P0 trace.
          trace_valid &= choice.maximum-choice.minimum<=4096*std::numeric_limits<double>::epsilon()*std::max({1.0,std::abs(choice.minimum),std::abs(choice.maximum)});
          replies[choice.rank].push_back({choice.index,seed(entry.first)});
        }
      result.maximum_total_density_trace_range=Utilities::MPI::max(trace_range,comm);
      std::ostringstream trace_message;trace_message.precision(17);trace_message<<"CBF total material density has inconsistent shared-node traces (maximum range "<<result.maximum_total_density_trace_range<<"). P0/DG density with the CBF denominator is unsupported; Q1 perturbations alone cannot repair a discontinuous background.";
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(trace_valid),comm)==1,
                  ExcMessage(trace_message.str()));
      result.unique_support_nodes=Utilities::MPI::sum(static_cast<unsigned int>(choices.size()),comm);
      const auto representatives=Utilities::MPI::some_to_some(comm,replies);
      const auto global_mass=ghost(mass);
      const bool backwards=(this->get_gravity_model().gravity_vector(this->get_geometry_model().representative_point(0.)) *
                            (this->get_geometry_model().representative_point(0.)-this->get_geometry_model().representative_point(this->get_geometry_model().maximal_depth())))>=0;
      const double sign=backwards ? -1:1;
      double mean_seed=0,exterior_seed=0;
      double replay_error=0;
      const auto &pressure_means=this->get_postprocess_manager().template get_matching_active_plugin<Postprocess::BoundaryPressures<dim>>();
      const double boundary_mean=bottom ? pressure_means.pressure_at_bottom():pressure_means.pressure_at_top();
      for (const auto &entry:representatives)for (const auto &representative:entry.second)
          {
            const auto &node=nodes.at(representative.first);
            const double bar_h=representative.second,contrast=node.density-exterior;
            support.reinit(node.cell,node.face);
            std::vector<Tensor<1,dim>> recovered(support.n_quadrature_points);
            support[intro.extractors.velocities].get_function_values(native.topography_vector(),recovered);
            const double replay=sign*(-recovered[node.q]*node.normal-boundary_mean)/(contrast*node.gravity);
            replay_error=std::max(replay_error,std::abs(replay-node.h));
            node.cell->get_dof_indices(indices);
            Vector<double> local(fe.dofs_per_cell);
            for (unsigned int i=0; i<fe.dofs_per_cell; ++i)if (global_mass(indices[i])>1e-15)
                local[i]-=sign*bar_h*(support[intro.extractors.velocities].value(i,node.q)*node.normal)/(contrast*node.gravity*global_mass(indices[i]));
            node.cell->distribute_local_to_global(local,bar_r);
            mean_seed-=sign*bar_h/(contrast*node.gravity);
            exterior_seed+=bar_h*node.h/contrast;
            CBFMaterialCovectors<dim> material;
            material.cell=node.cell;
            material.support_points.push_back(node.point);
            material.support_density.push_back(-bar_h*node.h/contrast);
            result.material.push_back(std::move(material));
          }
      bar_r.compress(VectorOperation::add);
      replay_error=Utilities::MPI::max(replay_error,comm);
      result.native_replay_error=replay_error;
      AssertThrow(replay_error<1e-10,ExcMessage("Native CBF trace replay failed."));
      const auto bar=ghost(bar_r);
      mean_seed=Utilities::MPI::sum(mean_seed,comm);
      result.exterior_density_dual=Utilities::MPI::sum(exterior_seed,comm);
      double minimum_mass=std::numeric_limits<double>::infinity();
      for (unsigned int b=0; b<mass.n_blocks(); ++b)for (const auto i:mass.block(b).locally_owned_elements())if (mass.block(b)[i]>1e-15)minimum_mass=std::min(minimum_mass,static_cast<double>(mass.block(b)[i]));
      result.minimum_active_mass=Utilities::MPI::min(minimum_mass,comm);
      finish(bar,mean_seed/area);
      return result;
    }

#define INSTANTIATE(dim) template class ConservativeCBF<dim>;
    ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
  }
}
