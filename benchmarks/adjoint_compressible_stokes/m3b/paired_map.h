/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later.
 * Independent diagnostic JVP/VJP of the native CBF chain; no production API.
 * Inconsistent P0 traces deliberately use the first owned-node observation:
 * that auxiliary map has a dot-product test, but is NOT asserted to transpose
 * the native last-writer selection. The ambiguity is an explicit gate failure. */
namespace paired_cbf
{
  struct Result
  {
    double jvp=0,vjp=0,trace_range=0,pressure_seed_sum=0,min_active_mass=0;
    unsigned int ambiguous_nodes=0;
  };
  template<int dim> Result evaluate(const aspect::SimulatorAccess<dim> &sim,
                                    const aspect::LinearAlgebra::BlockVector &direction,const aspect::LinearAlgebra::BlockVector &seed,
                                    const bool bottom,const double exterior,const std::string &mode,const bool omit_compressible_correction=false)
  {
    using namespace dealii;
    namespace LA=aspect::LinearAlgebra;
    const auto &intro=sim.introspection();
    const auto &fe=sim.get_fe();
    const auto comm=sim.get_mpi_communicator();
    const auto boundary=sim.get_geometry_model().translate_symbolic_boundary_name_to_id(bottom ? "bottom":"top");
    const auto selected=[&](const auto &cell)
    {
      for (const auto f:cell->face_indices())if (cell->at_boundary(f) && cell->face(f)->boundary_id()==boundary)return f;
      return numbers::invalid_unsigned_int;
    };
    const auto owned=[&]()
    {
      return LA::BlockVector(intro.index_sets.system_partitioning,comm);
    };
    const auto start_add=[&](auto &v)
    {
      v=0;
      v.compress(VectorOperation::insert);
      const types::global_dof_index i=0;
      const double z=0;
      for (unsigned int b=0; b<v.n_blocks(); ++b)v.block(b).add(0,&i,&z);
    };
    const auto ghost=[&](const auto &v)
    {
      LA::BlockVector g(intro.index_sets.system_partitioning,intro.index_sets.system_relevant_partitioning,comm);
      g=v;
      return g;
    };
    const auto coeff_direction=[&](const auto &cell,const Point<dim> &p,const bool support)
    {
      double eta=0,rho=0;
      if (mode=="eta")eta=spatial_direction(p);
      if (mode=="rho" || (mode=="rho support" && support) || (mode=="rho volume" && !support))rho=spatial_direction(p);
      if (mode=="cell rho")rho=.3+cell->center()[0]+2*cell->center()[dim-1];
      return std::make_pair(eta,rho);
    };
    QGauss<dim> quadrature(3);
    QGaussLobatto<dim-1> gll(3);
    FEValues<dim> volume(sim.get_mapping(),fe,quadrature,update_values|update_gradients|update_quadrature_points|update_JxW_values);
    FEFaceValues<dim> face_mass(sim.get_mapping(),fe,gll,update_values|update_JxW_values);
    FEFaceValues<dim> mean(sim.get_mapping(),fe,intro.face_quadratures.pressure,update_values|update_JxW_values);
    const auto support_points=fe.base_element(intro.base_elements.temperature).get_unit_face_support_points();
    FEFaceValues<dim> support(sim.get_mapping(),fe,Quadrature<dim-1>(support_points),update_values|update_gradients|update_normal_vectors|update_quadrature_points);
    auto mass=owned(),dR=owned(),barR=owned(),state_seed=owned();
    start_add(mass);
    start_add(dR);
    start_add(barR);
    start_add(state_seed);
    const auto delta=ghost(direction);
    std::vector<types::global_dof_index> indices(fe.dofs_per_cell),face_indices(fe.dofs_per_face);
    const auto &topo=sim.get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::DynamicTopography<dim>>();
    const bool compressible=sim.get_material_model().is_compressible() && !omit_compressible_correction;
    const bool backwards=(sim.get_gravity_model().gravity_vector(sim.get_geometry_model().representative_point(0.)) *
                          (sim.get_geometry_model().representative_point(0.)-sim.get_geometry_model().representative_point(sim.get_geometry_model().maximal_depth())))>=0;
    const double sign=backwards ? -1 : 1;
    double area=0,dmean=0;
    std::vector<SymmetricTensor<2,dim>> eps_delta(quadrature.size());
    std::vector<double> div_delta(quadrature.size()),p_delta(quadrature.size());
    for (const auto &cell:sim.get_dof_handler().active_cell_iterators())if (cell->is_locally_owned() && selected(cell)!=numbers::invalid_unsigned_int)
        {
          const auto f=selected(cell);
          cell->get_dof_indices(indices);
          volume.reinit(cell);
          face_mass.reinit(cell,f);
          mean.reinit(cell,f);
          aspect::MaterialModel::MaterialModelInputs<dim> in(volume,cell,intro,sim.get_solution());
          aspect::MaterialModel::MaterialModelOutputs<dim> out(volume.n_quadrature_points,intro.n_compositional_fields);
          in.requested_properties=aspect::MaterialModel::MaterialProperties::density|aspect::MaterialModel::MaterialProperties::viscosity;
          sim.get_material_model().evaluate(in,out);
          volume[intro.extractors.velocities].get_function_symmetric_gradients(delta,eps_delta);
          volume[intro.extractors.velocities].get_function_divergences(delta,div_delta);
          volume[intro.extractors.pressure].get_function_values(delta,p_delta);
          std::vector<double> div_u(quadrature.size());
          volume[intro.extractors.velocities].get_function_divergences(sim.get_solution(),div_u);
          Vector<double> local_mass(fe.dofs_per_cell),local_dR(fe.dofs_per_cell);
          for (unsigned int q=0; q<quadrature.size(); ++q)
            {
              const auto coefficients=coeff_direction(cell,volume.quadrature_point(q),false);
              for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                {
                  const auto eps=volume[intro.extractors.velocities].symmetric_gradient(i,q);
                  const auto div=volume[intro.extractors.velocities].divergence(i,q);
                  const auto phi=volume[intro.extractors.velocities].value(i,q);
                  const auto g=sim.get_gravity_model().gravity_vector(volume.quadrature_point(q));
                  local_dR[i]+=(2*out.viscosities[q]*(eps*eps_delta[q]-(compressible ? div*div_delta[q]/3:0))
                                -div*p_delta[q]+2*coefficients.first*(eps*in.strain_rate[q]-(compressible ? div*div_u[q]/3:0))-coefficients.second*(g*phi))*volume.JxW(q);
                }
            }
          for (unsigned int q=0; q<gll.size(); ++q)for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
              {
                const auto phi=face_mass[intro.extractors.velocities].value(i,q);
                local_mass[i]+=phi*phi*face_mass.JxW(q);
              }
          cell->distribute_local_to_global(local_mass,mass);
          cell->distribute_local_to_global(local_dR,dR);
          std::vector<double> pressure(mean.n_quadrature_points);
          mean[intro.extractors.pressure].get_function_values(delta,pressure);
          for (unsigned int q=0; q<mean.n_quadrature_points; ++q)
            {
              area+=mean.JxW(q);
              dmean+=pressure[q]*mean.JxW(q);
            }
        }
    mass.compress(VectorOperation::add);
    dR.compress(VectorOperation::add);
    area=Utilities::MPI::sum(area,comm);
    dmean=Utilities::MPI::sum(dmean,comm)/area;
    double local_min_mass=std::numeric_limits<double>::infinity();
    for (unsigned int b=0; b<mass.n_blocks(); ++b)for (const auto i:mass.block(b).locally_owned_elements())if (mass.block(b)[i]>1e-15)local_min_mass=std::min(local_min_mass,static_cast<double>(mass.block(b)[i]));
    const double min_mass=Utilities::MPI::min(local_min_mass,comm);
    auto dt=owned();
    dt=0;
    for (unsigned int b=0; b<dt.n_blocks(); ++b)for (const auto i:dt.block(b).locally_owned_elements())if (mass.block(b)[i]>1e-15)dt.block(b)[i]=dR.block(b)[i]/mass.block(b)[i];
    dt.compress(VectorOperation::insert);
    const auto dt_ghost=ghost(dt),mass_ghost=ghost(mass),seed_ghost=ghost(seed);
    std::vector<Tensor<1,dim>> delta_stress(support_points.size());
    std::vector<double> h(support_points.size());
    std::ofstream trace;
    if (mode=="cell rho")
      {
        trace.open(sim.get_output_directory()+"trace-candidates-rank"+std::to_string(Utilities::MPI::this_mpi_process(comm))+".csv");
        trace<<std::setprecision(17)<<"cell_id,global_temperature_dof,x,z,base_density,density_direction,base_topography,seed,owned\n";
      }
    Result result;
    result.min_active_mass=min_mass;
    std::set<types::global_dof_index> counted;
    double mean_adjoint=0,support_direct=0;
    const auto size=sim.get_dof_handler().n_dofs();
    AssertThrow(size<100000,ExcMessage("CBF diagnostic dense trace map is limited to 100000 DoFs."));
    std::vector<double> lo(size,std::numeric_limits<double>::infinity()),hi(size,-std::numeric_limits<double>::infinity());
    for (const auto &cell:sim.get_dof_handler().active_cell_iterators())if (cell->is_locally_owned() && selected(cell)!=numbers::invalid_unsigned_int)
        {
          const auto f=selected(cell);
          support.reinit(cell,f);
          cell->get_dof_indices(indices);
          cell->face(f)->get_dof_indices(face_indices);
          support[intro.extractors.velocities].get_function_values(dt_ghost,delta_stress);
          support[intro.extractors.temperature].get_function_values(topo.topography_vector(),h);
          aspect::MaterialModel::MaterialModelInputs<dim> in(support,cell,intro,sim.get_solution());
          aspect::MaterialModel::MaterialModelOutputs<dim> out(support.n_quadrature_points,intro.n_compositional_fields);
          in.requested_properties=aspect::MaterialModel::MaterialProperties::density;
          sim.get_material_model().evaluate(in,out);
          Vector<double> local_bar(fe.dofs_per_cell);
          for (unsigned int j=0; j<face_indices.size(); ++j)if (fe.face_system_to_component_index(j).first==intro.component_indices.temperature)
              {
                const auto gi=face_indices[j];
                const auto q=fe.face_system_to_component_index(j).second;
                const double material_rho_direction=coeff_direction(cell,support.quadrature_point(q),true).second;
                const double rho_direction=material_rho_direction-(mode=="exterior" ? 1 : 0);
                if (trace)trace<<cell->id().to_string()<<","<<gi<<","<<support.quadrature_point(q)[0]<<","<<support.quadrature_point(q)[dim-1]
                                 <<","<<out.densities[q]<<","<<rho_direction<<","<<h[q]<<","<<seed_ghost(gi)<<","<<seed.locally_owned_elements().is_element(gi)<<"\n";
                lo[gi]=std::min(lo[gi],rho_direction);
                hi[gi]=std::max(hi[gi],rho_direction);
                if (!seed.locally_owned_elements().is_element(gi) || !counted.insert(gi).second)continue;
                const double contrast=out.densities[q]-exterior;
                const double gravity=sim.get_gravity_model().gravity_vector(support.quadrature_point(q)).norm();
                const auto normal=support.normal_vector(q);
                const double barh=seed_ghost(gi);
                result.jvp+=barh*(sign*(-normal*delta_stress[q]-dmean)/(contrast*gravity)-h[q]*rho_direction/contrast);
                support_direct-=barh*h[q]*rho_direction/contrast;
                mean_adjoint-=sign*barh/(contrast*gravity);
                for (unsigned int i=0; i<fe.dofs_per_cell; ++i)if (mass_ghost(indices[i])>1e-15)
                    local_bar[i]-=sign*barh*(support[intro.extractors.velocities].value(i,q)*normal)/(contrast*gravity*mass_ghost(indices[i]));
              }
          cell->distribute_local_to_global(local_bar,barR);
        }
    barR.compress(VectorOperation::add);
    const auto bar=ghost(barR);
    mean_adjoint=Utilities::MPI::sum(mean_adjoint,comm);
    std::vector<double> global_lo(size),global_hi(size);
    MPI_Allreduce(lo.data(),global_lo.data(),static_cast<int>(size),MPI_DOUBLE,MPI_MIN,comm);
    MPI_Allreduce(hi.data(),global_hi.data(),static_cast<int>(size),MPI_DOUBLE,MPI_MAX,comm);
    for (unsigned int i=0; i<size; ++i)if (std::isfinite(global_lo[i]) && global_hi[i]-global_lo[i]>1e-12)
        {
          ++result.ambiguous_nodes;
          result.trace_range=std::max(result.trace_range,global_hi[i]-global_lo[i]);
        }
    std::vector<SymmetricTensor<2,dim>> eps_bar(quadrature.size());
    std::vector<double> div_bar(quadrature.size()),div_u(quadrature.size());
    std::vector<Tensor<1,dim>> velocity_bar(quadrature.size());
    double volume_direct=0;
    for (const auto &cell:sim.get_dof_handler().active_cell_iterators())if (cell->is_locally_owned() && selected(cell)!=numbers::invalid_unsigned_int)
        {
          const auto f=selected(cell);
          volume.reinit(cell);
          mean.reinit(cell,f);
          cell->get_dof_indices(indices);
          aspect::MaterialModel::MaterialModelInputs<dim> in(volume,cell,intro,sim.get_solution());
          aspect::MaterialModel::MaterialModelOutputs<dim> out(volume.n_quadrature_points,intro.n_compositional_fields);
          in.requested_properties=aspect::MaterialModel::MaterialProperties::viscosity;
          sim.get_material_model().evaluate(in,out);
          volume[intro.extractors.velocities].get_function_symmetric_gradients(bar,eps_bar);
          volume[intro.extractors.velocities].get_function_divergences(bar,div_bar);
          volume[intro.extractors.velocities].get_function_values(bar,velocity_bar);
          volume[intro.extractors.velocities].get_function_divergences(sim.get_solution(),div_u);
          Vector<double> local(fe.dofs_per_cell);
          for (unsigned int q=0; q<quadrature.size(); ++q)
            {
              const auto c=coeff_direction(cell,volume.quadrature_point(q),false);
              const auto g=sim.get_gravity_model().gravity_vector(volume.quadrature_point(q));
              volume_direct+=(2*c.first*(in.strain_rate[q]*eps_bar[q]-(compressible ? div_u[q]*div_bar[q]/3:0))-c.second*(g*velocity_bar[q]))*volume.JxW(q);
              for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                local[i]+=(2*out.viscosities[q]*(volume[intro.extractors.velocities].symmetric_gradient(i,q)*eps_bar[q]-(compressible ? volume[intro.extractors.velocities].divergence(i,q)*div_bar[q]/3:0))
                           -volume[intro.extractors.pressure].value(i,q)*div_bar[q])*volume.JxW(q);
            }
          for (unsigned int q=0; q<mean.n_quadrature_points; ++q)for (unsigned int i=0; i<fe.dofs_per_cell; ++i)local[i]+=mean_adjoint/area*mean[intro.extractors.pressure].value(i,q)*mean.JxW(q);
          cell->distribute_local_to_global(local,state_seed);
        }
    state_seed.compress(VectorOperation::add);
    result.vjp=state_seed*direction+Utilities::MPI::sum(volume_direct+support_direct,comm);
    result.jvp=Utilities::MPI::sum(result.jvp,comm);
    result.pressure_seed_sum=state_seed.block(1).mean_value()*state_seed.block(1).size();
    AssertThrow(std::abs(result.jvp-result.vjp)<1e-10*(1+std::abs(result.jvp)),ExcMessage("Independent CBF JVP/VJP dot product failed."));
    return result;
  }
}
