/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/conventional_geoid_operator.h>
#include <aspect/adjoint/operators/density_geoid_operator.h>
#include <aspect/geometry_model/spherical_shell.h>
#include <aspect/postprocess/boundary_densities.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/utilities.h>
#include <deal.II/base/quadrature_lib.h>
#include <cmath>
#include <limits>

namespace aspect
{
  namespace Adjoint
  {
    template<int dim>
    ConventionalGeoidOperator<dim>::ConventionalGeoidOperator(
      const Simulator<dim> &simulator, const ConventionalGeoidConfiguration &configuration)
      : config(configuration)
    {
      this->initialize_simulator(simulator);
      AssertThrow(dim==3 && typeid(this->get_geometry_model())==typeid(GeometryModel::SphericalShell<dim>),
                  ExcMessage("Conventional geoid composition requires the native 3D spherical shell."));
      AssertThrow(config.minimum_degree<=config.maximum_degree
                  && std::isfinite(config.reference_radius) && config.reference_radius>0
                  && std::isfinite(config.cmb_radius) && config.cmb_radius>0 && config.cmb_radius<config.reference_radius
                  && std::isfinite(config.surface_gravity) && config.surface_gravity>0
                  && std::isfinite(config.density_above) && std::isfinite(config.density_below),
                  ExcMessage("Conventional geoid requires a valid harmonic range and fixed finite radii, gravity and exterior densities."));
      total=Postprocess::compute_density_geoid_harmonics(*this,config.minimum_degree,config.maximum_degree,
                                                       config.reference_radius,config.surface_gravity);
      for(auto &b:boundary)b.reinit(config.minimum_degree,config.maximum_degree);
      if(config.include_surface || config.include_cmb)
        {
          const auto &h=this->get_postprocess_manager().template get_matching_active_plugin<Postprocess::DynamicTopography<dim>>().topography_vector();
          const auto &density=this->get_postprocess_manager().template get_matching_active_plugin<Postprocess::BoundaryDensities<dim>>();
          contrasts={{density.density_at_top()-config.density_above,config.density_below-density.density_at_bottom()}};
          for(unsigned int b=0;b<2;++b)if(b ? config.include_cmb:config.include_surface)
            {
              AssertThrow(std::isfinite(contrasts[b]) && std::abs(contrasts[b])>std::numeric_limits<double>::min(),
                          ExcMessage("Conventional geoid snapshot requires finite nonzero enabled boundary density contrasts."));
              boundary[b]=b ? Postprocess::compute_cmb_topography_geoid_harmonics(*this,h,config.minimum_degree,config.maximum_degree,config.reference_radius,config.cmb_radius,config.surface_gravity,contrasts[b])
                          :Postprocess::compute_surface_topography_geoid_harmonics(*this,h,config.minimum_degree,config.maximum_degree,config.reference_radius,config.surface_gravity,contrasts[b]);
            }
        }
      // Preserve the validated coefficient-wise surface-then-CMB summation.
      for(unsigned int i=0;i<total.size();++i)
        {
          if(config.include_surface){total.cosine(i)+=boundary[0].cosine(i);total.sine(i)+=boundary[0].sine(i);}
          if(config.include_cmb){total.cosine(i)+=boundary[1].cosine(i);total.sine(i)+=boundary[1].sine(i);}
        }
    }

    template<int dim>
    const Postprocess::SphericalHarmonicCoefficients &ConventionalGeoidOperator<dim>::coefficients() const
    {
      return total;
    }

    template<int dim>
    ConventionalGeoidCovectors<dim> ConventionalGeoidOperator<dim>::vjp(
      const Postprocess::SphericalHarmonicCoefficients &seed) const
    {
      AssertThrow(seed.minimum_degree()==config.minimum_degree && seed.maximum_degree()==config.maximum_degree,
                  ExcMessage("Conventional geoid seed must match the snapshot harmonic layout."));
      for(unsigned int i=0;i<seed.size();++i)
        AssertThrow(std::isfinite(seed.cosine(i)) && std::isfinite(seed.sine(i)),
                    ExcMessage("Conventional geoid seeds must be finite."));
      const auto &intro=this->introspection();const auto &fe=this->get_fe();
      ConventionalGeoidCovectors<dim> result;
      for(auto &nodal:result.topography)
        {nodal.reinit(intro.index_sets.system_partitioning,this->get_mpi_communicator());nodal=0;}
      DensityGeoidOperator<dim> volume(this->get_simulator());
      volume.for_each_density_covector(seed,config.reference_radius,config.surface_gravity,
        [&](const auto &cell,const auto &points,const auto &dual)
        {CBFMaterialCovectors<dim> sample;sample.cell=cell;sample.volume_points=points;sample.volume_density=dual;sample.viscosity.resize(points.size(),0);result.material.push_back(std::move(sample));});
      for(unsigned int b=0;b<2;++b)if(b ? config.include_cmb:config.include_surface)
        {
          const auto hseed=b ? Postprocess::compute_cmb_topography_geoid_transpose(seed,config.reference_radius,config.cmb_radius,config.surface_gravity,contrasts[b])
                            :Postprocess::compute_surface_topography_geoid_transpose(seed,config.reference_radius,config.surface_gravity,contrasts[b]);
          auto &nodal=result.topography[b];nodal.compress(VectorOperation::insert);
          const types::global_dof_index zero_index=0;const double zero=0;
          for(unsigned int block=0;block<nodal.n_blocks();++block)nodal.block(block).add(0,&zero_index,&zero);
          auto &contrast_dual=result.density_contrast[b];
          for(unsigned int i=0;i<seed.size();++i)contrast_dual+=(seed.cosine(i)*boundary[b].cosine(i)+seed.sine(i)*boundary[b].sine(i))/contrasts[b];
          const auto id=this->get_geometry_model().translate_symbolic_boundary_name_to_id(b ? "bottom":"top");
          QGauss<dim-1> quadrature(intro.polynomial_degree.temperature);
          FEFaceValues<dim> face(this->get_mapping(),fe,quadrature,update_values|update_quadrature_points|update_JxW_values);
          FEFaceValues<dim> average(this->get_mapping(),fe,intro.face_quadratures.temperature,update_quadrature_points|update_JxW_values);
          double area=0;
          for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())for(const auto f:cell->face_indices())if(cell->at_boundary(f) && cell->face(f)->boundary_id()==id)
            {
              face.reinit(cell,f);average.reinit(cell,f);Vector<double> local(fe.dofs_per_cell);
              for(unsigned int q=0;q<quadrature.size();++q)
                {
                  const auto spherical=Utilities::Coordinates::cartesian_to_spherical_coordinates(face.quadrature_point(q));
                  const double value=hseed.evaluate(spherical[2],spherical[1]);
                  for(unsigned int i=0;i<fe.dofs_per_cell;++i)local[i]+=value*face[intro.extractors.temperature].value(i,q)*face.JxW(q);
                }
              cell->distribute_local_to_global(local,nodal);
              for(unsigned int q=0;q<average.n_quadrature_points;++q)area+=average.JxW(q);
            }
          nodal.compress(VectorOperation::add);area=Utilities::MPI::sum(area,this->get_mpi_communicator());
          AssertThrow(std::isfinite(area) && area>0,ExcMessage("Conventional geoid boundary mean requires positive finite area."));
          for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())for(const auto f:cell->face_indices())if(cell->at_boundary(f) && cell->face(f)->boundary_id()==id)
            {
              average.reinit(cell,f);CBFMaterialCovectors<dim> sample;sample.cell=cell;
              sample.support_points=average.get_quadrature_points();
              for(unsigned int q=0;q<average.n_quadrature_points;++q)sample.support_density.push_back((b ? -1:1)*contrast_dual*average.JxW(q)/area);
              result.material.push_back(std::move(sample));
            }
        }
      return result;
    }
    template class ConventionalGeoidOperator<2>;
    template class ConventionalGeoidOperator<3>;
  }
}
