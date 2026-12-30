/*
  Copyright (C) 2011 - 2024 by the authors of the ASPECT code.

  This file is part of ASPECT.

  ASPECT is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2, or (at your option)
  any later version.

  ASPECT is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with ASPECT; see the file LICENSE.  If not see
  <http://www.gnu.org/licenses/>.
*/

#include <aspect/adjoint/objective/automatic_loss.h>
#include <aspect/adjoint/objective/geoid_objective.h>
#include <aspect/adjoint/operators/conventional_geoid_operator.h>
#include <aspect/adjoint/operators/dynamic_topography_boundary_operator.h>
#include <aspect/adjoint/core/kernel_calculator.h>
#include <aspect/geometry_model/spherical_shell.h>
#include <aspect/gravity_model/interface.h>
#include <aspect/postprocess/boundary_densities.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/simulator.h>

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>

namespace aspect
{
  namespace Adjoint
  {
    template<int dim>
    Objective::NativeConservativeSeed<dim> GeoidObjective<dim>::native_conservative_seed() const
    {
      const auto context=operator_context();
      const auto &shell=dynamic_cast<const GeometryModel::SphericalShell<dim>&>(this->get_geometry_model());
      ConventionalGeoidConfiguration config;
      config.minimum_degree=minimum_degree;config.maximum_degree=maximum_degree;
      config.reference_radius=context.first;config.cmb_radius=shell.inner_radius();config.surface_gravity=context.second;
      config.density_above=density_above;config.density_below=density_below;
      config.include_surface=include_surface_topography;config.include_cmb=include_cmb_topography;
      ConventionalGeoidOperator<dim> observation(this->get_simulator(),config);
      auto covectors=observation.vjp(coefficient_seed());
      Objective::NativeConservativeSeed<dim> result;
      result.physical_state.reinit(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());
      result.physical_state=0;
      ConservativeCBF<dim> cbf(this->get_simulator());
      for(unsigned int b=0;b<2;++b)if(b ? include_cmb_topography:include_surface_topography)
        {
          auto path=cbf.apply(covectors.topography[b],b ? Postprocess::DynamicTopographyBoundary::cmb:Postprocess::DynamicTopographyBoundary::surface);
          result.physical_state+=path.physical_state_dual;result.direct_paths.push_back(std::move(path));
        }
      ConservativeCBFResult<dim> direct;direct.material=std::move(covectors.material);result.direct_paths.push_back(std::move(direct));
      return result;
    }

    template <int dim>
    std::pair<double, double>
    GeoidObjective<dim>::operator_context() const
    {
      AssertThrow(dim == 3,
                  ExcMessage("The non-self-gravitating geoid objective currently only works in 3D."));
      const auto *geometry_model = dynamic_cast<const GeometryModel::SphericalShell<dim> *>(
                                     &this->get_geometry_model());
      AssertThrow(geometry_model != nullptr,
                  ExcMessage("The non-self-gravitating geoid objective requires a spherical shell geometry model."));
      const double outer_radius = geometry_model->outer_radius();
      Point<dim> surface_point;
      surface_point[0] = outer_radius;
      const double surface_gravity =
        this->get_gravity_model().gravity_vector(surface_point).norm();
      AssertThrow(surface_gravity > std::numeric_limits<double>::min(),
                  ExcMessage("The non-self-gravitating geoid objective requires nonzero surface gravity."));
      return {outer_radius, surface_gravity};
    }



    template <int dim>
    typename GeoidObjective<dim>::Spectrum
    GeoidObjective<dim>::prediction(Graph &graph) const
    {
      const auto context = operator_context();
      auto total = graph.input(Postprocess::compute_density_geoid_harmonics(
                                 *this,minimum_degree,maximum_degree,context.first,context.second),
                               [this,context](const auto &, const auto &seed, Result &out)
      {
        out.direct.add_contribution({"","mantle-density geoid harmonic",PhysicalProperty::density},
                                    Postprocess::compute_density_geoid_transpose(*this,seed,context.first,context.second));
      });
      if (!include_surface_topography && !include_cmb_topography)
        return total;

      const auto &topography = this->get_postprocess_manager().template
                               get_matching_active_plugin<Postprocess::DynamicTopography<dim>>();
      const auto &densities = this->get_postprocess_manager().template
                              get_matching_active_plugin<Postprocess::BoundaryDensities<dim>>();
      using Side = Postprocess::DynamicTopographyBoundary;
      if (include_surface_topography)
        {
          const auto surface = graph.input(Postprocess::compute_surface_topography_geoid_harmonics(
                                             *this,topography.topography_vector(),minimum_degree,maximum_degree,
                                             context.first,context.second,densities.density_at_top()-density_above),
                                           [this](const auto &, const auto &seed, Result &out)
          {
            this->boundary(out,Side::surface,density_above,[&](auto &dual,double &area,double &pressure)
            {
              assemble_surface_topography_seed(seed,dual,area,pressure);
            });
          });
          total = graph.sum(total,surface);
        }
      if (include_cmb_topography)
        {
          const auto &shell = dynamic_cast<const GeometryModel::SphericalShell<dim> &>(this->get_geometry_model());
          const auto cmb = graph.input(Postprocess::compute_cmb_topography_geoid_harmonics(
                                         *this,topography.topography_vector(),minimum_degree,maximum_degree,
                                         context.first,shell.inner_radius(),context.second,
                                         density_below-densities.density_at_bottom()),
                                       [this](const auto &, const auto &seed, Result &out)
          {
            this->boundary(out,Side::cmb,density_below,[&](auto &dual,double &area,double &pressure)
            {
              assemble_cmb_topography_seed(seed,dual,area,pressure);
            });
          });
          total = graph.sum(total,cmb);
        }
      return total;
    }

    template <int dim>
    void
    GeoidObjective<dim>::assemble_surface_topography_seed(
      const Objective::Harmonics &seed, LinearAlgebra::BlockVector &topography_adjoint, double &top_area,
      double &surface_pressure_weight) const
    {
      const auto &boundary_densities = this->get_postprocess_manager().template
                                       get_matching_active_plugin<Postprocess::BoundaryDensities<dim>>();
      const std::pair<double, double> context = operator_context();
      const Postprocess::SphericalHarmonicCoefficients topography_coefficients =
        Postprocess::compute_surface_topography_geoid_transpose(
          seed, context.first, context.second,
          boundary_densities.density_at_top() - density_above);
      // coefficient_seed is dJ/dN_lm. The harmonic transpose returns the
      // scalar field seed dJ/dh(theta,phi). We next assemble the FE dual vector
      //   bar h_i = integral_Gamma bar h phi_i dS,
      // using exactly the quadrature used for forward harmonic analysis.
      const types::boundary_id top_boundary_id =
        this->get_geometry_model().translate_symbolic_boundary_name_to_id("top");
      // The topography dual vector must use the forward harmonic analysis
      // quadrature, independently of the quadrature used internally by CBF.
      const unsigned int quadrature_degree =
        this->introspection().polynomial_degree.temperature;
      const QGauss<dim-1> quadrature_formula_face(quadrature_degree);
      const unsigned int dofs_per_cell = this->get_fe().dofs_per_cell;
      FEFaceValues<dim> fe_face_values(this->get_mapping(), this->get_fe(), quadrature_formula_face,
                                       update_values | update_gradients | update_quadrature_points |
                                       update_normal_vectors | update_JxW_values);
      Vector<double> local_topography_adjoint(dofs_per_cell);
      topography_adjoint = 0.0;
      top_area = 0.0;
      surface_pressure_weight = 0.0;
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          for (const unsigned int face : cell->face_indices())
            if (cell->at_boundary(face) && cell->face(face)->boundary_id() == top_boundary_id)
              {
                fe_face_values.reinit(cell, face);
                local_topography_adjoint = 0.0;
                MaterialModel::MaterialModelInputs<dim> in(fe_face_values, cell,
                                                           this->introspection(), this->get_solution());
                MaterialModel::MaterialModelOutputs<dim> out(fe_face_values.n_quadrature_points,
                                                             this->n_compositional_fields());
                in.requested_properties = MaterialModel::MaterialProperties::density;
                this->get_material_model().evaluate(in, out);
                for (unsigned int q = 0; q < quadrature_formula_face.size(); ++q)
                  {
                    const std::array<double, dim> spherical_position =
                      Utilities::Coordinates::cartesian_to_spherical_coordinates(
                        fe_face_values.quadrature_point(q));
                    const double seed_value = topography_coefficients.evaluate(spherical_position[2],
                                                                               spherical_position[1]);
                    const Tensor<1, dim> gravity = this->get_gravity_model().gravity_vector(
                                                     fe_face_values.quadrature_point(q));
                    const double gravity_norm = gravity.norm();
                    const double density_contrast = out.densities[q] - density_above;
                    AssertThrow(std::abs(density_contrast) > std::numeric_limits<double>::min(),
                                ExcMessage("GeoidObjective encountered zero surface density contrast."));
                    AssertThrow(gravity_norm > std::numeric_limits<double>::min(),
                                ExcMessage("GeoidObjective encountered zero surface gravity."));
                    top_area += fe_face_values.JxW(q);
                    // The CBF topography definition includes removal of mean
                    // pressure and division by Delta rho |g|. Accumulate the
                    // scalar seed of that boundary mean alongside the FE
                    // topography seed so the boundary operator can transpose
                    // both dependencies in one pass.
                    surface_pressure_weight += seed_value / (density_contrast * gravity_norm)
                                               * fe_face_values.JxW(q);
                    for (unsigned int i = 0; i < dofs_per_cell; ++i)
                      local_topography_adjoint(i) += seed_value
                                                     * fe_face_values[this->introspection().extractors.temperature].value(i, q)
                                                     * fe_face_values.JxW(q);
                  }
                cell->distribute_local_to_global(local_topography_adjoint, topography_adjoint);
              }
      topography_adjoint.compress(VectorOperation::add);
      // Face ownership partitions both the dual-vector assembly and the two
      // scalar boundary integrals. The vector compress and MPI reductions
      // therefore complete different pieces of the same global transpose.
      top_area = Utilities::MPI::sum(top_area, this->get_mpi_communicator());
      surface_pressure_weight = Utilities::MPI::sum(surface_pressure_weight, this->get_mpi_communicator());
    }



    template <int dim>
    void
    GeoidObjective<dim>::assemble_cmb_topography_seed(
      const Objective::Harmonics &seed, LinearAlgebra::BlockVector &topography_adjoint, double &bottom_area,
      double &bottom_pressure_weight) const
    {
      // This is the CMB analogue of assemble_surface_topography_seed(). The
      // harmonic transpose already contains radial continuation; this routine
      // only maps its physical boundary-field seed into the discrete FE dual
      // vector and records the pressure-mean scalar seed.
      const auto &boundary_densities = this->get_postprocess_manager().template
                                       get_matching_active_plugin<Postprocess::BoundaryDensities<dim>>();
      const auto *geometry_model = dynamic_cast<const GeometryModel::SphericalShell<dim> *>(
                                     &this->get_geometry_model());
      AssertThrow(geometry_model != nullptr, ExcInternalError());
      const std::pair<double, double> context = operator_context();
      const Postprocess::SphericalHarmonicCoefficients topography_coefficients =
        Postprocess::compute_cmb_topography_geoid_transpose(
          seed, context.first, geometry_model->inner_radius(), context.second,
          density_below - boundary_densities.density_at_bottom());
      const types::boundary_id bottom_boundary_id =
        this->get_geometry_model().translate_symbolic_boundary_name_to_id("bottom");
      const unsigned int quadrature_degree =
        this->introspection().polynomial_degree.temperature;
      const QGauss<dim-1> quadrature_formula_face(quadrature_degree);
      const unsigned int dofs_per_cell = this->get_fe().dofs_per_cell;
      FEFaceValues<dim> fe_face_values(this->get_mapping(), this->get_fe(), quadrature_formula_face,
                                       update_values | update_gradients | update_quadrature_points |
                                       update_normal_vectors | update_JxW_values);
      Vector<double> local_topography_adjoint(dofs_per_cell);
      topography_adjoint = 0.0;
      bottom_area = 0.0;
      bottom_pressure_weight = 0.0;
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          for (const unsigned int face : cell->face_indices())
            if (cell->at_boundary(face) && cell->face(face)->boundary_id() == bottom_boundary_id)
              {
                fe_face_values.reinit(cell, face);
                local_topography_adjoint = 0.0;
                MaterialModel::MaterialModelInputs<dim> in(fe_face_values, cell,
                                                           this->introspection(), this->get_solution());
                MaterialModel::MaterialModelOutputs<dim> out(fe_face_values.n_quadrature_points,
                                                             this->n_compositional_fields());
                in.requested_properties = MaterialModel::MaterialProperties::density;
                this->get_material_model().evaluate(in, out);
                for (unsigned int q = 0; q < quadrature_formula_face.size(); ++q)
                  {
                    const std::array<double, dim> spherical_position =
                      Utilities::Coordinates::cartesian_to_spherical_coordinates(
                        fe_face_values.quadrature_point(q));
                    const double seed_value = topography_coefficients.evaluate(spherical_position[2],
                                                                               spherical_position[1]);
                    const double gravity_norm = this->get_gravity_model().gravity_vector(
                                                  fe_face_values.quadrature_point(q)).norm();
                    const double density_contrast = out.densities[q] - density_below;
                    AssertThrow(std::abs(density_contrast) > std::numeric_limits<double>::min(),
                                ExcMessage("GeoidObjective encountered zero CMB density contrast."));
                    bottom_area += fe_face_values.JxW(q);
                    bottom_pressure_weight += seed_value / (density_contrast * gravity_norm)
                                              * fe_face_values.JxW(q);
                    for (unsigned int i = 0; i < dofs_per_cell; ++i)
                      local_topography_adjoint(i) += seed_value
                                                     * fe_face_values[this->introspection().extractors.temperature].value(i, q)
                                                     * fe_face_values.JxW(q);
                  }
                cell->distribute_local_to_global(local_topography_adjoint, topography_adjoint);
              }
      topography_adjoint.compress(VectorOperation::add);
      // bottom_area and bottom_pressure_weight are local face integrals until
      // this collective reduction. They must be identical on all ranks before
      // the subsequent state-transpose assembly.
      bottom_area = Utilities::MPI::sum(bottom_area, this->get_mpi_communicator());
      bottom_pressure_weight = Utilities::MPI::sum(bottom_pressure_weight, this->get_mpi_communicator());
    }



    template <int dim>
    Postprocess::SphericalHarmonicCoefficients
    GeoidObjective<dim>::coefficient_seed() const
    {
      Graph graph;
      auto coefficients = prediction(graph).value();
      // For
      //   J = 1/2 sum_lm w_lm[(C-Cobs)^2+(S-Sobs)^2],
      // the spectral covector is w_lm times the coefficient residual. Reusing
      // the coefficient container preserves the exact (l,m) layout throughout
      // every downstream transpose.
      for (unsigned int index = 0; index < coefficients.cosine_coefficients().size(); ++index)
        {
          coefficients.cosine(index)=Objective::loss_seed(coefficients.cosine(index),observed_coefficients.cosine(index),
                                                           coefficient_residual_scale,weights[index],automatic_loss);
          coefficients.sine(index)=Objective::loss_seed(coefficients.sine(index),observed_coefficients.sine(index),
                                                         coefficient_residual_scale,weights[index],automatic_loss);
        }
      return coefficients;
    }



    template <int dim>
    typename GeoidObjective<dim>::Scalar
    GeoidObjective<dim>::build(Graph &graph, const bool evaluating) const
    {
      const auto spectrum = prediction(graph);
      const auto &coefficients = spectrum.value();
      if (evaluating && write_coefficients && Utilities::MPI::this_mpi_process(this->get_mpi_communicator())==0)
        {
          std::ofstream output(this->get_output_directory()+"geoid_prediction.txt");
          output<<std::setprecision(17);
          for (unsigned int i=0;i<coefficients.size();++i)
            output<<coefficients.cosine(i)<<' '<<coefficients.sine(i)<<'\n';
          output.close();
          AssertThrow(output,ExcMessage("Failed writing predicted geoid coefficients."));
        }
      return this->loss(graph,spectrum,observed_coefficients,weights,coefficient_residual_scale,automatic_loss);
    }

    template <int dim>
    std::set<std::string>
    GeoidObjective<dim>::required_forward_postprocessors() const
    {
      if (include_surface_topography || include_cmb_topography)
        return {"dynamic topography", "boundary densities"};
      return {};
    }



    template <int dim>
    void
    GeoidObjective<dim>::declare_parameters (ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      {
        prm.enter_subsection("Geoid");
        {
          prm.declare_entry("Minimum spherical harmonic degree", "0", Patterns::Integer(0),
                            "Minimum degree l_min in the shared degree-major geoid coefficient layout.");
          prm.declare_entry("Maximum spherical harmonic degree", "0", Patterns::Integer(0),
                            "Maximum degree l_max in the shared degree-major geoid coefficient layout.");
          prm.declare_entry("Observed cosine coefficients", "", Patterns::Anything(),
                            "Comma-separated observed cosine coefficients in shared degree-major order.");
          prm.declare_entry("Observed sine coefficients", "", Patterns::Anything(),
                            "Comma-separated observed sine coefficients in shared degree-major order.");
          prm.declare_entry("Write derivative RHS","false",Patterns::Bool(),
                            "Write instantaneous velocity and pressure RHS entries per rank.");
          prm.declare_entry("Write predicted coefficients","false",Patterns::Bool(),
                            "Write the latest cosine and sine pairs in degree-major order to geoid_prediction.txt.");
          prm.declare_entry("Loss derivative backend","analytic",Patterns::Selection("analytic|sacado"),
                            "Differentiate the scalar loss before the existing observation transpose.");
          prm.declare_entry("Coefficient residual scale","1",Patterns::Double(0),"Positive fixed scale of coefficient residuals; derivatives include its inverse square. Default preserves legacy units.");
          prm.declare_entry("Coefficient weights", "", Patterns::Anything(),
                            "Optional comma-separated nonnegative diagonal weights. One weight applies to both "
                            "cosine and sine components of each degree/order; an empty list means all weights are one.");
          prm.declare_entry("Include surface dynamic topography contribution", "false", Patterns::Bool(),
                            "Include the surface dynamic-topography geoid contribution through the validated top CBF transpose.");
          prm.declare_entry("Surface density above", "0", Patterns::Double(0.0),
                            "Density above the surface used by the dynamic-topography and surface-geoid operators.");
          prm.declare_entry("Include CMB dynamic topography contribution", "false", Patterns::Bool(),
                            "Include the CMB dynamic-topography geoid contribution through the bottom CBF transpose.");
          prm.declare_entry("CMB density below", "9900", Patterns::Double(0.0),
                            "Density below the CMB used by the CMB dynamic-topography and geoid operators.");
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();
    }



    template <int dim>
    void
    GeoidObjective<dim>::parse_parameters (ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      {
        prm.enter_subsection("Geoid");
        {
          this->pending.reset();
          this->rhs_prefix = prm.get_bool("Write derivative RHS") ? "geoid_rhs_" : "";
          write_coefficients=prm.get_bool("Write predicted coefficients");
          automatic_loss=prm.get("Loss derivative backend")=="sacado";
          if (automatic_loss) Objective::require_sacado();
          coefficient_residual_scale=prm.get_double("Coefficient residual scale");
          AssertThrow(std::isfinite(coefficient_residual_scale) && coefficient_residual_scale>0,ExcMessage("Geoid coefficient residual scale must be positive and finite."));
          minimum_degree = prm.get_integer("Minimum spherical harmonic degree");
          maximum_degree = prm.get_integer("Maximum spherical harmonic degree");
          include_surface_topography = prm.get_bool("Include surface dynamic topography contribution");
          density_above = prm.get_double("Surface density above");
          include_cmb_topography = prm.get_bool("Include CMB dynamic topography contribution");
          density_below = prm.get_double("CMB density below");
          AssertThrow(minimum_degree <= maximum_degree,
                      ExcMessage("The minimum geoid degree must not exceed the maximum degree."));

          const Postprocess::SphericalHarmonicCoefficients layout(minimum_degree,
                                                                  maximum_degree);
          const unsigned int coefficient_count = layout.size();

          const std::vector<double> observed_cosine = Utilities::string_to_double(
                                                        Utilities::split_string_list(
                                                          prm.get("Observed cosine coefficients")));
          const std::vector<double> observed_sine = Utilities::string_to_double(
                                                      Utilities::split_string_list(
                                                        prm.get("Observed sine coefficients")));
          AssertThrow(observed_cosine.size() == coefficient_count
                      && observed_sine.size() == coefficient_count,
                      ExcMessage("Observed geoid cosine and sine coefficient lists must each contain exactly "
                                 + std::to_string(coefficient_count) + " entries."));
          observed_coefficients.reinit(minimum_degree, maximum_degree);
          observed_coefficients.set_coefficients(observed_cosine, observed_sine);

          const std::string weight_string = prm.get("Coefficient weights");
          if (weight_string.empty())
            weights.assign(coefficient_count, 1.0);
          else
            weights = Utilities::string_to_double(Utilities::split_string_list(weight_string));
          AssertThrow(weights.size() == coefficient_count,
                      ExcMessage("The geoid coefficient weight list must contain exactly "
                                 + std::to_string(coefficient_count) + " entries."));
          for (const double weight : weights)
            AssertThrow(weight >= 0.0,
                        ExcMessage("Geoid coefficient weights must be nonnegative."));
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();
    }
  }
}

namespace aspect
{
  namespace Adjoint
  {
    ASPECT_REGISTER_ADJOINT_OBJECTIVE(GeoidObjective,
                                      "geoid",
                                      "Coefficient-space non-self-gravitating geoid objective. It evaluates one half "
                                      "of the diagonally weighted spherical-harmonic coefficient misfit for mantle "
                                      "density and optional surface/CMB dynamic topography. Enabled topography "
                                      "branches share one physical Stokes adjoint; the mantle-density contribution "
                                      "is the direct transpose of the shared harmonic operator.")
  }
}
