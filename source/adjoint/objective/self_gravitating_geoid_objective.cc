/*
  Copyright (C) 2011 - 2024 by the authors of the ASPECT code.

  This file is part of ASPECT.
*/

#include <aspect/adjoint/objective/self_gravitating_geoid_objective.h>

#include <aspect/adjoint/operators/dynamic_topography_boundary_operator.h>
#include <aspect/adjoint/core/kernel_calculator.h>
#include <aspect/postprocess/boundary_densities.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/postprocess/forward_boundary_reduced_stress.h>
#include <aspect/postprocess/geoid_harmonics.h>
#include <aspect/simulator.h>
#include <aspect/utilities.h>

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>

namespace aspect
{
  namespace Adjoint
  {
    namespace
    {
      bool nonzero(const Postprocess::SphericalHarmonicCoefficients &coefficients)
      {
        return std::any_of(coefficients.cosine_coefficients().begin(),
                           coefficients.cosine_coefficients().end(),
                           [](const double value)
        {
          return value != 0.0;
        })
        || std::any_of(coefficients.sine_coefficients().begin(),
                       coefficients.sine_coefficients().end(),
                       [](const double value)
        {
          return value != 0.0;
        });
      }
    }

    template <int dim>
    Postprocess::SelfGravitatingGeoidOperatorInputs
    SelfGravitatingGeoidObjective<dim>::assemble_operator_inputs() const
    {
      TimerOutput::Scope timer(this->get_computing_timer(),
                               "Adjoint self-gravity: collect forward operator inputs");
      // Assemble all Simulator-dependent data once into the value-type input
      // of the pure spectral operator: density moments, reduced stresses,
      // radii, gravity, and boundary mean densities. The external densities
      // also enter the CBF topography conversion, so accepting inconsistent
      // values here would break forward/transpose duality.
      const Postprocess::SelfGravitatingGeoidOperatorInputs result =
        Postprocess::compute_self_gravitating_geoid_inputs(*this, minimum_degree, maximum_degree);
      const double scale = std::max({1.0, std::abs(density_above), std::abs(density_below),
                                     std::abs(result.density_above), std::abs(result.density_below)
                                    });
      AssertThrow(std::abs(result.density_above - density_above) <= 1.e-12 * scale
                  && std::abs(result.density_below - density_below) <= 1.e-12 * scale,
                  ExcMessage("Self-gravitating geoid external densities must match the required "
                             "Postprocess/Dynamic topography Density above and Density below settings."));
      return result;
    }

    template <int dim>
    Postprocess::SelfGravitatingGeoidCoefficients
    SelfGravitatingGeoidObjective<dim>::forward_coefficients(
      const Postprocess::SelfGravitatingGeoidOperatorInputs &operator_inputs) const
    {
      TimerOutput::Scope timer(this->get_computing_timer(),
                               "Adjoint self-gravity: forward spectral operator");
      return Postprocess::SelfGravitatingGeoidOperator().apply(operator_inputs);
    }

    template <int dim>
    Postprocess::SelfGravitatingGeoidCoefficients
    SelfGravitatingGeoidObjective<dim>::coefficient_seed(
      const Postprocess::SelfGravitatingGeoidCoefficients &forward_solution) const
    {
      TimerOutput::Scope timer(this->get_computing_timer(),
                               "Adjoint self-gravity: coefficient seed");
      // For the four-field least-squares functional
      //
      //   J=1/2 sum_k w_k ||x_k-x_k^obs||_2^2,
      //
      // the coefficient seed is bar(x_k)=w_k(x_k-x_k^obs). The same weights
      // apply to cosine and sine components; the four fields remain distinct
      // because the coupled 4x4 operator mixes them in its transpose.
      Postprocess::SelfGravitatingGeoidCoefficients seed = forward_solution;
      const std::array<Postprocess::SphericalHarmonicCoefficients *, 4> fields = {{
          &seed.surface_topography, &seed.cmb_topography,
          &seed.surface_geoid, &seed.cmb_geoid
        }
      };
      for (unsigned int field = 0; field < fields.size(); ++field)
        for (unsigned int index = 0; index < fields[field]->size(); ++index)
          {
            const double normalized_weight = field_weights[field] * weights[index]
                                             / std::pow(field_normalization_scales[field], 2);
            fields[field]->cosine(index) = normalized_weight
                                           * (fields[field]->cosine(index)
                                              - observed_coefficients[field].cosine(index));
            fields[field]->sine(index) = normalized_weight
                                         * (fields[field]->sine(index)
                                            - observed_coefficients[field].sine(index));
          }
      return seed;
    }

    template <int dim>
    double
    SelfGravitatingGeoidObjective<dim>::objective_value(
      const Postprocess::SelfGravitatingGeoidCoefficients &forward) const
    {
      TimerOutput::Scope timer(this->get_computing_timer(),
                               "Adjoint self-gravity: objective value");
      const std::array<const Postprocess::SphericalHarmonicCoefficients *, 4> fields = {{
          &forward.surface_topography, &forward.cmb_topography,
          &forward.surface_geoid, &forward.cmb_geoid
        }
      };
      double objective = 0.0;
      // Accumulate in coefficient space rather than physical space. With the
      // shared real-harmonic normalization this treats each stored (l,m)
      // cosine/sine datum exactly as prescribed by its user weight.
      for (unsigned int field = 0; field < fields.size(); ++field)
        for (unsigned int index = 0; index < fields[field]->size(); ++index)
          {
            const double cosine_residual =
              fields[field]->cosine(index)
              - observed_coefficients[field].cosine(index);
            const double sine_residual =
              fields[field]->sine(index)
              - observed_coefficients[field].sine(index);
            objective += 0.5 * field_weights[field] * weights[index]
                         / std::pow(field_normalization_scales[field], 2)
                         * (cosine_residual * cosine_residual + sine_residual * sine_residual);
          }
      return objective;
    }

    template <int dim>
    void
    SelfGravitatingGeoidObjective<dim>::write_forward_coefficient_components(
      const Postprocess::SelfGravitatingGeoidOperatorInputs &inputs,
      const Postprocess::SelfGravitatingGeoidCoefficients &forward_solution) const
    {
      if (!output_forward_coefficient_components)
        return;

      const unsigned int output_index = forward_output_index++;
      const std::string directory = this->get_output_directory() + "geoid/";
      Utilities::create_directory(directory, this->get_mpi_communicator(), true);
      const std::string suffix = dealii::Utilities::int_to_string(output_index, 5);

      // The coupled operator is linear in its three independent forcing
      // channels. These solves therefore form an exact source decomposition
      // of the surface geoid, not a non-self-gravitating approximation.
      const unsigned int minimum_degree = inputs.density_moments.at_surface.minimum_degree();
      const unsigned int maximum_degree = inputs.density_moments.at_surface.maximum_degree();
      const Postprocess::SphericalHarmonicCoefficients zero(minimum_degree, maximum_degree);

      auto density_inputs = inputs;
      density_inputs.surface_reduced_stress = zero;
      density_inputs.cmb_reduced_stress = zero;

      auto surface_inputs = inputs;
      surface_inputs.density_moments.at_surface = zero;
      surface_inputs.density_moments.at_cmb = zero;
      surface_inputs.cmb_reduced_stress = zero;

      auto cmb_inputs = inputs;
      cmb_inputs.density_moments.at_surface = zero;
      cmb_inputs.density_moments.at_cmb = zero;
      cmb_inputs.surface_reduced_stress = zero;

      const Postprocess::SelfGravitatingGeoidOperator operator_instance;
      const auto density_solution = operator_instance.apply(density_inputs);
      const auto surface_solution = operator_instance.apply(surface_inputs);
      const auto cmb_solution = operator_instance.apply(cmb_inputs);

      const auto write_component = [&](const std::string &filename,
                                       const std::string &description,
                                       const Postprocess::SphericalHarmonicCoefficients &coefficients)
      {
        std::ostringstream contents;
        Postprocess::write_spherical_harmonic_coefficients(contents, coefficients);
        if (dealii::Utilities::MPI::this_mpi_process(this->get_mpi_communicator()) == 0)
          {
            std::ofstream output(directory + filename + "." + suffix);
            output << "# degree order cosine_coefficient sine_coefficient\n"
                   << "# " << description << "\n"
                   << contents.str();
          }
      };

      write_component("geoid_anomaly_SH_coefficients",
                      "Coupled self-gravitating total surface geoid (m).",
                      forward_solution.surface_geoid);
      write_component("density_anomaly_contribution_SH_coefficients",
                      "Coupled self-gravitating surface geoid from both volume-density moments (m).",
                      density_solution.surface_geoid);
      write_component("surface_topography_contribution_SH_coefficients",
                      "Coupled self-gravitating surface geoid from the surface reduced-stress/topography forcing (m).",
                      surface_solution.surface_geoid);
      write_component("CMB_topography_contribution_SH_coefficients",
                      "Coupled self-gravitating surface geoid from the CMB reduced-stress/topography forcing (m).",
                      cmb_solution.surface_geoid);

      this->get_pcout() << "ASPECT_SELF_GRAVITATING_GEOID_OUTPUT evaluation=" << output_index
                        << " directory=" << directory << std::endl;
    }

    template <int dim>
    void
    SelfGravitatingGeoidObjective<dim>::begin_evaluation() const
    {
      AssertThrow(!evaluation_active,
                  ExcMessage("Self-gravitating geoid objective evaluation scope is already active."));
      cached_forward_evaluation.reset();
      cached_adjoint_evaluation.reset();
      evaluation_active = true;
    }

    template <int dim>
    void
    SelfGravitatingGeoidObjective<dim>::end_evaluation() const
    {
      cached_adjoint_evaluation.reset();
      cached_forward_evaluation.reset();
      evaluation_active = false;
    }

    template <int dim>
    const typename SelfGravitatingGeoidObjective<dim>::ForwardEvaluation &
    SelfGravitatingGeoidObjective<dim>::forward_evaluation() const
    {
      AssertThrow(evaluation_active,
                  ExcMessage("Self-gravitating geoid forward data may only be reused within an "
                             "instantaneous objective evaluation scope."));
      if (cached_forward_evaluation == nullptr)
        {
          auto evaluation = std::make_unique<ForwardEvaluation>();
          evaluation->inputs = assemble_operator_inputs();
          evaluation->forward_solution = forward_coefficients(evaluation->inputs);
          write_forward_coefficient_components(evaluation->inputs, evaluation->forward_solution);
          evaluation->objective_value = objective_value(evaluation->forward_solution);
          cached_forward_evaluation = std::move(evaluation);
        }
      return *cached_forward_evaluation;
    }

    template <int dim>
    const typename SelfGravitatingGeoidObjective<dim>::AdjointEvaluation &
    SelfGravitatingGeoidObjective<dim>::adjoint_evaluation() const
    {
      const ForwardEvaluation &forward = forward_evaluation();
      if (cached_adjoint_evaluation == nullptr)
        {
          auto evaluation = std::make_unique<AdjointEvaluation>();
          evaluation->coefficient_seed = coefficient_seed(forward.forward_solution);
          {
            TimerOutput::Scope timer(this->get_computing_timer(),
                                     "Adjoint self-gravity: transpose spectral operator");
            evaluation->transpose_solution =
              Postprocess::SelfGravitatingGeoidOperator().apply_transpose(
                forward.inputs, evaluation->coefficient_seed);
          }
          evaluation->requires_physical_stokes_adjoint =
            has_traction_seed(evaluation->transpose_solution.rhs_seeds);
          cached_adjoint_evaluation = std::move(evaluation);
        }
      return *cached_adjoint_evaluation;
    }

    template <int dim>
    bool
    SelfGravitatingGeoidObjective<dim>::has_traction_seed(
      const Postprocess::SelfGravitatingGeoidRHSSeeds &seeds) const
    {
      return nonzero(seeds.surface_reduced_stress) || nonzero(seeds.cmb_reduced_stress);
    }

    template <int dim>
    double
    SelfGravitatingGeoidObjective<dim>::evaluate() const
    {
      if (evaluation_active)
        return forward_evaluation().objective_value;

      // Keep direct objective-only evaluation correct without retaining data
      // beyond this call. The workflow path above owns all reusable state.
      const Postprocess::SelfGravitatingGeoidOperatorInputs operator_inputs =
        assemble_operator_inputs();
      return objective_value(forward_coefficients(operator_inputs));
    }

    template <int dim>
    void
    SelfGravitatingGeoidObjective<dim>::assemble_adjoint_right_hand_side(
      LinearAlgebra::BlockVector &rhs) const
    {
      TimerOutput::Scope timer(this->get_computing_timer(),
                               "Adjoint self-gravity: physical-adjoint RHS");
      const ForwardEvaluation &forward = forward_evaluation();
      const AdjointEvaluation &adjoint = adjoint_evaluation();
      const auto &dynamic_topography = this->get_postprocess_manager().template
                                       get_matching_active_plugin<Postprocess::DynamicTopography<dim>>();
      const auto add_boundary = [&](const Postprocess::SphericalHarmonicCoefficients &traction_seed,
                                    const Postprocess::DynamicTopographyBoundary boundary,
                                    const double radius,
                                    const double density_exterior)
      {
        if (!nonzero(traction_seed))
          return;

        // The spectral transpose first produces a seed for the boundary
        // reduced-stress coefficients. Projection transpose converts it into
        // an FE dual vector for CBF topography. The boundary operator then
        // applies the transpose of CBF and reduced traction to obtain the
        // velocity-pressure right-hand side of the physical Stokes adjoint.
        LinearAlgebra::BlockVector topography_adjoint(
          this->introspection().index_sets.system_partitioning,
          this->introspection().index_sets.system_relevant_partitioning,
          this->get_mpi_communicator());
        double area = 0.0, pressure_weight = 0.0;
        Postprocess::assemble_boundary_reduced_stress_transpose(
          *this, traction_seed, boundary, radius, density_exterior,
          topography_adjoint, area, pressure_weight);
        DynamicTopographyBoundaryOperator<dim>(this->get_simulator()).add_state_transpose(
          topography_adjoint, area, pressure_weight, density_exterior, rhs, boundary);
      };
      // Surface and CMB are two additive observation paths into the same
      // Stokes state. Their transpose seeds therefore add to one RHS, after
      // which the objective manager performs exactly one physical adjoint
      // solve rather than solving separately for each boundary.
      add_boundary(adjoint.transpose_solution.rhs_seeds.surface_reduced_stress,
                   Postprocess::DynamicTopographyBoundary::surface,
                   forward.inputs.outer_radius, dynamic_topography.get_density_above());
      add_boundary(adjoint.transpose_solution.rhs_seeds.cmb_reduced_stress,
                   Postprocess::DynamicTopographyBoundary::cmb,
                   forward.inputs.inner_radius, dynamic_topography.get_density_below());
    }

    template <int dim>
    bool
    SelfGravitatingGeoidObjective<dim>::requires_physical_stokes_adjoint() const
    {
      return adjoint_evaluation().requires_physical_stokes_adjoint;
    }

    template <int dim>
    std::set<std::string>
    SelfGravitatingGeoidObjective<dim>::required_forward_postprocessors() const
    {
      return {"dynamic topography", "boundary densities"};
    }

    template <int dim>
    void
    SelfGravitatingGeoidObjective<dim>::add_direct_kernel_contributions(
      const std::string &objective_name, KernelRepository<dim> &kernels) const
    {
      TimerOutput::Scope timer(this->get_computing_timer(),
                               "Adjoint self-gravity: direct density kernels");
      const ForwardEvaluation &forward = forward_evaluation();
      const AdjointEvaluation &adjoint = adjoint_evaluation();
      // The coupled spectral output depends on volume density by three
      // mathematically different paths: two explicit forcing moments and the
      // boundary mean densities inside A_l. The first two are the transpose of
      // b_l(rho); keep them separate from -z_l^T(dA_l/drho)x_l below.
      auto moment_kernels =
        Postprocess::compute_self_gravitating_density_moment_transposes(
          *this,
          adjoint.transpose_solution.rhs_seeds.surface_density_moment,
          adjoint.transpose_solution.rhs_seeds.cmb_density_moment,
          forward.inputs.outer_radius,
          forward.inputs.inner_radius);
      kernels.add_contribution({objective_name, "self-gravitating surface density moment",
                                PhysicalProperty::density
                               },
                               moment_kernels.first);
      kernels.add_contribution({objective_name, "self-gravitating CMB density moment",
                                PhysicalProperty::density
                               },
                               moment_kernels.second);

      // For A_l(rho_boundary)x_l=b_l, implicit differentiation contributes
      //
      //   dJ/drho_boundary = -z_l^T (dA_l/drho_boundary) x_l,
      //   A_l^T z_l = bar(x_l).
      //
      // Only the two area-weighted mantle means that construct A_l are chained
      // here. Explicit moments, CBF, and implicit-Stokes terms are independent
      // paths and must not be re-added through this contraction.
      const Postprocess::SelfGravitatingMatrixDensitySensitivity matrix_sensitivity =
        Postprocess::SelfGravitatingGeoidOperator().matrix_density_sensitivity(
          forward.inputs, forward.forward_solution, adjoint.transpose_solution);
      Vector<double> matrix_density_kernel =
        Postprocess::compute_boundary_mean_density_transpose(
          *this, Postprocess::BoundaryMeanDensityBoundary::top,
          matrix_sensitivity.top_boundary_density);
      matrix_density_kernel += Postprocess::compute_boundary_mean_density_transpose(
                                 *this, Postprocess::BoundaryMeanDensityBoundary::bottom,
                                 matrix_sensitivity.bottom_boundary_density);
      kernels.add_contribution({objective_name, "self-gravity matrix density term",
                                PhysicalProperty::density
                               }, matrix_density_kernel);

      // Exact discrete finite-element covector for the density_correction
      // control field covering (i) volume spherical-harmonic density moments
      // and (ii) top/bottom boundary mean densities entering A_l.
      if (this->introspection().compositional_name_exists("density_correction"))
        {
          const unsigned int field =
            this->introspection().compositional_index_for_name("density_correction");
          const unsigned int component =
            this->introspection().component_indices.compositional_fields[field];
          const unsigned int block =
            this->introspection().block_indices.compositional_fields[field];
          types::global_dof_index first = 0;
          for (unsigned int b = 0; b < block; ++b)
            first += this->introspection().system_dofs_per_block[b];

          LinearAlgebra::Vector exact_covector(
            this->introspection().index_sets.system_partitioning[block],
            this->get_mpi_communicator());
          exact_covector = 0.0;

          const unsigned int dofs_per_cell = this->get_fe().dofs_per_cell;
          std::vector<types::global_dof_index> dof_indices(dofs_per_cell);
          std::vector<double> local_cov(dofs_per_cell);
          std::vector<LinearAlgebra::Vector::size_type> cov_indices;
          std::vector<double> cov_values;

          // (i) Volume density-moment transpose (exact match to geoid_harmonics.cc)
          if (dim == 3)
            {
              const auto &surface_seed = adjoint.transpose_solution.rhs_seeds.surface_density_moment;
              const auto &cmb_seed = adjoint.transpose_solution.rhs_seeds.cmb_density_moment;
              const unsigned int min_deg = surface_seed.minimum_degree();
              const unsigned int max_deg = surface_seed.maximum_degree();
              const QGauss<dim> quadrature(this->introspection().polynomial_degree.temperature);
              FEValues<dim> fe_values(this->get_mapping(), this->get_fe(), quadrature,
                                      update_values | update_quadrature_points | update_JxW_values);
              const Postprocess::RealSphericalHarmonicEvaluator harmonic_evaluator(max_deg);
              std::vector<double> cos_y, sin_y;
              const double inv_outer = 1.0 / forward.inputs.outer_radius;
              const double inner_radius = forward.inputs.inner_radius;
              const std::vector<double> &s_cos = surface_seed.cosine_coefficients();
              const std::vector<double> &s_sin = surface_seed.sine_coefficients();
              const std::vector<double> &c_cos = cmb_seed.cosine_coefficients();
              const std::vector<double> &c_sin = cmb_seed.sine_coefficients();
              const unsigned int min_flat = Postprocess::RealSphericalHarmonicEvaluator::flat_index(min_deg, 0);

              for (const auto &cell : this->get_dof_handler().active_cell_iterators())
                if (cell->is_locally_owned())
                  {
                    fe_values.reinit(cell);
                    cell->get_dof_indices(dof_indices);
                    std::fill(local_cov.begin(), local_cov.end(), 0.0);
                    for (unsigned int q = 0; q < quadrature.size(); ++q)
                      {
                        const Point<dim> &pos = fe_values.quadrature_point(q);
                        const double radius = pos.norm();
                        harmonic_evaluator.evaluate_cartesian(
                          pos[0], pos[1], (dim == 3 ? pos[dim - 1] : 0.0), radius, cos_y, sin_y);
                        const double inv_r = 1.0 / radius;
                        const double r_over_outer = radius * inv_outer;
                        const double inner_over_r = inner_radius * inv_r;
                        double w_surface = std::pow(r_over_outer, static_cast<int>(min_deg)) * inv_outer;
                        double w_cmb = std::pow(inner_over_r, static_cast<int>(min_deg)) * inv_r;
                        double q_val = 0.0;
                        for (unsigned int deg = min_deg; deg <= max_deg; ++deg)
                          {
                            const unsigned int flat_base =
                              Postprocess::RealSphericalHarmonicEvaluator::flat_index(deg, 0);
                            const unsigned int seed_base = flat_base - min_flat;
                            double s_sum = 0.0, c_sum = 0.0;
                            for (unsigned int ord = 0; ord <= deg; ++ord)
                              {
                                const double yc = cos_y[flat_base + ord];
                                const double ys = sin_y[flat_base + ord];
                                s_sum += s_cos[seed_base + ord] * yc + s_sin[seed_base + ord] * ys;
                                c_sum += c_cos[seed_base + ord] * yc + c_sin[seed_base + ord] * ys;
                              }
                            q_val += w_surface * s_sum + w_cmb * c_sum;
                            w_surface *= r_over_outer;
                            w_cmb *= inner_over_r;
                          }
                        const double q_weight = q_val * fe_values.JxW(q);
                        for (unsigned int i = 0; i < dofs_per_cell; ++i)
                          if (this->get_fe().system_to_component_index(i).first == component)
                            local_cov[i] += q_weight * fe_values.shape_value(i, q);
                      }
                    cov_indices.clear();
                    cov_values.clear();
                    for (unsigned int i = 0; i < dofs_per_cell; ++i)
                      if (local_cov[i] != 0.0)
                        {
                          cov_indices.push_back(dof_indices[i] - first);
                          cov_values.push_back(local_cov[i]);
                        }
                    exact_covector.add(cov_indices.size(), cov_indices.data(), cov_values.data());
                  }
            }

          // (ii) Top & bottom boundary mean-density transpose (exact match to boundary_densities.cc)
          const auto add_boundary_mean_covector = [&](const std::string &bnd_name,
                                                      const double scalar_seed)
          {
            if (scalar_seed == 0.0)
              return;
            const Quadrature<dim - 1> &face_quad = this->introspection().face_quadratures.temperature;
            FEFaceValues<dim> face_values(this->get_mapping(), this->get_fe(), face_quad,
                                          update_values | update_JxW_values);
            const types::boundary_id bid =
              this->get_geometry_model().translate_symbolic_boundary_name_to_id(bnd_name);
            double local_area = 0.0;
            for (const auto &cell : this->get_dof_handler().active_cell_iterators())
              if (cell->is_locally_owned() && cell->at_boundary())
                for (const unsigned int face : cell->face_indices())
                  if (cell->at_boundary(face) && cell->face(face)->boundary_id() == bid)
                    {
                      face_values.reinit(cell, face);
                      for (unsigned int q = 0; q < face_quad.size(); ++q)
                        local_area += face_values.JxW(q);
                    }
            const double area = Utilities::MPI::sum(local_area, this->get_mpi_communicator());
            AssertThrow(area > std::numeric_limits<double>::min(),
                        ExcMessage("Exact boundary mean-density covector found zero boundary area."));
            const double scale_w = scalar_seed / area;
            for (const auto &cell : this->get_dof_handler().active_cell_iterators())
              if (cell->is_locally_owned() && cell->at_boundary())
                for (const unsigned int face : cell->face_indices())
                  if (cell->at_boundary(face) && cell->face(face)->boundary_id() == bid)
                    {
                      face_values.reinit(cell, face);
                      cell->get_dof_indices(dof_indices);
                      std::fill(local_cov.begin(), local_cov.end(), 0.0);
                      for (unsigned int q = 0; q < face_quad.size(); ++q)
                        {
                          const double qw = scale_w * face_values.JxW(q);
                          for (unsigned int i = 0; i < dofs_per_cell; ++i)
                            if (this->get_fe().system_to_component_index(i).first == component)
                              local_cov[i] += qw * face_values.shape_value(i, q);
                        }
                      cov_indices.clear();
                      cov_values.clear();
                      for (unsigned int i = 0; i < dofs_per_cell; ++i)
                        if (local_cov[i] != 0.0)
                          {
                            cov_indices.push_back(dof_indices[i] - first);
                            cov_values.push_back(local_cov[i]);
                          }
                      exact_covector.add(cov_indices.size(), cov_indices.data(), cov_values.data());
                    }
          };
          add_boundary_mean_covector("top", matrix_sensitivity.top_boundary_density);
          add_boundary_mean_covector("bottom", matrix_sensitivity.bottom_boundary_density);

          exact_covector.compress(VectorOperation::add);
          kernels.add_density_control_covector(objective_name, exact_covector);
        }

      const auto &dynamic_topography = this->get_postprocess_manager().template
                                       get_matching_active_plugin<Postprocess::DynamicTopography<dim>>();
      const auto add_boundary = [&](const Postprocess::SphericalHarmonicCoefficients &traction_seed,
                                    const Postprocess::DynamicTopographyBoundary boundary,
                                    const double radius,
                                    const double density_exterior)
      {
        if (!nonzero(traction_seed))
          return;

        // Reuse the same reduced-stress projection transpose as for the
        // physical RHS, but now differentiate CBF with respect to density and
        // viscosity while holding the Stokes state fixed. These are direct
        // material kernels and are added to, not substituted for, the kernel
        // obtained through the physical Stokes adjoint.
        LinearAlgebra::BlockVector topography_adjoint(
          this->introspection().index_sets.system_partitioning,
          this->introspection().index_sets.system_relevant_partitioning,
          this->get_mpi_communicator());
        double area = 0.0, pressure_weight = 0.0;
        Postprocess::assemble_boundary_reduced_stress_transpose(
          *this, traction_seed, boundary, radius, density_exterior,
          topography_adjoint, area, pressure_weight);
        DynamicTopographyBoundaryOperator<dim>(this->get_simulator()).add_direct_kernel_contributions(
          topography_adjoint, dynamic_topography.topography_vector(), density_exterior,
          objective_name, kernels, boundary);
      };
      add_boundary(adjoint.transpose_solution.rhs_seeds.surface_reduced_stress,
                   Postprocess::DynamicTopographyBoundary::surface,
                   forward.inputs.outer_radius, dynamic_topography.get_density_above());
      add_boundary(adjoint.transpose_solution.rhs_seeds.cmb_reduced_stress,
                   Postprocess::DynamicTopographyBoundary::cmb,
                   forward.inputs.inner_radius, dynamic_topography.get_density_below());
    }

    template <int dim>
    void
    SelfGravitatingGeoidObjective<dim>::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      {
        prm.enter_subsection("Self-gravitating geoid");
        {
          prm.declare_entry("Minimum spherical harmonic degree", "2", Patterns::Integer(2),
                            "Minimum coupled self-gravity harmonic degree. The coupled operator is defined only for l >= 2.");
          prm.declare_entry("Maximum spherical harmonic degree", "2", Patterns::Integer(2),
                            "Maximum coupled self-gravity harmonic degree.");
          const std::array<const char *, 4> names = {{"surface topography", "CMB topography",
              "surface geoid", "CMB geoid"
            }
          };
          for (const char *name : names)
            {
              prm.declare_entry("Observed " + std::string(name) + " cosine coefficients", "", Patterns::Anything(),
                                "Observed coupled coefficient values in degree-major order.");
              prm.declare_entry("Observed " + std::string(name) + " sine coefficients", "", Patterns::Anything(),
                                "Observed coupled coefficient values in degree-major order.");
            }
          prm.declare_entry("Coefficient weights", "", Patterns::Anything(),
                            "Optional nonnegative degree/order weights shared by all four coupled fields and by cosine/sine.");
          prm.declare_entry("Field weights", "1, 1, 1, 1", Patterns::Anything(),
                            "Four nonnegative weights for surface topography, CMB topography, "
                            "surface geoid, and CMB geoid respectively. A zero weight excludes "
                            "that observed field from the objective and its adjoint seed.");
          prm.declare_entry("Field normalization scales", "1, 1, 1, 1", Patterns::Anything(),
                            "Four strictly positive scales for surface topography, CMB topography, "
                            "surface geoid, and CMB geoid. Residuals are divided by their field scale.");
          prm.declare_entry("Output forward coefficient components", "false", Patterns::Bool(),
                            "Write total surface-geoid coefficients and its linear volume-density, surface, and CMB forcing components to output/geoid for every objective evaluation.");
          prm.declare_entry("Surface density above", "0", Patterns::Double(0.0),
                            "Fixed exterior density above the surface. It must match Postprocess/Dynamic topography/Density above.");
          prm.declare_entry("CMB density below", "9900", Patterns::Double(0.0),
                            "Fixed exterior density below the CMB. It must match Postprocess/Dynamic topography/Density below.");
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();
    }

    template <int dim>
    void
    SelfGravitatingGeoidObjective<dim>::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      {
        prm.enter_subsection("Self-gravitating geoid");
        {
          minimum_degree = prm.get_integer("Minimum spherical harmonic degree");
          maximum_degree = prm.get_integer("Maximum spherical harmonic degree");
          density_above = prm.get_double("Surface density above");
          density_below = prm.get_double("CMB density below");
          output_forward_coefficient_components = prm.get_bool("Output forward coefficient components");
          AssertThrow(minimum_degree >= 2 && minimum_degree <= maximum_degree,
                      ExcMessage("The self-gravitating geoid requires 2 <= minimum degree <= maximum degree."));
          const Postprocess::SphericalHarmonicCoefficients layout(minimum_degree,
                                                                  maximum_degree);
          const unsigned int count = layout.size();
          const std::vector<double> parsed_field_weights =
            Utilities::string_to_double(Utilities::split_string_list(prm.get("Field weights")));
          AssertThrow(parsed_field_weights.size() == field_weights.size(),
                      ExcMessage("The coupled self-gravity field weight list must contain exactly four entries."));
          for (unsigned int field = 0; field < field_weights.size(); ++field)
            {
              AssertThrow(parsed_field_weights[field] >= 0.0,
                          ExcMessage("Coupled self-gravity field weights must be nonnegative."));
              field_weights[field] = parsed_field_weights[field];
            }
          const std::array<const char *, 4> names = {{"surface topography", "CMB topography",
              "surface geoid", "CMB geoid"
            }
          };
          for (unsigned int field = 0; field < names.size(); ++field)
            {
              if (field_weights[field] == 0.0)
                {
                  observed_coefficients[field].reinit(minimum_degree, maximum_degree);
                  continue;
                }
              const std::vector<double> observed_cosine =
                Utilities::string_to_double(Utilities::split_string_list(
                                              prm.get("Observed " + std::string(names[field])
                                                      + " cosine coefficients")));
              const std::vector<double> observed_sine =
                Utilities::string_to_double(Utilities::split_string_list(
                                              prm.get("Observed " + std::string(names[field])
                                                      + " sine coefficients")));
              AssertThrow(observed_cosine.size() == count
                          && observed_sine.size() == count,
                          ExcMessage("Every coupled self-gravity observed coefficient list must contain exactly "
                                     + std::to_string(count) + " entries."));
              observed_coefficients[field].reinit(minimum_degree, maximum_degree);
              observed_coefficients[field].set_coefficients(observed_cosine,
                                                            observed_sine);
            }
          const std::string weight_string = prm.get("Coefficient weights");
          weights = weight_string.empty() ? std::vector<double>(count, 1.0)
                    : Utilities::string_to_double(Utilities::split_string_list(weight_string));
          AssertThrow(weights.size() == count,
                      ExcMessage("The coupled self-gravity coefficient weight list has an invalid length."));
          for (const double weight : weights)
            AssertThrow(weight >= 0.0, ExcMessage("Coupled self-gravity coefficient weights must be nonnegative."));
          const std::vector<double> parsed_normalization_scales =
            Utilities::string_to_double(Utilities::split_string_list(prm.get("Field normalization scales")));
          AssertThrow(parsed_normalization_scales.size() == field_normalization_scales.size(),
                      ExcMessage("The coupled self-gravity field normalization-scale list must contain exactly four entries."));
          for (unsigned int field = 0; field < field_normalization_scales.size(); ++field)
            {
              AssertThrow(parsed_normalization_scales[field] > 0.0,
                          ExcMessage("Coupled self-gravity field normalization scales must be strictly positive."));
              field_normalization_scales[field] = parsed_normalization_scales[field];
            }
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
    ASPECT_REGISTER_ADJOINT_OBJECTIVE(SelfGravitatingGeoidObjective,
                                      "self-gravitating geoid",
                                      "Coupled self-gravitating geoid objective with top/CMB CBF stress, "
                                      "density-moment, physical Stokes, and boundary-mean density matrix terms. "
                                      "It excludes gravity, geometry, and external-density matrix derivatives.")
  }
}
