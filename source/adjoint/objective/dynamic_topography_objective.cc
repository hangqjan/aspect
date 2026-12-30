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

#include <aspect/adjoint/objective/dynamic_topography_objective.h>
#include <aspect/adjoint/operators/dynamic_topography_boundary_operator.h>
#include <aspect/geometry_model/interface.h>
#include <aspect/geometry_model/spherical_shell.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/simulator.h>

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/lac/lapack_templates.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    DynamicTopographyObjective<dim>::DynamicTopographyObjective ()
      : target_topography_model ("none"),
        target_topography_function (1),
        target_coordinate_system (Utilities::Coordinates::spherical),
        point_data_bin_width_degrees (1.0),
        point_data_uncertainty_floor (0.0),
        remove_point_data_weighted_residual_mean (true),
        point_data_initialized (false),
        point_data_observed_area (0.0)
    {}

    template <int dim>
    double DynamicTopographyObjective<dim>::target_topography (const Point<dim> &position) const
    {
      if (target_topography_model == "function")
        {
          const Utilities::NaturalCoordinate<dim> point =
            this->get_geometry_model().cartesian_to_other_coordinates(position, target_coordinate_system);
          return target_topography_function.value(
                   Utilities::convert_array_to_point<dim>(point.get_coordinates()));
        }
      AssertThrow(false, ExcMessage("Dynamic topography objective requires a target topography model. "
                                    "Set Adjoint/Dynamic topography/Target topography model."));
      return 0.0;
    }

    template <int dim>
    std::set<std::string> DynamicTopographyObjective<dim>::required_forward_postprocessors() const
    {
      return {"dynamic topography"};
    }

    template <int dim>
    double DynamicTopographyObjective<dim>::evaluate() const
    {
      if (target_topography_model == "point data")
        return evaluate_point_data();

      const auto &dynamic_topography = this->get_postprocess_manager().template
                                       get_matching_active_plugin<Postprocess::DynamicTopography<dim>>();
      AssertThrow(dynamic_topography.topography_vector().size() != 0,
                  ExcMessage("DynamicTopographyObjective requires the dynamic topography "
                             "postprocessor to have run before objective evaluation."));
      const types::boundary_id top_boundary_id =
        this->get_geometry_model().translate_symbolic_boundary_name_to_id("top");
      const unsigned int quadrature_degree = this->get_fe().base_element(
                                               this->introspection().base_elements.velocities).degree + 1;
      const QGauss<dim-1> quadrature_formula_face(quadrature_degree);
      FEFaceValues<dim> fe_face_values(this->get_mapping(), this->get_fe(), quadrature_formula_face,
                                       update_values | update_quadrature_points | update_JxW_values);
      double local_objective = 0.0;
      std::vector<double> topo_values(quadrature_formula_face.size());

      // Evaluate the boundary L2 misfit
      //   J(h)=1/2 integral_Gamma_top [h(x)-h_obs(x)]^2 dA.
      // Only locally owned faces contribute, so the final MPI sum is the
      // distributed assembly of this scalar surface integral.
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          for (const unsigned int f : cell->face_indices())
            if (cell->at_boundary(f) && cell->face(f)->boundary_id() == top_boundary_id)
              {
                fe_face_values.reinit(cell, f);
                fe_face_values[this->introspection().extractors.temperature].get_function_values(
                  dynamic_topography.topography_vector(), topo_values);
                for (unsigned int q = 0; q < quadrature_formula_face.size(); ++q)
                  {
                    const double residual = topo_values[q] - target_topography(fe_face_values.quadrature_point(q));
                    local_objective += 0.5 * residual * residual * fe_face_values.JxW(q);
                  }
              }
      return Utilities::MPI::sum(local_objective, this->get_mpi_communicator());
    }

    template <int dim>
    void DynamicTopographyObjective<dim>::assemble_surface_topography_seed(
      LinearAlgebra::BlockVector &topography_adjoint, double &top_area,
      double &surface_pressure_weight) const
    {
      const auto &dynamic_topography = this->get_postprocess_manager().template
                                       get_matching_active_plugin<Postprocess::DynamicTopography<dim>>();
      AssertThrow(dynamic_topography.topography_vector().size() != 0,
                  ExcMessage("DynamicTopographyObjective requires the dynamic topography "
                             "postprocessor to have run before assembling the adjoint RHS."));
      const types::boundary_id top_boundary_id =
        this->get_geometry_model().translate_symbolic_boundary_name_to_id("top");
      const unsigned int quadrature_degree = this->get_fe().base_element(
                                               this->introspection().base_elements.velocities).degree + 1;
      const QGauss<dim-1> quadrature_formula_face(quadrature_degree);
      const unsigned int dofs_per_cell = this->get_fe().dofs_per_cell;
      FEFaceValues<dim> fe_face_values(this->get_mapping(), this->get_fe(), quadrature_formula_face,
                                       update_values | update_gradients | update_quadrature_points |
                                       update_normal_vectors | update_JxW_values);
      Vector<double> local_topography_adjoint(dofs_per_cell);
      std::vector<double> topo_values(quadrature_formula_face.size());
      topography_adjoint = 0.0;
      top_area = 0.0;
      surface_pressure_weight = 0.0;

      // The functional derivative with respect to the CBF topography is
      // bar(h)=h-h_obs. Its FE dual vector has entries
      //   b_i^h=int_Gamma bar(h) phi_i dA.
      //
      // CBF computes h from reduced normal stress divided by
      // Delta_rho |g|. The scalar pressure_weight accumulated here is the
      // companion seed required to transpose the mean-pressure correction in
      // the shared boundary operator. It uses the same quadrature density and
      // gravity values as the forward CBF evaluation.
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          for (const unsigned int f : cell->face_indices())
            if (cell->at_boundary(f) && cell->face(f)->boundary_id() == top_boundary_id)
              {
                fe_face_values.reinit(cell, f);
                local_topography_adjoint = 0.0;
                MaterialModel::MaterialModelInputs<dim> in(fe_face_values, cell,
                                                           this->introspection(), this->get_solution());
                MaterialModel::MaterialModelOutputs<dim> out(fe_face_values.n_quadrature_points,
                                                             this->n_compositional_fields());
                in.requested_properties = MaterialModel::MaterialProperties::density;
                this->get_material_model().evaluate(in, out);
                fe_face_values[this->introspection().extractors.temperature].get_function_values(
                  dynamic_topography.topography_vector(), topo_values);
                for (unsigned int q = 0; q < quadrature_formula_face.size(); ++q)
                  {
                    const Tensor<1,dim> gravity = this->get_gravity_model().gravity_vector(
                                                    fe_face_values.quadrature_point(q));
                    const double gravity_norm = gravity.norm();
                    const double density_contrast = out.densities[q] - dynamic_topography.get_density_above();
                    AssertThrow(std::abs(density_contrast) > std::numeric_limits<double>::min(),
                                ExcMessage("DynamicTopographyObjective encountered zero density contrast at the top boundary."));
                    AssertThrow(gravity_norm > std::numeric_limits<double>::min(),
                                ExcMessage("DynamicTopographyObjective encountered zero gravity magnitude at the top boundary."));
                    top_area += fe_face_values.JxW(q);
                    const double residual = topo_values[q] - target_topography(fe_face_values.quadrature_point(q));
                    surface_pressure_weight += residual / (density_contrast * gravity_norm) * fe_face_values.JxW(q);
                    for (unsigned int i = 0; i < dofs_per_cell; ++i)
                      local_topography_adjoint(i) += residual *
                                                     fe_face_values[this->introspection().extractors.temperature].value(i, q) *
                                                     fe_face_values.JxW(q);
                  }
                // This vector represents a boundary functional, not a primal
                // field interpolation. Direct local-to-global addition is
                // therefore followed by compress(add) across MPI ranks.
                cell->distribute_local_to_global(local_topography_adjoint, topography_adjoint);
              }
      topography_adjoint.compress(VectorOperation::add);
      top_area = Utilities::MPI::sum(top_area, this->get_mpi_communicator());
      surface_pressure_weight = Utilities::MPI::sum(surface_pressure_weight, this->get_mpi_communicator());
      AssertThrow(top_area > std::numeric_limits<double>::min(),
                  ExcMessage("DynamicTopographyObjective found zero top boundary area."));
    }



    template <int dim>
    void DynamicTopographyObjective<dim>::initialize_point_data_observations() const
    {
      if (point_data_initialized)
        return;

      AssertThrow(dim == 3,
                  ExcMessage("The dynamic-topography point-data target is currently implemented only in 3D."));
      const auto *geometry = dynamic_cast<const GeometryModel::SphericalShell<dim> *>(
                               &this->get_geometry_model());
      AssertThrow(geometry != nullptr,
                  ExcMessage("The dynamic-topography point-data target requires a spherical shell geometry."));
      const double radius = geometry->outer_radius();
      const double bin_width_radians = point_data_bin_width_degrees * constants::degree_to_radians;
      const types::boundary_id top_boundary_id =
        this->get_geometry_model().translate_symbolic_boundary_name_to_id("top");

      std::vector<Point<dim>> interior_positions;
      std::vector<Point<dim>> unit_positions;
      std::vector<double> point_areas;
      interior_positions.reserve(point_data_records.size());
      unit_positions.reserve(point_data_records.size());
      point_areas.reserve(point_data_records.size());
      for (const PointDataRecord &record : point_data_records)
        {
          const double longitude = record.longitude_degrees * constants::degree_to_radians;
          const double colatitude = (90.0 - record.latitude_degrees) * constants::degree_to_radians;
          Point<dim> unit_pos;
          unit_pos[0] = std::sin(colatitude) * std::cos(longitude);
          unit_pos[1] = std::sin(colatitude) * std::sin(longitude);
          unit_pos[2] = std::cos(colatitude);
          const Point<dim> position = unit_pos * radius;

          // Locate a small, but resolvable, distance inside the shell so the
          // point has a unique active cell while its FE interpolation remains
          // the surface limit. A 1e-8 fractional radial offset is large
          // enough to be resolved by point location on an Earth-radius shell.
          const Point<dim> interior_position = position * (1.0 - 1.0e-8);
          const double area = radius * radius * bin_width_radians * bin_width_radians *
                              std::cos(record.latitude_degrees * constants::degree_to_radians);
          AssertThrow(area > 0.0, ExcInternalError());
          interior_positions.push_back(interior_position);
          unit_positions.push_back(unit_pos);
          point_areas.push_back(area);
        }

      // This is deliberately a distributed bulk search. The point table is
      // submitted only by rank zero and routed once to the MPI rank owning the
      // relevant cell. Giving every rank the full table would duplicate point
      // searches N_rank times at production resolution.
      const GridTools::Cache<dim> point_location_cache(this->get_triangulation(),
                                                        this->get_mapping());
      const auto local_bboxes = GridTools::compute_mesh_predicate_bounding_box(
                                  this->get_triangulation(),
                                  [](const auto &cell) { return cell->is_locally_owned(); });
      const auto global_bboxes = GridTools::exchange_local_bounding_boxes(
                                   local_bboxes, this->get_mpi_communicator());
      const std::vector<Point<dim>> local_points =
        Utilities::MPI::this_mpi_process(this->get_mpi_communicator()) == 0 ?
        interior_positions : std::vector<Point<dim>>();
      const auto located = GridTools::distributed_compute_point_locations(
                             point_location_cache, local_points, global_bboxes);
      const auto &cells = std::get<0>(located);
      const auto &unit_points = std::get<1>(located);
      const auto &local_indices = std::get<2>(located);
      const auto &owners = std::get<4>(located);

      local_point_data_records.clear();
      double local_observed_area = 0.0;
      for (unsigned int cell_index = 0; cell_index < cells.size(); ++cell_index)
        {
          const auto &tria_cell = cells[cell_index];
          AssertThrow(tria_cell->is_locally_owned(), ExcInternalError());
          const typename DoFHandler<dim>::active_cell_iterator cell(
            &this->get_triangulation(), tria_cell->level(), tria_cell->index(),
            &this->get_dof_handler());
          bool on_top = false;
          for (const unsigned int face : cell->face_indices())
            if (cell->at_boundary(face) && cell->face(face)->boundary_id() == top_boundary_id)
              on_top = true;
          AssertThrow(on_top,
                      ExcMessage("A point-data observation was located in a cell not touching the top boundary."));

          for (unsigned int point_index = 0; point_index < local_indices[cell_index].size(); ++point_index)
            {
              AssertThrow(owners[cell_index][point_index] == 0,
                          ExcInternalError());
              const unsigned int record_index = local_indices[cell_index][point_index];
              const PointDataRecord &record = point_data_records[record_index];
              local_point_data_records.push_back({cell,
                                                  unit_points[cell_index][point_index],
                                                  interior_positions[record_index],
                                                  record.target,
                                                  record.uncertainty,
                                                  point_areas[record_index],
                                                  record_index,
                                                  record.domain_id});
              local_observed_area += point_areas[record_index];
            }
        }

      const unsigned int global_count = Utilities::MPI::sum(
                                          static_cast<unsigned int>(local_point_data_records.size()),
                                          this->get_mpi_communicator());
      AssertThrow(global_count == point_data_records.size(),
                  ExcMessage("Dynamic-topography point-data locations must be owned exactly once by the distributed mesh. "
                             "Located " + Utilities::int_to_string(global_count) + " of " +
                             Utilities::int_to_string(point_data_records.size()) + " records."));
      point_data_observed_area = Utilities::MPI::sum(local_observed_area,
                                                      this->get_mpi_communicator());
      AssertThrow(point_data_observed_area > std::numeric_limits<double>::min(), ExcInternalError());

      // Partition records by domain_id and initialize per-domain covariance
      // operators (C_g = D_g R(L_g) D_g on rank 0 when L_g > 0).
      std::map<unsigned int, std::vector<unsigned int>> domain_groups;
      for (unsigned int i = 0; i < point_data_records.size(); ++i)
        domain_groups[point_data_records[i].domain_id].push_back(i);

      const unsigned int n_domains = domain_groups.size();
      AssertThrow(point_data_correlation_lengths_degrees.size() == 1 ||
                  point_data_correlation_lengths_degrees.size() == n_domains,
                  ExcMessage("Point data/Correlation length must have either 1 entry or one entry per domain_id."));
      AssertThrow(point_data_domain_weights.empty() ||
                  point_data_domain_weights.size() == n_domains,
                  ExcMessage("Point data/Domain weights must be empty or have one entry per domain_id."));

      const bool is_root = (Utilities::MPI::this_mpi_process(this->get_mpi_communicator()) == 0);
      point_data_domains.clear();
      point_data_domains.reserve(n_domains);

      unsigned int domain_slot = 0;
      for (const auto &entry : domain_groups)
        {
          PointDataDomain domain;
          domain.domain_id = entry.first;
          domain.global_indices = entry.second;
          domain.correlation_length_degrees =
            (point_data_correlation_lengths_degrees.size() == 1
             ? point_data_correlation_lengths_degrees[0]
             : point_data_correlation_lengths_degrees[domain_slot]);
          domain.weight =
            (point_data_domain_weights.empty()
             ? 1.0
             : point_data_domain_weights[domain_slot]);

          domain.observed_area = 0.0;
          for (const unsigned int gidx : domain.global_indices)
            domain.observed_area += point_areas[gidx];
          AssertThrow(domain.observed_area > std::numeric_limits<double>::min(), ExcInternalError());

          const unsigned int n_g = domain.global_indices.size();
          domain.inv_diag_scale.resize(n_g);
          for (unsigned int a = 0; a < n_g; ++a)
            {
              const unsigned int gidx = domain.global_indices[a];
              const double sigma_eff = std::sqrt(
                point_data_records[gidx].uncertainty * point_data_records[gidx].uncertainty +
                point_data_uncertainty_floor * point_data_uncertainty_floor);
              domain.inv_diag_scale[a] = std::sqrt(point_areas[gidx] / domain.observed_area) / sigma_eff;
            }

          domain.ones_c_inv_ones = 0.0;
          if (is_root)
            {
              if (domain.correlation_length_degrees > 0.0)
                {
                  domain.cholesky_R.resize(static_cast<std::size_t>(n_g) * n_g, 0.0);
                  const double rad_to_deg = 180.0 / numbers::PI;
                  const double inv_L = 1.0 / domain.correlation_length_degrees;
                  for (unsigned int a = 0; a < n_g; ++a)
                    {
                      const Point<dim> &xa = unit_positions[domain.global_indices[a]];
                      domain.cholesky_R[static_cast<std::size_t>(a) * n_g + a] = 1.0;
                      for (unsigned int b = a + 1; b < n_g; ++b)
                        {
                          const Point<dim> &xb = unit_positions[domain.global_indices[b]];
                          const double cos_ang = std::max(-1.0, std::min(1.0, xa * xb));
                          const double dist_deg = std::acos(cos_ang) * rad_to_deg;
                          const double corr = std::exp(-dist_deg * inv_L);
                          domain.cholesky_R[static_cast<std::size_t>(a) * n_g + b] = corr;
                          domain.cholesky_R[static_cast<std::size_t>(b) * n_g + a] = corr;
                        }
                    }

                  const char uplo = 'L';
                  const dealii::types::blas_int n_blas = static_cast<dealii::types::blas_int>(n_g);
                  dealii::types::blas_int info = 0;
                  dealii::potrf(&uplo, &n_blas, domain.cholesky_R.data(), &n_blas, &info);
                  AssertThrow(info == 0,
                              ExcMessage("Cholesky factorization (dpotrf) failed for dynamic-topography "
                                         "point-data correlation matrix (domain_id=" +
                                         Utilities::int_to_string(domain.domain_id) + ", info=" +
                                         Utilities::int_to_string(info) + ")."));

                  domain.c_inv_ones = domain.inv_diag_scale;
                  const dealii::types::blas_int nrhs = 1;
                  dealii::potrs(&uplo, &n_blas, &nrhs, domain.cholesky_R.data(), &n_blas,
                                domain.c_inv_ones.data(), &n_blas, &info);
                  AssertThrow(info == 0,
                              ExcMessage("Cholesky triangular solve (dpotrs) failed for C^{-1}1."));
                  for (unsigned int a = 0; a < n_g; ++a)
                    {
                      domain.c_inv_ones[a] *= domain.inv_diag_scale[a];
                      domain.ones_c_inv_ones += domain.c_inv_ones[a];
                    }
                }
              else
                {
                  domain.c_inv_ones.resize(n_g);
                  for (unsigned int a = 0; a < n_g; ++a)
                    {
                      domain.c_inv_ones[a] = domain.inv_diag_scale[a] * domain.inv_diag_scale[a];
                      domain.ones_c_inv_ones += domain.c_inv_ones[a];
                    }
                }

              // Log exact null-model weighted signal energy 2*J_g(h=0) for energy normalization.
              std::vector<double> r_null(n_g), w_null(n_g);
              for (unsigned int a = 0; a < n_g; ++a)
                r_null[a] = -point_data_records[domain.global_indices[a]].target;
              if (domain.correlation_length_degrees > 0.0)
                {
                  for (unsigned int a = 0; a < n_g; ++a)
                    w_null[a] = domain.inv_diag_scale[a] * r_null[a];
                  const char uplo = 'L';
                  const dealii::types::blas_int n_blas = static_cast<dealii::types::blas_int>(n_g);
                  const dealii::types::blas_int nrhs = 1;
                  dealii::types::blas_int info = 0;
                  dealii::potrs(&uplo, &n_blas, &nrhs, domain.cholesky_R.data(), &n_blas,
                                w_null.data(), &n_blas, &info);
                  AssertThrow(info == 0, ExcInternalError());
                  for (unsigned int a = 0; a < n_g; ++a)
                    w_null[a] *= domain.inv_diag_scale[a];
                }
              else
                {
                  for (unsigned int a = 0; a < n_g; ++a)
                    w_null[a] = domain.inv_diag_scale[a] * domain.inv_diag_scale[a] * r_null[a];
                }
              double r_bar = 0.0;
              if (remove_point_data_weighted_residual_mean)
                {
                  double num = 0.0;
                  for (unsigned int a = 0; a < n_g; ++a)
                    num += w_null[a];
                  r_bar = num / domain.ones_c_inv_ones;
                }
              double null_energy = 0.0;
              for (unsigned int a = 0; a < n_g; ++a)
                null_energy += (r_null[a] - r_bar) * (w_null[a] - r_bar * domain.c_inv_ones[a]);
              this->get_pcout() << "ASPECT_DT_POINT_DATA_DOMAIN id=" << domain.domain_id
                                << " n_points=" << n_g
                                << " correlation_length_deg=" << domain.correlation_length_degrees
                                << " weight=" << domain.weight
                                << " null_energy_2J0=" << std::setprecision(12) << null_energy
                                << std::endl;
            }

          point_data_domains.push_back(std::move(domain));
          ++domain_slot;
        }
      point_data_initialized = true;
    }



    template <int dim>
    std::vector<double>
    DynamicTopographyObjective<dim>::point_data_predictions() const
    {
      initialize_point_data_observations();
      const auto &dynamic_topography = this->get_postprocess_manager().template
                                       get_matching_active_plugin<Postprocess::DynamicTopography<dim>>();
      std::vector<double> predictions;
      predictions.reserve(local_point_data_records.size());
      for (const LocalPointDataRecord &record : local_point_data_records)
        {
          const Quadrature<dim> quadrature_formula(std::vector<Point<dim>>{record.unit_point});
          FEValues<dim> fe_values(this->get_mapping(), this->get_fe(), quadrature_formula, update_values);
          fe_values.reinit(record.cell);
          std::vector<double> value(1);
          fe_values[this->introspection().extractors.temperature].get_function_values(
            dynamic_topography.topography_vector(), value);
          predictions.push_back(value[0]);
        }
      return predictions;
    }



    template <int dim>
    double DynamicTopographyObjective<dim>::compute_point_data_misfit_and_seeds(
      const std::vector<double> &predictions,
      std::vector<double> &local_seeds) const
    {
      AssertDimension(predictions.size(), local_point_data_records.size());
      local_seeds.assign(predictions.size(), 0.0);

      // Fast distributed path for the single-domain diagonal covariance case.
      if (point_data_domains.size() == 1 &&
          point_data_domains[0].correlation_length_degrees == 0.0)
        {
          const double domain_weight = point_data_domains[0].weight;
          double mean_residual = 0.0;
          if (remove_point_data_weighted_residual_mean)
            {
              double local_weighted_residual = 0.0;
              double local_weight = 0.0;
              for (unsigned int index = 0; index < predictions.size(); ++index)
                {
                  const LocalPointDataRecord &record = local_point_data_records[index];
                  const double variance = record.uncertainty * record.uncertainty +
                                          point_data_uncertainty_floor * point_data_uncertainty_floor;
                  const double weight = record.area / variance;
                  local_weighted_residual += weight * (predictions[index] - record.target);
                  local_weight += weight;
                }
              const double weighted_residual = Utilities::MPI::sum(local_weighted_residual,
                                                                    this->get_mpi_communicator());
              const double total_weight = Utilities::MPI::sum(local_weight,
                                                              this->get_mpi_communicator());
              AssertThrow(total_weight > std::numeric_limits<double>::min(), ExcInternalError());
              mean_residual = weighted_residual / total_weight;
            }

          double local_value = 0.0;
          for (unsigned int index = 0; index < predictions.size(); ++index)
            {
              const LocalPointDataRecord &record = local_point_data_records[index];
              const double variance = record.uncertainty * record.uncertainty +
                                      point_data_uncertainty_floor * point_data_uncertainty_floor;
              const double residual = predictions[index] - record.target - mean_residual;
              const double seed = domain_weight * record.area /
                                  (point_data_observed_area * variance) * residual;
              local_seeds[index] = seed;
              local_value += 0.5 * seed * residual;
            }
          return Utilities::MPI::sum(local_value, this->get_mpi_communicator());
        }

      // General path: correlated covariance C_g = D_g R(L_g) D_g and/or
      // multi-domain independent datum removal on rank 0.
      const MPI_Comm comm = this->get_mpi_communicator();
      const bool is_root = (Utilities::MPI::this_mpi_process(comm) == 0);
      const unsigned int n_total = point_data_records.size();

      std::vector<double> local_global_pred(n_total, 0.0);
      for (unsigned int index = 0; index < predictions.size(); ++index)
        local_global_pred[local_point_data_records[index].global_index] = predictions[index];

      std::vector<double> global_pred(is_root ? n_total : 0, 0.0);
      MPI_Reduce(local_global_pred.data(),
                 is_root ? global_pred.data() : nullptr,
                 static_cast<int>(n_total),
                 MPI_DOUBLE,
                 MPI_SUM,
                 0,
                 comm);

      double total_value = 0.0;
      std::vector<double> global_seeds(n_total, 0.0);
      if (is_root)
        {
          for (const PointDataDomain &domain : point_data_domains)
            {
              const unsigned int n_g = domain.global_indices.size();
              std::vector<double> r(n_g), w(n_g);
              for (unsigned int a = 0; a < n_g; ++a)
                {
                  const unsigned int gidx = domain.global_indices[a];
                  r[a] = global_pred[gidx] - point_data_records[gidx].target;
                }

              if (domain.correlation_length_degrees > 0.0)
                {
                  for (unsigned int a = 0; a < n_g; ++a)
                    w[a] = domain.inv_diag_scale[a] * r[a];
                  const char uplo = 'L';
                  const dealii::types::blas_int n_blas = static_cast<dealii::types::blas_int>(n_g);
                  const dealii::types::blas_int nrhs = 1;
                  dealii::types::blas_int info = 0;
                  dealii::potrs(&uplo, &n_blas, &nrhs, domain.cholesky_R.data(), &n_blas,
                                w.data(), &n_blas, &info);
                  AssertThrow(info == 0,
                              ExcMessage("Cholesky triangular solve (dpotrs) failed during point-data evaluation."));
                  for (unsigned int a = 0; a < n_g; ++a)
                    w[a] *= domain.inv_diag_scale[a];
                }
              else
                {
                  for (unsigned int a = 0; a < n_g; ++a)
                    w[a] = domain.inv_diag_scale[a] * domain.inv_diag_scale[a] * r[a];
                }

              double r_bar = 0.0;
              if (remove_point_data_weighted_residual_mean)
                {
                  double num = 0.0;
                  for (unsigned int a = 0; a < n_g; ++a)
                    num += w[a];
                  r_bar = num / domain.ones_c_inv_ones;
                }

              double domain_value = 0.0;
              for (unsigned int a = 0; a < n_g; ++a)
                {
                  const double r_tilde = r[a] - r_bar;
                  const double u_a = w[a] - r_bar * domain.c_inv_ones[a];
                  domain_value += 0.5 * r_tilde * u_a;
                  global_seeds[domain.global_indices[a]] = domain.weight * u_a;
                }
              total_value += domain.weight * domain_value;
            }
        }

      MPI_Bcast(&total_value, 1, MPI_DOUBLE, 0, comm);
      MPI_Bcast(global_seeds.data(), static_cast<int>(n_total), MPI_DOUBLE, 0, comm);

      for (unsigned int index = 0; index < predictions.size(); ++index)
        local_seeds[index] = global_seeds[local_point_data_records[index].global_index];

      return total_value;
    }



    template <int dim>
    double DynamicTopographyObjective<dim>::evaluate_point_data() const
    {
      const std::vector<double> predictions = point_data_predictions();
      std::vector<double> unused_seeds;
      return compute_point_data_misfit_and_seeds(predictions, unused_seeds);
    }



    template <int dim>
    void DynamicTopographyObjective<dim>::assemble_point_data_seed(
      LinearAlgebra::BlockVector &topography_adjoint,
      double &top_area,
      double &surface_pressure_weight) const
    {
      const std::vector<double> predictions = point_data_predictions();
      std::vector<double> local_seeds;
      compute_point_data_misfit_and_seeds(predictions, local_seeds);
      const auto &dynamic_topography = this->get_postprocess_manager().template
                                       get_matching_active_plugin<Postprocess::DynamicTopography<dim>>();
      const types::boundary_id top_boundary_id =
        this->get_geometry_model().translate_symbolic_boundary_name_to_id("top");
      const unsigned int quadrature_degree = this->get_fe().base_element(
                                               this->introspection().base_elements.velocities).degree + 1;
      const QGauss<dim-1> face_quadrature(quadrature_degree);
      FEFaceValues<dim> face_values(this->get_mapping(), this->get_fe(), face_quadrature,
                                    update_JxW_values);
      top_area = 0.0;
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          for (const unsigned int face : cell->face_indices())
            if (cell->at_boundary(face) && cell->face(face)->boundary_id() == top_boundary_id)
              {
                face_values.reinit(cell, face);
                for (unsigned int q = 0; q < face_quadrature.size(); ++q)
                  top_area += face_values.JxW(q);
              }
      top_area = Utilities::MPI::sum(top_area, this->get_mpi_communicator());
      AssertThrow(top_area > std::numeric_limits<double>::min(), ExcInternalError());

      topography_adjoint = 0.0;
      surface_pressure_weight = 0.0;
      const unsigned int dofs_per_cell = this->get_fe().dofs_per_cell;
      Vector<double> local_adjoint(dofs_per_cell);
      std::vector<types::global_dof_index> dof_indices(dofs_per_cell);
      for (unsigned int index = 0; index < predictions.size(); ++index)
        {
          const LocalPointDataRecord &record = local_point_data_records[index];
          const Quadrature<dim> quadrature_formula(std::vector<Point<dim>>{record.unit_point});
          FEValues<dim> fe_values(this->get_mapping(), this->get_fe(), quadrature_formula,
                                  update_values | update_gradients | update_quadrature_points);
          fe_values.reinit(record.cell);
          MaterialModel::MaterialModelInputs<dim> in(fe_values, record.cell,
                                                     this->introspection(), this->get_solution());
          MaterialModel::MaterialModelOutputs<dim> out(1, this->n_compositional_fields());
          in.requested_properties = MaterialModel::MaterialProperties::density;
          this->get_material_model().evaluate(in, out);
          const Tensor<1,dim> gravity = this->get_gravity_model().gravity_vector(record.position);
          const double gravity_norm = gravity.norm();
          const double density_contrast = out.densities[0] - dynamic_topography.get_density_above();
          AssertThrow(std::abs(density_contrast) > std::numeric_limits<double>::min() &&
                      gravity_norm > std::numeric_limits<double>::min(), ExcInternalError());
          const double seed = local_seeds[index];
          surface_pressure_weight += seed / (density_contrast * gravity_norm);
          local_adjoint = 0.0;
          record.cell->get_dof_indices(dof_indices);
          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            local_adjoint(i) = seed * fe_values[this->introspection().extractors.temperature].value(i, 0);
          // This is a dual boundary functional.  Do not distribute the
          // primal Dirichlet constraints here: doing so removes the CBF
          // topography seed at the surface.  This matches the established
          // continuous-surface objective assembly above.
          record.cell->distribute_local_to_global(local_adjoint, topography_adjoint);
        }
      topography_adjoint.compress(VectorOperation::add);
      surface_pressure_weight = Utilities::MPI::sum(surface_pressure_weight,
                                                     this->get_mpi_communicator());
    }

    template <int dim>
    void DynamicTopographyObjective<dim>::assemble_adjoint_right_hand_side(
      LinearAlgebra::BlockVector &rhs) const
    {
      const auto &dynamic_topography = this->get_postprocess_manager().template
                                       get_matching_active_plugin<Postprocess::DynamicTopography<dim>>();
      LinearAlgebra::BlockVector topography_adjoint(this->introspection().index_sets.system_partitioning,
                                                    this->introspection().index_sets.system_relevant_partitioning,
                                                    this->get_mpi_communicator());
      double top_area = 0.0, surface_pressure_weight = 0.0;
      if (target_topography_model == "point data")
        assemble_point_data_seed(topography_adjoint, top_area, surface_pressure_weight);
      else
        assemble_surface_topography_seed(topography_adjoint, top_area, surface_pressure_weight);

      // Apply (partial h/partial [u,p])^T bar(h). This contributes only the
      // state-dependent path of the objective; density and viscosity
      // derivatives of the same CBF expression are handled as direct kernels
      // below to avoid mixing state and parameter derivatives.
      DynamicTopographyBoundaryOperator<dim>(this->get_simulator()).add_state_transpose(
        topography_adjoint, top_area, surface_pressure_weight,
        dynamic_topography.get_density_above(), rhs,
        Postprocess::DynamicTopographyBoundary::surface);
    }

    template <int dim>
    void DynamicTopographyObjective<dim>::add_direct_kernel_contributions(
      const std::string &objective_name, KernelRepository<dim> &kernels) const
    {
      const auto &dynamic_topography = this->get_postprocess_manager().template
                                       get_matching_active_plugin<Postprocess::DynamicTopography<dim>>();
      LinearAlgebra::BlockVector topography_adjoint(this->introspection().index_sets.system_partitioning,
                                                    this->introspection().index_sets.system_relevant_partitioning,
                                                    this->get_mpi_communicator());
      double top_area = 0.0, surface_pressure_weight = 0.0;
      if (target_topography_model == "point data")
        assemble_point_data_seed(topography_adjoint, top_area, surface_pressure_weight);
      else
        assemble_surface_topography_seed(topography_adjoint, top_area, surface_pressure_weight);

      // Holding the Stokes solution fixed, transpose h=sigma_nn/(Delta_rho|g|)
      // through Delta_rho and the viscosity-dependent reduced stress. These
      // terms complement the implicit-state kernel produced by the Stokes
      // adjoint and are stored under the same objective name.
      DynamicTopographyBoundaryOperator<dim>(this->get_simulator()).add_direct_kernel_contributions(
        topography_adjoint, dynamic_topography.topography_vector(), dynamic_topography.get_density_above(),
        objective_name, kernels, Postprocess::DynamicTopographyBoundary::surface);
    }

    template <int dim>
    void DynamicTopographyObjective<dim>::declare_parameters (ParameterHandler &prm)
    {
      prm.enter_subsection ("Adjoint");
      {
        prm.enter_subsection ("Dynamic topography");
        {
          prm.declare_entry ("Target topography model", "none", Patterns::Selection ("none|function|point data"),
                             "The model used to prescribe the target dynamic topography. The dynamic topography "
                             "objective evaluates one half of the squared misfit between the computed and target "
                             "topography. A target topography model is required when this objective is used.");
          prm.enter_subsection ("Function");
          {
            prm.declare_entry ("Coordinate system", "spherical", Patterns::Selection ("cartesian|spherical|depth"),
                               "A selection that determines the assumed coordinate system for the target function "
                               "variables. Allowed values are `cartesian', `spherical', and `depth'. `spherical' "
                               "coordinates are interpreted as r,phi or r,phi,theta in 2d/3d respectively with theta "
                               "being the polar angle.");
            Functions::ParsedFunction<dim>::declare_parameters (prm, 1);
            prm.declare_entry ("Variable names", dim == 2 ? "r,phi" : "r,phi,theta", Patterns::Anything(),
                               "Names of the coordinates used in the target topography function.");
            prm.declare_entry ("Function expression", "", Patterns::Anything(), "Target dynamic topography in meters.");
          }
          prm.leave_subsection();
          prm.enter_subsection("Point data");
          {
            prm.declare_entry("Data file", "", Patterns::FileName(),
                              "Tabular surface observations with comment lines beginning '#', followed by "
                              "columns lon_deg, lat_deg, moho_depth_km, residual_elevation_m, and "
                              "residual_elevation_sigma_m.");
            prm.declare_entry("Angular bin width", "1.0", Patterns::Double(0.0),
                              "Angular width in degrees used to assign an area to each published bin.");
            prm.declare_entry("Uncertainty floor", "0.0", Patterns::Double(0.0),
                              "Model-discrepancy uncertainty floor in metres, added in quadrature to the "
                              "published point uncertainty.");
            prm.declare_entry("Remove weighted residual mean", "true", Patterns::Bool(),
                              "Remove the area and inverse-variance (or GLS) weighted mean residual "
                              "independently within each observation domain before evaluating the "
                              "objective and adjoint seed.");
            prm.declare_entry("Correlation length", "0.0", Patterns::List(Patterns::Double(0.0)),
                              "Exponential isotropic spatial correlation length(s) L in degrees for "
                              "C = D R(L) D with R_ij = exp(-Delta_theta_ij / L). Supply a single value "
                              "for all domains or one value per domain_id. Zero selects the diagonal model.");
            prm.declare_entry("Domain weights", "", Patterns::List(Patterns::Double(0.0)),
                              "Optional comma-separated nonnegative scalar weights for each domain_id "
                              "(in ascending domain_id order). When empty, every domain has unit weight.");
          }
          prm.leave_subsection();
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();
    }

    template <int dim>
    void DynamicTopographyObjective<dim>::parse_parameters (ParameterHandler &prm)
    {
      prm.enter_subsection ("Adjoint");
      {
        prm.enter_subsection ("Dynamic topography");
        {
          target_topography_model = prm.get ("Target topography model");
          AssertThrow(target_topography_model != "none",
                      ExcMessage("Dynamic topography objective requires a target topography model. "
                                 "Set Adjoint/Dynamic topography/Target topography model."));
          if (target_topography_model == "function")
            {
              prm.enter_subsection ("Function");
              {
                target_coordinate_system = Utilities::Coordinates::string_to_coordinate_system(
                                             prm.get ("Coordinate system"));
              }
              try
                {
                  target_topography_function.parse_parameters (prm);
                }
              catch (...)
                {
                  std::cerr << "ERROR: FunctionParser failed to parse\n\t'Adjoint.Dynamic topography.Function'\n"
                            << "with expression\n\t'" << prm.get ("Function expression") << "'"
                            << "More information about the cause of the parse error \n"
                            << "is shown below.\n";
                  throw;
                }
              prm.leave_subsection();
            }
          else if (target_topography_model == "point data")
            {
              prm.enter_subsection("Point data");
              point_data_file = prm.get("Data file");
              point_data_bin_width_degrees = prm.get_double("Angular bin width");
              point_data_uncertainty_floor = prm.get_double("Uncertainty floor");
              remove_point_data_weighted_residual_mean = prm.get_bool("Remove weighted residual mean");
              point_data_correlation_lengths_degrees =
                Utilities::string_to_double(Utilities::split_string_list(prm.get("Correlation length")));
              const std::string domain_weights_str = prm.get("Domain weights");
              point_data_domain_weights =
                domain_weights_str.empty()
                ? std::vector<double>()
                : Utilities::string_to_double(Utilities::split_string_list(domain_weights_str));
              prm.leave_subsection();
              AssertThrow(!point_data_file.empty(),
                          ExcMessage("Dynamic-topography point-data target requires Point data/Data file."));
              AssertThrow(point_data_bin_width_degrees > 0.0,
                          ExcMessage("Dynamic-topography point-data Angular bin width must be positive."));
              AssertThrow(!point_data_correlation_lengths_degrees.empty(),
                          ExcMessage("Point data/Correlation length must contain at least one value."));
              std::ifstream input(point_data_file);
              AssertThrow(input.good(), ExcMessage("Could not open dynamic-topography point-data file: " + point_data_file));
              std::string line;
              bool header_read = false;
              bool has_domain_id_column = false;
              while (std::getline(input, line))
                {
                  if (line.empty() || line[0] == '#')
                    continue;
                  std::istringstream parser(line);
                  if (!header_read)
                    {
                      std::string longitude, latitude, moho, value, uncertainty, domain_col;
                      parser >> longitude >> latitude >> moho >> value >> uncertainty;
                      AssertThrow(longitude == "lon_deg" && latitude == "lat_deg" &&
                                  moho == "moho_depth_km" && value == "residual_elevation_m" &&
                                  uncertainty == "residual_elevation_sigma_m",
                                  ExcMessage("Unexpected dynamic-topography point-data header in " + point_data_file));
                      if (parser >> domain_col)
                        {
                          AssertThrow(domain_col == "domain_id",
                                      ExcMessage("Optional 6th point-data column must be named domain_id in " + point_data_file));
                          has_domain_id_column = true;
                        }
                      header_read = true;
                      continue;
                    }
                  PointDataRecord record;
                  record.domain_id = 0;
                  double ignored_moho;
                  parser >> record.longitude_degrees >> record.latitude_degrees >> ignored_moho >>
                    record.target >> record.uncertainty;
                  if (has_domain_id_column)
                    parser >> record.domain_id;
                  AssertThrow(parser.good() || parser.eof(),
                              ExcMessage("Invalid dynamic-topography point-data row in " + point_data_file));
                  AssertThrow(std::isfinite(record.longitude_degrees) && std::isfinite(record.latitude_degrees) &&
                              std::isfinite(record.target) && std::isfinite(record.uncertainty) &&
                              record.uncertainty > 0.0,
                              ExcMessage("Point-data observations require finite coordinates, target, and positive uncertainty."));
                  point_data_records.push_back(record);
                }
              AssertThrow(header_read && !point_data_records.empty(),
                          ExcMessage("No dynamic-topography point-data observations were read from " + point_data_file));
            }
          else
            AssertThrow (false, ExcNotImplemented());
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
    ASPECT_REGISTER_ADJOINT_OBJECTIVE(DynamicTopographyObjective,
                                      "dynamic topography",
                                      "Objective functional for instantaneous dynamic-topography inversion. The objective "
                                      "evaluates one half of the squared surface dynamic topography misfit and assembles the "
                                      "corresponding top-boundary adjoint right hand side.")
  }
}
