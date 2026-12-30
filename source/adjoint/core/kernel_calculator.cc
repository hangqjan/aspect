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

#include <aspect/adjoint/core/kernel_calculator.h>
#include <aspect/adjoint/optimization/viscosity_control_interface.h>
#include <aspect/simulator.h>
#include <aspect/adjoint/operators/conservative_stokes_controls.h>

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim>
    void
    KernelRepository<dim>::add_contribution(const KernelContributionKey &key,
                                            const Vector<double> &values)
    {
      // Contributions are intentionally not summed on insertion. The full
      // key preserves objective, physical path, and differentiated property,
      // which makes double-counting visible and lets output combine terms
      // explicitly only after their provenance has been recorded.
      AssertThrow(contribution_map.find(key) == contribution_map.end(),
                  ExcMessage("Duplicate adjoint kernel contribution for objective <"
                             + key.objective_name + ">, physics term <"
                             + key.physics_term_name + ">, and physical property <"
                             + property_name(key.property) + ">."));
      contribution_map[key] = values;
    }



    template <int dim>
    void
    KernelRepository<dim>::set_cell_volumes(const Vector<double> &values)
    {
      cell_volume_values = values;
    }



    template <int dim>
    const Vector<double> &
    KernelRepository<dim>::cell_volumes() const
    {
      return cell_volume_values;
    }



    template <int dim>
    bool
    KernelRepository<dim>::empty() const
    {
      return contribution_map.empty();
    }



    template <int dim>
    unsigned int
    KernelRepository<dim>::n_contributions() const
    {
      return contribution_map.size();
    }



    template <int dim>
    const std::map<KernelContributionKey, Vector<double>> &
    KernelRepository<dim>::contributions() const
    {
      return contribution_map;
    }



    template <int dim>
    void
    KernelRepository<dim>::add_viscosity_control_gradient(
      const std::string &objective_name,
      const std::string &physics_term_name,
      const std::vector<double> &values)
    {
      const auto key = std::make_pair(objective_name, physics_term_name);
      const auto insertion = viscosity_control_gradient_map.emplace(key, values);
      AssertThrow(insertion.second,
                  ExcMessage("Duplicate scalar-viscosity adjoint contribution for objective <"
                             + objective_name + "> and physics term <"
                             + physics_term_name + ">."));
    }



    template <int dim>
    const std::map<std::pair<std::string, std::string>, std::vector<double>> &
    KernelRepository<dim>::viscosity_control_gradients() const
    {
      return viscosity_control_gradient_map;
    }



    template <int dim>
    std::vector<double>
    KernelRepository<dim>::total_viscosity_control_gradient(
      const std::string &objective_name) const
    {
      std::vector<double> result;
      for (const auto &entry : viscosity_control_gradient_map)
        if (entry.first.first == objective_name)
          {
            if (result.empty())
              result.assign(entry.second.size(), 0.0);
            AssertThrow(result.size() == entry.second.size(),
                        ExcMessage("Scalar-viscosity contributions for one objective "
                                   "have inconsistent control dimensions."));
            for (unsigned int i = 0; i < result.size(); ++i)
              result[i] += entry.second[i];
          }
      return result;
    }



    template <int dim>
    void
    KernelRepository<dim>::add_density_control_covector(
      const std::string &objective_name,
      const LinearAlgebra::Vector &values)
    {
      auto &slot = density_control_covector_map[objective_name];
      if (slot.size() == 0)
        slot = values;
      else
        slot += values;
    }



    template <int dim>
    bool
    KernelRepository<dim>::has_density_control_covector(
      const std::string &objective_name) const
    {
      return density_control_covector_map.find(objective_name) !=
             density_control_covector_map.end();
    }



    template <int dim>
    const std::map<std::string, LinearAlgebra::Vector> &
    KernelRepository<dim>::density_control_covectors() const
    {
      return density_control_covector_map;
    }



    template <int dim>
    KernelCalculator<dim>::KernelCalculator(const Simulator<dim> &simulator)
    {
      this->initialize_simulator(simulator);
    }



    template <int dim>
    KernelRepository<dim>
    KernelCalculator<dim>::calculate(
      const std::vector<std::unique_ptr<ObjectiveResult>> &objective_results,
      const std::vector<std::unique_ptr<AdjointState>> &adjoint_states) const
    {
      AssertThrow(objective_results.size() == adjoint_states.size(),
                  ExcMessage("The number of objective results must match the number of adjoint states."));

      KernelRepository<dim> kernels;

      if (this->get_parameters().use_conservative_reference_density_discretization)
        {
          ConservativeStokesControls<dim> controls(this->get_simulator());
          for (unsigned int k=0; k<objective_results.size(); ++k)
            {
              auto dual=controls.evaluate(adjoint_states[k]->solution);
              if (k==0)kernels.set_cell_volumes(dual.volumes);
              for (const auto &cell : this->get_dof_handler().active_cell_iterators())
                if (cell->is_locally_owned())
                  {
                    const auto e=cell->active_cell_index();
                    AssertThrow(dual.volumes[e]>0,ExcMessage("Conservative P0 control has zero volume."));
                    dual.additive_viscosity[e]/=dual.volumes[e];
                    dual.buoyancy_density[e]/=dual.volumes[e];
                  }
              kernels.add_contribution({objective_results[k]->objective_name,"conservative Stokes independent P0 controls",PhysicalProperty::viscosity},dual.additive_viscosity);
              kernels.add_contribution({objective_results[k]->objective_name,"conservative Stokes independent P0 controls",PhysicalProperty::density},dual.buoyancy_density);
            }
          return kernels;
        }

      const auto *viscosity_controls =
        dynamic_cast<const ViscosityControlInterface<dim> *>(&this->get_material_model());

      const unsigned int n_active_cells = this->get_triangulation().n_active_cells();
      const unsigned int quadrature_degree =
        this->get_fe().base_element(this->introspection().base_elements.velocities).degree + 1;
      const QGauss<dim> quadrature_formula(quadrature_degree);

      FEValues<dim> fe_values(this->get_mapping(),
                              this->get_fe(),
                              quadrature_formula,
                              update_values |
                              update_gradients |
                              update_quadrature_points |
                              update_JxW_values);

      const bool has_density_control =
        this->introspection().compositional_name_exists("density_correction");
      const unsigned int density_control_field =
        has_density_control
        ? this->introspection().compositional_index_for_name("density_correction")
        : numbers::invalid_unsigned_int;
      const unsigned int density_control_component =
        has_density_control
        ? this->introspection().component_indices.compositional_fields[density_control_field]
        : numbers::invalid_unsigned_int;
      const unsigned int density_control_block =
        has_density_control
        ? this->introspection().block_indices.compositional_fields[density_control_field]
        : numbers::invalid_unsigned_int;
      types::global_dof_index density_control_block_first = 0;
      if (has_density_control)
        for (unsigned int b = 0; b < density_control_block; ++b)
          density_control_block_first += this->introspection().system_dofs_per_block[b];

      const auto density_averaging_operation = this->get_parameters().material_averaging;
      const bool averages_density =
        density_averaging_operation == MaterialModel::MaterialAveraging::arithmetic_average
        || density_averaging_operation == MaterialModel::MaterialAveraging::harmonic_average
        || density_averaging_operation == MaterialModel::MaterialAveraging::geometric_average
        || density_averaging_operation == MaterialModel::MaterialAveraging::log_average;

      // For incompressible Stokes, write the weak residual schematically as
      //
      //   R(v)=integral [2 eta eps(u):eps(v)-rho g.v-p div(v)] dx.
      //
      // If z solves (dR/d[u,p])^T z=bar(J), then the property gradients from
      // the implicit state path are
      //
      //   dJ/d(rho) = -g.z,
      //   dJ/d(eta) = 2 eps(u):eps(z).
      //
      // Kernels are kept separate for each objective so users can inspect or
      // combine objective contributions explicitly after output.
      for (unsigned int objective_index = 0; objective_index < objective_results.size(); ++objective_index)
        {
          const std::string &objective_name = objective_results[objective_index]->objective_name;
          const LinearAlgebra::BlockVector &adjoint_solution = adjoint_states[objective_index]->solution;
          // StokesAdjointSolver exports an owned-only vector so it can be
          // safely accumulated and persisted.  FEValues evaluation below,
          // however, accesses every DoF on a locally owned cell, including
          // values owned by neighboring ranks.  Materialize a short-lived
          // ghosted read view before evaluating the adjoint field; using the
          // owned-only vector here silently drops those interface DoFs.
          LinearAlgebra::BlockVector adjoint_solution_read;
          adjoint_solution_read.reinit(
            this->introspection().index_sets.system_partitioning,
            this->introspection().index_sets.system_relevant_partitioning,
            this->get_mpi_communicator());
          adjoint_solution_read = adjoint_solution;

          Vector<double> cell_volumes(n_active_cells);
          Vector<double> density_volume(n_active_cells);
          Vector<double> viscosity_volume(n_active_cells);
          std::vector<double> viscosity_control_gradient(
            viscosity_controls == nullptr ? 0 : viscosity_controls->n_viscosity_controls(), 0.0);
          LinearAlgebra::Vector density_control_covector;
          if (has_density_control)
            {
              density_control_covector.reinit(
                this->introspection().index_sets.system_partitioning[density_control_block],
                this->get_mpi_communicator());
              density_control_covector = 0.0;
            }
          std::vector<types::global_dof_index> cell_dof_indices(this->get_fe().dofs_per_cell);
          std::vector<double> local_density_covector(this->get_fe().dofs_per_cell);
          std::vector<LinearAlgebra::Vector::size_type> cov_indices;
          std::vector<double> cov_values;

          for (const auto &cell : this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                fe_values.reinit(cell);

                // MaterialModelInputs is used here only as a convenient FE
                // evaluator for the adjoint velocity z at quadrature points;
                // no material model is evaluated on this synthetic state.
                MaterialModel::MaterialModelInputs<dim> adjoint_in(fe_values,
                                                                   cell,
                                                                   this->introspection(),
                                                                   adjoint_solution_read);
                MaterialModel::MaterialModelInputs<dim> forward_in(fe_values,
                                                                   cell,
                                                                   this->introspection(),
                                                                   this->get_solution());
                MaterialModel::MaterialModelOutputs<dim> forward_out(
                  quadrature_formula.size(), this->n_compositional_fields());
                const bool need_density_eval = has_density_control && averages_density;
                if (viscosity_controls != nullptr || need_density_eval)
                  {
                    forward_in.requested_properties = MaterialModel::MaterialProperties::uninitialized;
                    if (viscosity_controls != nullptr)
                      forward_in.requested_properties =
                        forward_in.requested_properties | MaterialModel::MaterialProperties::viscosity;
                    if (need_density_eval)
                      forward_in.requested_properties =
                        forward_in.requested_properties | MaterialModel::MaterialProperties::density;
                    this->get_material_model().evaluate(forward_in, forward_out);
                  }
                std::vector<std::vector<double>> viscosity_derivatives;
                if (viscosity_controls != nullptr)
                  {
                    viscosity_controls->viscosity_control_derivatives(forward_in,
                                                                      forward_out,
                                                                      viscosity_derivatives);
                    AssertThrow(viscosity_derivatives.size() == viscosity_control_gradient.size(),
                                ExcMessage("The material model returned the wrong number of "
                                           "scalar-viscosity derivatives."));
                    for (const std::vector<double> &derivative : viscosity_derivatives)
                      AssertThrow(derivative.size() == quadrature_formula.size(),
                                  ExcMessage("The material model returned a scalar-viscosity "
                                             "derivative with the wrong quadrature size."));

                    // The Stokes matrix is assembled after material averaging,
                    // whereas the control interface intentionally reports the
                    // derivative of the material model's *raw* viscosity. For
                    // a harmonic average this distinction is substantial:
                    //
                    //   eta_bar = (sum_q 1/eta_q / N_q)^(-1),
                    //   d eta_bar/dc = sum_q (eta_bar/eta_q)^2/N_q d eta_q/dc.
                    //
                    // Use the derivative of the quantity actually entering
                    // the Stokes operator. The dynamic-topography boundary
                    // operator is deliberately not changed: its forward
                    // postprocessor evaluates the raw material model, so its
                    // explicit control derivative must remain unaveraged.
                    const auto averaging_operation =
                      this->get_parameters().material_averaging;
                    if (averaging_operation != MaterialModel::MaterialAveraging::none)
                      {
                        const unsigned int n_q_points = quadrature_formula.size();
                        AssertThrow(forward_out.viscosities.size() == n_q_points,
                                    ExcMessage("The material model returned a viscosity vector "
                                               "with the wrong quadrature size."));

                        std::vector<double> averaging_weights(n_q_points);
                        if (averaging_operation ==
                            MaterialModel::MaterialAveraging::arithmetic_average)
                          std::fill(averaging_weights.begin(),
                                    averaging_weights.end(),
                                    1.0 / n_q_points);
                        else if (averaging_operation ==
                                 MaterialModel::MaterialAveraging::harmonic_average ||
                                 averaging_operation ==
                                 MaterialModel::MaterialAveraging::harmonic_average_only_viscosity)
                          {
                            double inverse_viscosity_sum = 0.0;
                            for (const double viscosity : forward_out.viscosities)
                              {
                                AssertThrow(viscosity > 0.0,
                                            ExcMessage("Harmonic viscosity averaging requires "
                                                       "strictly positive viscosities."));
                                inverse_viscosity_sum += 1.0 / viscosity;
                              }
                            const double averaged_viscosity =
                              n_q_points / inverse_viscosity_sum;
                            for (unsigned int q = 0; q < n_q_points; ++q)
                              {
                                const double viscosity_ratio =
                                  averaged_viscosity / forward_out.viscosities[q];
                                averaging_weights[q] = viscosity_ratio * viscosity_ratio /
                                                       n_q_points;
                              }
                          }
                        else if (averaging_operation ==
                                 MaterialModel::MaterialAveraging::geometric_average ||
                                 averaging_operation ==
                                 MaterialModel::MaterialAveraging::geometric_average_only_viscosity ||
                                 averaging_operation ==
                                 MaterialModel::MaterialAveraging::log_average)
                          {
                            double logarithmic_viscosity_sum = 0.0;
                            for (const double viscosity : forward_out.viscosities)
                              {
                                AssertThrow(viscosity > 0.0,
                                            ExcMessage("Geometric viscosity averaging requires "
                                                       "strictly positive viscosities."));
                                logarithmic_viscosity_sum += std::log(viscosity);
                              }
                            const double averaged_viscosity =
                              std::exp(logarithmic_viscosity_sum / n_q_points);
                            for (unsigned int q = 0; q < n_q_points; ++q)
                              averaging_weights[q] = averaged_viscosity /
                                                     forward_out.viscosities[q] /
                                                     n_q_points;
                          }
                        else
                          AssertThrow(false,
                                      ExcMessage("Scalar viscosity controls currently support "
                                                 "only none, arithmetic, harmonic, geometric, "
                                                 "or log material averaging. The selected "
                                                 "averaging operation is non-smooth or non-local."));

                        for (std::vector<double> &derivative : viscosity_derivatives)
                          {
                            double averaged_derivative = 0.0;
                            for (unsigned int q = 0; q < n_q_points; ++q)
                              averaged_derivative += averaging_weights[q] * derivative[q];
                            std::fill(derivative.begin(), derivative.end(), averaged_derivative);
                          }
                      }
                  }

                std::vector<double> local_forward_values(this->get_fe().dofs_per_cell);
                std::vector<double> local_adjoint_values(this->get_fe().dofs_per_cell);
                cell->get_dof_values(this->get_solution(),
                                     local_forward_values.begin(),
                                     local_forward_values.end());
                cell->get_dof_values(adjoint_solution_read,
                                     local_adjoint_values.begin(),
                                     local_adjoint_values.end());

                const unsigned int cell_index = cell->active_cell_index();
                if (has_density_control)
                  std::fill(local_density_covector.begin(), local_density_covector.end(), 0.0);

                for (unsigned int q = 0; q < quadrature_formula.size(); ++q)
                  {
                    const Tensor<1,dim> gravity =
                      this->get_gravity_model().gravity_vector(fe_values.quadrature_point(q));
                    const double JxW = fe_values.JxW(q);
                    SymmetricTensor<2, dim> forward_operator_strain;
                    SymmetricTensor<2, dim> adjoint_operator_strain;

                    // Reconstruct eps(u_h) and eps(z_h) from local DoF values.
                    // Restricting to Stokes components excludes temperature
                    // and composition basis functions in the mixed element.
                    for (unsigned int i = 0; i < this->get_fe().dofs_per_cell; ++i)
                      if (this->introspection().is_stokes_component(this->get_fe().system_to_component_index(i).first))
                        {
                          const SymmetricTensor<2, dim> epsilon_phi_u =
                            fe_values[this->introspection().extractors.velocities].symmetric_gradient(i, q);

                          forward_operator_strain += local_forward_values[i] * epsilon_phi_u;
                          adjoint_operator_strain += local_adjoint_values[i] * epsilon_phi_u;
                        }

                    // Accumulate the two contractions above as cell integrals.
                    // The negative density sign follows the buoyancy residual
                    // -rho g.v; the adjoint velocity is the test function v=z.
                    const double q_buoyancy_weight = -(gravity * adjoint_in.velocity[q]) * JxW;
                    cell_volumes(cell_index) += JxW;
                    density_volume(cell_index) += q_buoyancy_weight;
                    if (has_density_control && !averages_density)
                      for (unsigned int i = 0; i < this->get_fe().dofs_per_cell; ++i)
                        if (this->get_fe().system_to_component_index(i).first == density_control_component)
                          local_density_covector[i] += q_buoyancy_weight * fe_values.shape_value(i, q);
                    // Physical-property viscosity controls are additive
                    // viscosity increments. The incompressible Stokes
                    // assembler uses the full symmetric gradient term
                    // 2 eta eps(u):eps(v), so the derivative is with respect
                    // to eta itself and does not include an extra eta factor
                    // or a deviatoric projection.
                    viscosity_volume(cell_index) +=
                      (2.0 * (forward_operator_strain * adjoint_operator_strain))
                      * JxW;
                    if (viscosity_controls != nullptr)
                      for (unsigned int control = 0;
                           control < viscosity_control_gradient.size(); ++control)
                        viscosity_control_gradient[control] +=
                          2.0 * (forward_operator_strain * adjoint_operator_strain)
                          * viscosity_derivatives[control][q] * JxW;

                  }

                if (has_density_control)
                  {
                    if (averages_density)
                      {
                        const unsigned int n_q_points = quadrature_formula.size();
                        std::vector<double> rho_avg_weights(n_q_points, 0.0);
                        if (density_averaging_operation ==
                            MaterialModel::MaterialAveraging::arithmetic_average)
                          std::fill(rho_avg_weights.begin(), rho_avg_weights.end(),
                                    1.0 / n_q_points);
                        else if (density_averaging_operation ==
                                 MaterialModel::MaterialAveraging::harmonic_average)
                          {
                            double inv_rho_sum = 0.0;
                            for (const double rho : forward_out.densities)
                              {
                                AssertThrow(rho > 0.0,
                                            ExcMessage("Harmonic density averaging requires strictly positive densities."));
                                inv_rho_sum += 1.0 / rho;
                              }
                            const double rho_bar = n_q_points / inv_rho_sum;
                            for (unsigned int q = 0; q < n_q_points; ++q)
                              {
                                const double ratio = rho_bar / forward_out.densities[q];
                                rho_avg_weights[q] = ratio * ratio / n_q_points;
                              }
                          }
                        else if (density_averaging_operation ==
                                 MaterialModel::MaterialAveraging::geometric_average
                                 || density_averaging_operation ==
                                 MaterialModel::MaterialAveraging::log_average)
                          {
                            double log_rho_sum = 0.0;
                            for (const double rho : forward_out.densities)
                              {
                                AssertThrow(rho > 0.0,
                                            ExcMessage("Geometric density averaging requires strictly positive densities."));
                                log_rho_sum += std::log(rho);
                              }
                            const double rho_bar = std::exp(log_rho_sum / n_q_points);
                            for (unsigned int q = 0; q < n_q_points; ++q)
                              rho_avg_weights[q] = (rho_bar / forward_out.densities[q]) / n_q_points;
                          }
                        const double cell_buoyancy_integral = density_volume(cell_index);
                        for (unsigned int q = 0; q < n_q_points; ++q)
                          {
                            const double w_q = cell_buoyancy_integral * rho_avg_weights[q];
                            for (unsigned int i = 0; i < this->get_fe().dofs_per_cell; ++i)
                              if (this->get_fe().system_to_component_index(i).first == density_control_component)
                                local_density_covector[i] += w_q * fe_values.shape_value(i, q);
                          }
                      }

                    cell->get_dof_indices(cell_dof_indices);
                    cov_indices.clear();
                    cov_values.clear();
                    for (unsigned int i = 0; i < this->get_fe().dofs_per_cell; ++i)
                      if (local_density_covector[i] != 0.0)
                        {
                          cov_indices.push_back(cell_dof_indices[i] - density_control_block_first);
                          cov_values.push_back(local_density_covector[i]);
                        }
                    density_control_covector.add(cov_indices.size(),
                                                 cov_indices.data(),
                                                 cov_values.data());
                  }

              }

          // Store cell averages K_K=|K|^-1 integral_K K(x) dx. This choice
          // gives a mesh-independent piecewise-constant field while the output
          // postprocessor multiplies by |K| again when reporting integrated
          // parameter contributions.
          for (const auto &cell : this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                const unsigned int cell_index = cell->active_cell_index();
                AssertThrow(cell_volumes(cell_index) > std::numeric_limits<double>::min(),
                            ExcMessage("KernelCalculator encountered a locally owned cell with zero volume."));

                density_volume(cell_index) /= cell_volumes(cell_index);
                viscosity_volume(cell_index) /= cell_volumes(cell_index);
              }


          if (objective_index == 0)
            kernels.set_cell_volumes(cell_volumes);

          kernels.add_contribution({objective_name,
                                    "incompressible Stokes volume",
                                    PhysicalProperty::density
                                   },
                                   density_volume);
          kernels.add_contribution({objective_name,
                                    "incompressible Stokes volume",
                                    PhysicalProperty::viscosity
                                   },
                                   viscosity_volume);
          if (has_density_control)
            {
              density_control_covector.compress(VectorOperation::add);
              kernels.add_density_control_covector(objective_name,
                                                   density_control_covector);
            }
          if (viscosity_controls != nullptr)
            {
              for (double &value : viscosity_control_gradient)
                value = Utilities::MPI::sum(value, this->get_mpi_communicator());
              kernels.add_viscosity_control_gradient(objective_name,
                                                     "incompressible Stokes volume",
                                                     viscosity_control_gradient);
            }
        }

      return kernels;
    }

  }
}

namespace aspect
{
#define INSTANTIATE(dim) \
  template class Adjoint::KernelRepository<dim>; \
  template class Adjoint::KernelCalculator<dim>;

  ASPECT_INSTANTIATE(INSTANTIATE)

#undef INSTANTIATE
}
