/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#include <aspect/adjoint/operators/stokes_coefficient_vjp.h>
#include <aspect/adjoint/operators/stokes_strain_pair.h>
#include <aspect/simulator/assemblers/stokes.h>

#include <cmath>
#include <set>

namespace aspect
{
  namespace Adjoint
  {
    namespace
    {
      void validate_options(const StokesAssemblyOptions &options)
      {
        AssertThrow(!options.equal_order_stabilization && !options.additional_stokes_rhs
                    && !options.prescribed_dilation && !options.elasticity,
                    ExcMessage("Stokes coefficient VJP does not support equal-order stabilization, "
                               "additional RHS, prescribed dilation or elasticity."));
      }

      void require_finite(const double value)
      {
        AssertThrow(std::isfinite(value), ExcMessage("Non-finite Stokes coefficient VJP sample or seed."));
      }

      template <int dim>
      class BaseDerivative : public StokesCoefficientDerivative<dim>
      {
        public:
          StokesCoefficientCapabilities capabilities() const override
          {
            return {StokesCoefficientEdge::implemented, StokesCoefficientEdge::independent,
                    StokesCoefficientEdge::independent
                   };
          }

          void add(const StokesCoefficientCellContext<dim> &context,
                   MaterialModelOutputAdjoints<dim> &material,
                   StokesReferenceSampleAdjoints &) const override
          {
            for (unsigned int q = 0; q < context.points.size(); ++q)
              {
                const auto &point = context.points[q];
                const auto &seed = context.cotangents[q];
                material.viscosities[q] += 2.0 * stokes_strain_pair(point.strain_rate, point.divergence,
                                                                    seed.strain_rate, seed.divergence, false) * point.JxW;
                material.densities[q] -= (point.gravity * seed.velocity) * point.JxW;
              }
          }
      };

      template <int dim>
      class CompressibleStrainDerivative : public StokesCoefficientDerivative<dim>
      {
        public:
          StokesCoefficientCapabilities capabilities() const override
          {
            return {StokesCoefficientEdge::implemented, StokesCoefficientEdge::independent,
                    StokesCoefficientEdge::independent
                   };
          }

          void add(const StokesCoefficientCellContext<dim> &context,
                   MaterialModelOutputAdjoints<dim> &material,
                   StokesReferenceSampleAdjoints &) const override
          {
            for (unsigned int q = 0; q < context.points.size(); ++q)
              material.viscosities[q] -= (2.0 / 3.0) * context.points[q].divergence
                                         * context.cotangents[q].divergence * context.points[q].JxW;
          }
      };

      template <int dim>
      class ImplicitReferenceDerivative : public StokesCoefficientDerivative<dim>
      {
        public:
          StokesCoefficientCapabilities capabilities() const override
          {
            return {StokesCoefficientEdge::independent, StokesCoefficientEdge::implemented,
                    StokesCoefficientEdge::independent
                   };
          }

          void add(const StokesCoefficientCellContext<dim> &context,
                   MaterialModelOutputAdjoints<dim> &,
                   StokesReferenceSampleAdjoints &reference) const override
          {
            for (unsigned int q = 0; q < context.points.size(); ++q)
              {
                const auto &point = context.points[q];
                // R_c = -s_p int ell_p (rho0,z/rho0) (g/|g|).u.
                // Keep reference density distinct from buoyancy density.
                const double seed = -context.pressure_scaling * context.cotangents[q].pressure
                                    * ((point.gravity / point.gravity.norm()) * point.velocity) * point.JxW;
                reference.depth_derivatives[q] += seed / point.reference_density;
                reference.densities[q] -= seed * (point.reference_density_depth_derivative / point.reference_density)
                                          / point.reference_density;
              }
          }
      };

      template <int dim>
      class ConservativeReferenceDerivative : public StokesCoefficientDerivative<dim>
      {
        public:
          StokesCoefficientCapabilities capabilities() const override
          {
            return {StokesCoefficientEdge::independent, StokesCoefficientEdge::implemented,
                    StokesCoefficientEdge::independent
                   };
          }

          void add(const StokesCoefficientCellContext<dim> &context,
                   MaterialModelOutputAdjoints<dim> &,
                   StokesReferenceSampleAdjoints &reference) const override
          {
            for (unsigned int q=0; q<context.points.size(); ++q)
              reference.densities[q] += context.pressure_scaling
                                        *(context.cotangents[q].pressure_gradient*context.points[q].velocity)
                                        *context.points[q].JxW;
            // This weak residual has no reference-depth-derivative edge.
          }
      };
    }

    template <int dim>
    void StokesCoefficientDerivativeRegistry<dim>::add(const std::type_index &type,
                                                       const StokesTermDescriptor &descriptor,
                                                       const Factory &factory)
    {
      AssertThrow(static_cast<bool>(factory), ExcMessage("Stokes coefficient derivative factory is empty."));
      // StokesTermRegistry validates type/ID/version before either map changes.
      descriptions.add(type, descriptor);
      factories.emplace(type, factory);
    }

    template <int dim>
    const StokesTermDescriptor &StokesCoefficientDerivativeRegistry<dim>::describe(
      const Assemblers::Interface<dim> &assembler) const
    {
      const auto *descriptor = descriptions.find(typeid(assembler));
      AssertThrow(descriptor != nullptr,
                  ExcMessage("No coefficient derivative for exact Stokes assembler type <"
                             + std::string(typeid(assembler).name()) + ">."));
      return *descriptor;
    }

    template <int dim>
    std::unique_ptr<StokesCoefficientDerivative<dim>>
    StokesCoefficientDerivativeRegistry<dim>::create(const Assemblers::Interface<dim> &assembler) const
    {
      describe(assembler);
      auto result = factories.at(typeid(assembler))(assembler);
      AssertThrow(result != nullptr, ExcMessage("Stokes coefficient derivative factory returned null."));
      return result;
    }

    template <int dim>
    StokesCoefficientDerivativeRegistry<dim> standard_stokes_coefficient_derivatives()
    {
      StokesCoefficientDerivativeRegistry<dim> registry;
      const auto names = standard_stokes_term_registry<dim>();
      registry.add(typeid(Assemblers::StokesIncompressibleTerms<dim>),
                   *names.find(typeid(Assemblers::StokesIncompressibleTerms<dim>)),
                   [](const Assemblers::Interface<dim> &)
      {
        return std::make_unique<BaseDerivative<dim>>();
      });
      registry.add(typeid(Assemblers::StokesCompressibleStrainRateViscosityTerm<dim>),
                   *names.find(typeid(Assemblers::StokesCompressibleStrainRateViscosityTerm<dim>)),
                   [](const Assemblers::Interface<dim> &)
      {
        return std::make_unique<CompressibleStrainDerivative<dim>>();
      });
      registry.add(typeid(Assemblers::StokesImplicitReferenceDensityCompressibilityTerm<dim>),
                   *names.find(typeid(Assemblers::StokesImplicitReferenceDensityCompressibilityTerm<dim>)),
                   [](const Assemblers::Interface<dim> &)
      {
        return std::make_unique<ImplicitReferenceDerivative<dim>>();
      });
      registry.add(typeid(Assemblers::StokesConservativeReferenceDensityTerm<dim>),
                   *names.find(typeid(Assemblers::StokesConservativeReferenceDensityTerm<dim>)),
                   [](const Assemblers::Interface<dim> &)
      {
        return std::make_unique<ConservativeReferenceDerivative<dim>>();
      });
      return registry;
    }

    template <int dim>
    StokesCoefficientPullback<dim>::StokesCoefficientPullback(
      const Assemblers::Manager<dim> &manager,
      const StokesAssemblyOptions &options,
      const StokesCoefficientDerivativeRegistry<dim> &registry)
      : inventory(inspect_stokes_terms(manager, options, standard_stokes_term_registry<dim>()))
    {
      validate_options(options);
      AssertThrow(manager.stokes_system_on_boundary_face.empty(),
                  ExcMessage("Boundary-face Stokes coefficient derivatives are not implemented."));
      std::set<std::type_index> types;
      std::set<std::string> ids;
      for (const auto &assembler : manager.stokes_system)
        {
          AssertThrow(assembler != nullptr, ExcMessage("Null Stokes residual assembler."));
          const std::type_index type(typeid(*assembler));
          bound_types.push_back(type);
          AssertThrow(types.insert(type).second, ExcMessage("Repeated Stokes residual assembler in coefficient VJP."));
          if (type == typeid(Assemblers::StokesPressureRHSCompatibilityModification<dim>))
            {
              has_global_compatibility = true;
              continue;
            }
          const auto &descriptor = registry.describe(*assembler);
          AssertThrow(descriptor.forward_list == StokesAssemblerList::cell
                      && descriptor.domain == StokesTermDomain::cell,
                      ExcMessage("Stokes coefficient adapter is not a cell residual contribution."));
          AssertThrow(ids.insert(descriptor.stable_id).second, ExcMessage("Repeated Stokes coefficient derivative ID."));
          auto derivative = registry.create(*assembler);
          const auto capabilities = derivative->capabilities();
          AssertThrow(capabilities.material_outputs != StokesCoefficientEdge::unsupported
                      && capabilities.reference_samples != StokesCoefficientEdge::unsupported
                      && capabilities.histories == StokesCoefficientEdge::independent,
                      ExcMessage("Incomplete Stokes coefficient derivative capabilities; histories must be independent."));
          differentiates_reference_samples |= capabilities.reference_samples == StokesCoefficientEdge::implemented;
          requires_pressure_gradient |= type == typeid(Assemblers::StokesConservativeReferenceDensityTerm<dim>);
          requires_reference_ratio |= capabilities.reference_samples == StokesCoefficientEdge::implemented
                                      && type != typeid(Assemblers::StokesConservativeReferenceDensityTerm<dim>);
          descriptors.push_back(descriptor);
          derivatives.push_back(std::move(derivative));
        }
      // No derivative factories are requested for numerical preconditioners.
    }

    template <int dim>
    const std::vector<StokesTermDescriptor> &StokesCoefficientPullback<dim>::contributions() const
    {
      return descriptors;
    }

    template <int dim>
    bool StokesCoefficientPullback<dim>::requires_global_compatibility_pullback() const
    {
      return has_global_compatibility;
    }

    template <int dim>
    void StokesCoefficientPullback<dim>::add(const Assemblers::Manager<dim> &manager,
                                             const StokesAssemblyOptions &current_options,
                                             const StokesCoefficientCellContext<dim> &context,
                                             MaterialModelOutputAdjoints<dim> &material,
                                             StokesReferenceSampleAdjoints &reference) const
    {
      AssertThrow(inventory.matches(manager), ExcMessage("Stale Stokes coefficient derivative binding; rebind after list changes/reset."));
      // Allocators can reuse an assembler's address after replacement. Check
      // exact types too, before any adapter may use its captured configuration.
      for (unsigned int i = 0; i < manager.stokes_system.size(); ++i)
        AssertThrow(manager.stokes_system[i] != nullptr
                    && std::type_index(typeid(*manager.stokes_system[i])) == bound_types[i],
                    ExcMessage("Stale Stokes coefficient binding: exact assembler type changed."));
      validate_options(current_options);
      AssertThrow(context.sampling == StokesCoefficientSampling::unaveraged,
                  ExcMessage("Stokes coefficient VJP requires unaveraged samples; averaging pullback is not implemented."));
      const unsigned int n = context.points.size();
      AssertThrow(context.cotangents.size() == n && material.viscosities.size() == n
                  && material.densities.size() == n && material.specific_heat.size() == n
                  && material.thermal_conductivities.size() == n && reference.densities.size() == n
                  && reference.depth_derivatives.size() == n,
                  ExcMessage("Stokes coefficient VJP quadrature/seed sizes do not match."));
      require_finite(context.pressure_scaling);
      AssertThrow(context.pressure_scaling > 0.0, ExcMessage("Stokes pressure scaling must be positive."));
      for (unsigned int q = 0; q < n; ++q)
        {
          const auto &point = context.points[q];
          const auto &seed = context.cotangents[q];
          require_finite(point.JxW);
          AssertThrow(point.JxW > 0.0, ExcMessage("Stokes coefficient VJP requires positive JxW."));
          require_finite(point.divergence);
          require_finite(seed.divergence);
          require_finite(seed.pressure);
          for (unsigned int i = 0; i < dim; ++i)
            {
              require_finite(point.velocity[i]);
              require_finite(point.gravity[i]);
              require_finite(seed.velocity[i]);
              if (requires_pressure_gradient)
                require_finite(seed.pressure_gradient[i]);
              for (unsigned int j = i; j < dim; ++j)
                {
                  require_finite(point.strain_rate[i][j]);
                  require_finite(seed.strain_rate[i][j]);
                }
            }
          if (differentiates_reference_samples)
            {
              require_finite(point.reference_density);
              AssertThrow(point.reference_density > 0.0, ExcMessage("Reference-density VJP requires positive reference density."));
              if (requires_reference_ratio)
                {
                  require_finite(point.reference_density_depth_derivative);
                  require_finite(point.gravity.norm());
                  AssertThrow(point.gravity.norm() > 0.0,
                              ExcMessage("Normalized reference-density VJP requires nonzero gravity."));
                }
            }
        }

      MaterialModelOutputAdjoints<dim> increments(n);
      StokesReferenceSampleAdjoints reference_increments(n);
      for (const auto &derivative : derivatives)
        {
          derivative->add(context, increments, reference_increments);
          AssertThrow(increments.viscosities.size() == n && increments.densities.size() == n
                      && increments.specific_heat.size() == n && increments.thermal_conductivities.size() == n
                      && reference_increments.densities.size() == n && reference_increments.depth_derivatives.size() == n,
                      ExcMessage("Stokes coefficient adapter changed output sizes."));
        }

      // Commit only complete finite results; a failing adapter cannot return a
      // partial derivative to the driver. Other material-output seeds survive.
      auto next_material = material;
      auto next_reference = reference;
      for (unsigned int q = 0; q < n; ++q)
        {
          next_material.viscosities[q] += increments.viscosities[q];
          next_material.densities[q] += increments.densities[q];
          next_material.specific_heat[q] += increments.specific_heat[q];
          next_material.thermal_conductivities[q] += increments.thermal_conductivities[q];
          next_reference.densities[q] += reference_increments.densities[q];
          next_reference.depth_derivatives[q] += reference_increments.depth_derivatives[q];
          require_finite(next_material.viscosities[q]);
          require_finite(next_material.densities[q]);
          require_finite(next_material.specific_heat[q]);
          require_finite(next_material.thermal_conductivities[q]);
          require_finite(next_reference.densities[q]);
          require_finite(next_reference.depth_derivatives[q]);
        }
      material = std::move(next_material);
      reference = std::move(next_reference);
    }

    template <int dim>
    void add_log_viscosity_pullback(const std::vector<double> &viscosities,
                                    const MaterialModelOutputAdjoints<dim> &material,
                                    std::vector<double> &log_viscosity)
    {
      AssertThrow(viscosities.size() == material.viscosities.size() && viscosities.size() == log_viscosity.size(),
                  ExcMessage("Log-viscosity pullback sizes do not match."));
      auto result = log_viscosity;
      for (unsigned int q = 0; q < viscosities.size(); ++q)
        {
          require_finite(viscosities[q]);
          require_finite(material.viscosities[q]);
          AssertThrow(viscosities[q] > 0.0, ExcMessage("Log-viscosity pullback requires positive viscosity."));
          result[q] += viscosities[q] * material.viscosities[q];
          require_finite(result[q]);
        }
      log_viscosity = std::move(result);
    }
  }
}

namespace aspect
{
#define INSTANTIATE(dim) \
  template class Adjoint::StokesCoefficientDerivativeRegistry<dim>; \
  template class Adjoint::StokesCoefficientPullback<dim>; \
  template Adjoint::StokesCoefficientDerivativeRegistry<dim> Adjoint::standard_stokes_coefficient_derivatives<dim>(); \
  template void Adjoint::add_log_viscosity_pullback(const std::vector<double> &, \
                                                    const Adjoint::MaterialModelOutputAdjoints<dim> &, std::vector<double> &);

  ASPECT_INSTANTIATE(INSTANTIATE)

#undef INSTANTIATE
}
