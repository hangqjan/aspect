/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#ifndef _aspect_adjoint_operators_stokes_coefficient_vjp_h
#define _aspect_adjoint_operators_stokes_coefficient_vjp_h

#include <aspect/adjoint/operators/material_model_adjoint.h>
#include <aspect/adjoint/operators/stokes_residual_derivative.h>

#include <functional>
#include <limits>
#include <memory>

namespace aspect
{
  namespace Assemblers
  {
    template <int dim> class Interface;
  }

  namespace Adjoint
  {
    /** Missing derivative declarations are unsupported, never implicit zero. */
    enum class StokesCoefficientEdge
    {
      independent, implemented, unsupported
    };

    struct StokesCoefficientCapabilities
    {
      StokesCoefficientEdge material_outputs = StokesCoefficientEdge::unsupported;
      StokesCoefficientEdge reference_samples = StokesCoefficientEdge::unsupported;
      StokesCoefficientEdge histories = StokesCoefficientEdge::unsupported;
    };

    enum class StokesCoefficientSampling
    {
      unaveraged, averaged
    };

    /** Samples from one worker's actual forward linearization, at fixed state. */
    template <int dim>
    struct StokesCoefficientPoint
    {
      SymmetricTensor<2,dim> strain_rate;
      double divergence = 0.0;
      Tensor<1,dim> velocity;
      Tensor<1,dim> gravity;
      double JxW = std::numeric_limits<double>::quiet_NaN();
      double reference_density = std::numeric_limits<double>::quiet_NaN();
      double reference_density_depth_derivative = std::numeric_limits<double>::quiet_NaN();
    };

    /**
     * Arbitrary residual cotangent, not an objective seed. Pressure is the
     * algebraic pressure-row FE function ell_p, before row scaling s_p.
     */
    template <int dim>
    struct StokesResidualCotangent
    {
      SymmetricTensor<2,dim> strain_rate;
      double divergence = 0.0;
      Tensor<1,dim> velocity;
      double pressure = 0.0;
      /** Required only by conservative weak continuity. Missing samples fail closed. */
      Tensor<1,dim> pressure_gradient = []()
      {
        Tensor<1,dim> gradient;
        for (unsigned int d=0; d<dim; ++d)
          gradient[d] = std::numeric_limits<double>::quiet_NaN();
        return gradient;
      }();
    };

    /** Call-scoped immutable view. No simulator, material or FE cache is owned. */
    template <int dim>
    struct StokesCoefficientCellContext
    {
      const std::vector<StokesCoefficientPoint<dim>> &points;
      const std::vector<StokesResidualCotangent<dim>> &cotangents;
      const double pressure_scaling;
      const StokesCoefficientSampling sampling;
    };

    /**
     * Cotangents of the sampled reference density and its depth derivative.
     * These are not gradients of reference-profile parameters: the sampler's
     * derivative, initialization and control-space scatter remain separate.
     */
    struct StokesReferenceSampleAdjoints
    {
      explicit StokesReferenceSampleAdjoints(const unsigned int n_points = 0)
        : densities(n_points, 0.0), depth_derivatives(n_points, 0.0)
      {}

      std::vector<double> densities;
      std::vector<double> depth_derivatives;
    };

    /** One stateless residual-contribution adapter. All outputs are additive. */
    template <int dim>
    class StokesCoefficientDerivative
    {
      public:
        virtual ~StokesCoefficientDerivative() = default;
        virtual StokesCoefficientCapabilities capabilities() const = 0;

        /** Add ell^T R_y with JxW exactly once, holding FE state fixed. */
        virtual void add(const StokesCoefficientCellContext<dim> &context,
                         MaterialModelOutputAdjoints<dim> &material,
                         StokesReferenceSampleAdjoints &reference) const = 0;
    };

    /** Opt-in factories keyed by the exact forward assembler dynamic type. */
    template <int dim>
    class StokesCoefficientDerivativeRegistry
    {
      public:
        using Factory = std::function<std::unique_ptr<StokesCoefficientDerivative<dim>>(const Assemblers::Interface<dim> &)>;

        void add(const std::type_index &type,
                 const StokesTermDescriptor &descriptor,
                 const Factory &factory);

        const StokesTermDescriptor &describe(const Assemblers::Interface<dim> &assembler) const;
        std::unique_ptr<StokesCoefficientDerivative<dim>>
        create(const Assemblers::Interface<dim> &assembler) const;

      private:
        StokesTermRegistry descriptions;
        std::map<std::type_index, Factory> factories;
    };

    template <int dim>
    StokesCoefficientDerivativeRegistry<dim> standard_stokes_coefficient_derivatives();

    /**
     * Bind coefficient adapters to the actual lists. No assembler is owned or
     * executed here. The assembled state transpose, global maps and material
     * chain rule are supplied by their respective drivers, not by this class.
     * Preconditioners are excluded; the global compatibility helper is recorded.
     */
    template <int dim>
    class StokesCoefficientPullback
    {
      public:
        StokesCoefficientPullback(const Assemblers::Manager<dim> &manager,
                                  const StokesAssemblyOptions &options,
                                  const StokesCoefficientDerivativeRegistry<dim> &registry);

        const std::vector<StokesTermDescriptor> &contributions() const;
        bool requires_global_compatibility_pullback() const;

        /**
         * Validate binding, options and samples before touching caller outputs.
         * Outputs already contain quadrature weights, with no objective sign,
         * FE projection, volume normalization or material input chain rule.
         */
        void add(const Assemblers::Manager<dim> &manager,
                 const StokesAssemblyOptions &current_options,
                 const StokesCoefficientCellContext<dim> &context,
                 MaterialModelOutputAdjoints<dim> &material,
                 StokesReferenceSampleAdjoints &reference) const;

      private:
        StokesTermInventory inventory;
        std::vector<std::type_index> bound_types;
        std::vector<StokesTermDescriptor> descriptors;
        std::vector<std::unique_ptr<StokesCoefficientDerivative<dim>>> derivatives;
        bool has_global_compatibility = false;
        bool differentiates_reference_samples = false;
        bool requires_reference_ratio = false;
        bool requires_pressure_gradient = false;
    };

    /** Pointwise log-control pullback, before any FE/control-space projection. */
    template <int dim>
    void add_log_viscosity_pullback(const std::vector<double> &viscosities,
                                    const MaterialModelOutputAdjoints<dim> &material,
                                    std::vector<double> &log_viscosity);
  }
}

#endif
