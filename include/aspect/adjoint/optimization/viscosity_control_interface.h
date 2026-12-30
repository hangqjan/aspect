/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.
*/

#ifndef _aspect_adjoint_optimization_viscosity_control_interface_h
#define _aspect_adjoint_optimization_viscosity_control_interface_h

#include <aspect/material_model/interface.h>

#include <string>
#include <vector>

namespace aspect
{
  namespace Adjoint
  {
    /**
     * Capability implemented by material models whose viscosity is controlled
     * by a finite, replicated vector of scalar parameters.  The interface is
     * deliberately independent of a particular parameterization: callers ask
     * the material model for the derivative of its *actual, bounded* viscosity
     * at the material quadrature points.
     *
     * A model must return a zero derivative wherever a hard viscosity bound is
     * active. Production inversions normally reject clipped controls instead
     * of accepting that non-smooth derivative.
     */
    template <int dim>
    class ViscosityControlInterface
    {
      public:
        virtual ~ViscosityControlInterface() = default;

        virtual unsigned int n_viscosity_controls() const = 0;

        virtual std::vector<std::string> viscosity_control_names() const = 0;

        virtual std::vector<double> viscosity_controls() const = 0;

        virtual void set_viscosity_controls(const std::vector<double> &controls) = 0;

        /**
         * Fill derivatives[control][quadrature_point] with d eta / d control.
         * @p out must be the result of evaluating this material model with
         * exactly @p in, at the current controls.
         */
        virtual void
        viscosity_control_derivatives(
          const MaterialModel::MaterialModelInputs<dim> &in,
          const MaterialModel::MaterialModelOutputs<dim> &out,
          std::vector<std::vector<double>> &derivatives) const = 0;

        /** Return how many points used a non-differentiable hard viscosity cap. */
        virtual unsigned int clipped_viscosity_control_points() const = 0;
    };
  }
}

#endif
