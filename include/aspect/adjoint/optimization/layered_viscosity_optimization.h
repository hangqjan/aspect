/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.
*/

#ifndef _aspect_adjoint_optimization_layered_viscosity_optimization_h
#define _aspect_adjoint_optimization_layered_viscosity_optimization_h

#include <aspect/simulator_access.h>

#include <deal.II/base/parameter_handler.h>

#include <string>
#include <vector>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim> class Manager;

    /**
     * A small, deterministic optimizer for replicated log10 reference-
     * viscosity controls. It supports projected limited-memory BFGS in the
     * ordinary Euclidean control metric. An Armijo backtracking line search
     * selects the step along the L-BFGS direction; it is not a replacement
     * for the quasi-Newton update. Every trial is an independent
     * instantaneous forward--adjoint evaluation.
     */
    template <int dim>
    class LayeredViscosityOptimization : public SimulatorAccess<dim>
    {
      public:
        static void declare_parameters(ParameterHandler &prm);
        void parse_parameters(ParameterHandler &prm);
        bool enabled() const;
        bool joint_density_viscosity_enabled() const;
        void run(Manager<dim> &manager) const;
        void run_joint_density_viscosity(Manager<dim> &manager) const;

      private:
        bool optimization_enabled = false;
        bool joint_density_viscosity_optimization_enabled = false;
        std::string optimization_algorithm = "L-BFGS";
        unsigned int maximum_iterations = 1;
        double gradient_tolerance = 1e-8;
        double initial_step_length = 0.1;
        double backtracking_factor = 0.5;
        double armijo_constant = 1e-4;
        double lower_bound = 18.0;
        double upper_bound = 24.0;
        unsigned int maximum_backtracking_steps = 8;
        unsigned int lbfgs_history_size = 5;
        std::string optimization_state_file;
        bool resume_optimization_state = false;
        std::string joint_optimization_state_directory;
        bool resume_joint_optimization_state = false;

        /**
         * Optional deterministic regularization in the reduced scalar-control
         * space. A nonzero entry w_i penalizes the jump between controls i and
         * i+1 by 0.5*w_i*(q[i+1]-q[i])^2. A zero entry deliberately preserves
         * a physical discontinuity, for example at 100, 400, 520, or 660 km.
         */
        std::vector<double> adjacent_layer_smoothness_weights;

        /** Optional quadratic prior, 0.5*lambda*||q-q_prior||^2. */
        double prior_viscosity_weight = 0.0;
        std::vector<double> prior_log10_viscosities;
        double joint_density_rms_step = 5.0;
    };
  }
}

#endif
