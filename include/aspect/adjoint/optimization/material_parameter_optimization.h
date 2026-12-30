/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_optimization_material_parameter_optimization_h
#define _aspect_adjoint_optimization_material_parameter_optimization_h

#include <aspect/simulator_access.h>
#include <deal.II/base/parameter_handler.h>
#include <vector>

namespace aspect
{
  namespace Adjoint
  {
    template <int dim> class Manager;

    /** Opt-in serial material-parameter ROL driver. Uses the existing native
     * workflow and Lin-More/L-BFGS algorithm; no PDE or derivative assembly is
     * owned here. Every evaluation starts at the same simulator state, and
     * final output is recomputed at the final accepted parameters. */
    template <int dim>
    class MaterialParameterOptimization : public SimulatorAccess<dim>
    {
      public:
        static void declare_parameters(ParameterHandler &prm);
        void parse_parameters(ParameterHandler &prm);
        bool enabled() const;
        std::vector<std::string> rheology_controls;
        std::string newton_transpose_solver = "dense";
        void run(Manager<dim> &manager) const;
        /** Zero-centered quadratic prior in the VP optimization coordinates. */
        double vp_control_penalty = 0.;
      private:
        std::string mode = "disabled";
        std::vector<double> initial, lower, upper;
        unsigned int maximum_iterations = 50, history_size = 5;
        double gradient_tolerance = 1e-10, step_tolerance = 1e-14, initial_radius = 0.1;
    };
  }
}
#endif
