/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.

  ASPECT is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2, or (at your option)
  any later version.
*/

#ifndef _aspect_adjoint_core_instantaneous_stokes_workflow_h
#define _aspect_adjoint_core_instantaneous_stokes_workflow_h

#include <aspect/adjoint/core/kernel_calculator.h>
#include <aspect/adjoint/objective/objective_functional.h>
#include <aspect/simulator_access.h>
#include <tuple>
#include <aspect/adjoint/core/simulator_state.h>
#include <aspect/adjoint/operators/conservative_cbf_controls.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>

namespace aspect
{
  template <int dim> class Simulator;

  namespace Adjoint
  {
    /** Owned outputs of the prepared conservative reverse stage. P0 and CG1
     * material covectors retain their existing control-space coordinates;
     * they are not inserted into a cell-only repository as a fake Q1 kernel. */
    struct PreparedConservativeAdjointResult
    {
      LinearAlgebra::BlockVector solution;
      LinearAlgebra::BlockVector algebraic_seed;
      ConservativeCBFControlGradients gradients;
      WeightedRepresentativeViscosityDuals representative;
      SerialStokesTransposeDiagnostics transpose;
      unsigned int accepted_snapshots=0;
      double representative_defect=0;
      double normalization_replay_error=0;
      double primal_before_true=0,primal_after_true=0;
      double primal_estimated=0,primal_tolerance=0;
    };

    /**
     * Production workflow for objectives of one Stokes state. It owns no
     * persistent result data: the facade supplies repositories that remain
     * valid after the workflow returns.
     *
     * @ingroup Adjoint
     */
    template <int dim>
    class InstantaneousStokesWorkflow : public SimulatorAccess<dim>
    {
      public:
        InstantaneousStokesWorkflow(Simulator<dim> &simulator,
                                    Objective::Manager<dim> &objective_manager,
                                    bool serial_native=false, bool frozen_material=false, double fixed_pressure_scaling=1.0);

        static void declare_parameters(ParameterHandler &prm);
        static std::tuple<bool,bool,double> parse_parameters(ParameterHandler &prm);

        /** Reverse an explicitly prepared accepted native shell state.
         * This stage performs N^T, E^T, scaling, the explicit bounded serial
         * transpose, material VJP and optional existing weighted representative
         * correction. It neither solves/reassembles forward nor evaluates an
         * objective. The normal run()/Objective::Manager admission and defaults
         * remain unchanged; callers supply physical seeds/direct covectors from
         * the existing operators. No parallel manager is created.
         *
         * Collective under the backend's serial-only admission. Requires an
         * armed-and-accepted capture of this simulator, current native caches
         * and the same fixed discretization/material snapshot. Output owns its
         * data but control-space numbering expires with mesh/DoF changes.
         */
        static PreparedConservativeAdjointResult evaluate_prepared_conservative_state(
          Simulator<dim> &simulator,
          const InstantaneousStokesStateCapture<dim> &capture,
          const LinearAlgebra::BlockVector &physical_seed,
          const std::vector<ConservativeCBFResult<dim>> &direct_paths,
          const bool use_weighted_representative);

        void
        run(std::vector<std::unique_ptr<ObjectiveResult>> &objective_results,
            std::vector<std::unique_ptr<AdjointState>> &adjoint_states,
            KernelRepository<dim> &kernels,
            std::map<std::string,std::shared_ptr<PreparedConservativeAdjointResult>> *native_results=nullptr,
            const bool forward_only = false);

      private:
        void run_native(std::vector<std::unique_ptr<ObjectiveResult>> &,
                        std::vector<std::unique_ptr<AdjointState>> &,KernelRepository<dim> &,
                        std::map<std::string,std::shared_ptr<PreparedConservativeAdjointResult>> &);
        void validate_setup() const;
        void prepare_required_forward_postprocessors();

        bool serial_native,frozen_material;
        double fixed_pressure_scaling;
        Simulator<dim> &simulator;
        Objective::Manager<dim> &objective_manager;
    };
  }
}

#endif
