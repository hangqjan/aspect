/*
  Copyright (C) 2011 - 2024 by the authors of the ASPECT code.

  This file is part of ASPECT.
*/

#ifndef _aspect_adjoint_objective_self_gravitating_geoid_objective_h
#define _aspect_adjoint_objective_self_gravitating_geoid_objective_h

#include <aspect/adjoint/objective/objective_functional.h>
#include <aspect/postprocess/self_gravitating_geoid_operator.h>

#include <memory>

namespace aspect
{
  namespace Adjoint
  {
    /**
     * Coupled self-gravitating geoid objective. It propagates spectral seeds
     * through CBF and volume-density transposes, and chains the boundary-mean
     * raw-density dependence of the 4-by-4 coefficient matrix.
     */
    template <int dim>
    class SelfGravitatingGeoidObjective : public Objective::Interface<dim>,
      public Objective::InstantaneousInterface<dim>
    {
      public:
        static void declare_parameters(ParameterHandler &prm);
        void parse_parameters(ParameterHandler &prm) override;
        double evaluate() const override;
        void begin_evaluation() const override;
        void end_evaluation() const override;
        void assemble_adjoint_right_hand_side(LinearAlgebra::BlockVector &right_hand_side) const override;
        bool requires_physical_stokes_adjoint() const override;
        std::set<std::string> required_forward_postprocessors() const override;
        void add_direct_kernel_contributions(const std::string &objective_name,
                                             KernelRepository<dim> &kernels) const override;

      private:
        struct ForwardEvaluation
        {
          Postprocess::SelfGravitatingGeoidOperatorInputs inputs;
          Postprocess::SelfGravitatingGeoidCoefficients forward_solution;
          double objective_value;
        };

        struct AdjointEvaluation
        {
          Postprocess::SelfGravitatingGeoidCoefficients coefficient_seed;
          Postprocess::SelfGravitatingGeoidTransposeCoefficients transpose_solution;
          bool requires_physical_stokes_adjoint;
        };

        Postprocess::SelfGravitatingGeoidOperatorInputs assemble_operator_inputs() const;
        Postprocess::SelfGravitatingGeoidCoefficients forward_coefficients(
          const Postprocess::SelfGravitatingGeoidOperatorInputs &inputs) const;
        Postprocess::SelfGravitatingGeoidCoefficients coefficient_seed(
          const Postprocess::SelfGravitatingGeoidCoefficients &forward_solution) const;
        double objective_value(const Postprocess::SelfGravitatingGeoidCoefficients &forward_solution) const;
        void write_forward_coefficient_components(
          const Postprocess::SelfGravitatingGeoidOperatorInputs &inputs,
          const Postprocess::SelfGravitatingGeoidCoefficients &forward_solution) const;
        const ForwardEvaluation &forward_evaluation() const;
        const AdjointEvaluation &adjoint_evaluation() const;
        bool has_traction_seed(const Postprocess::SelfGravitatingGeoidRHSSeeds &seeds) const;

        /** These objects are invalidated at the end of every workflow run. */
        mutable bool evaluation_active = false;
        mutable std::unique_ptr<ForwardEvaluation> cached_forward_evaluation;
        mutable std::unique_ptr<AdjointEvaluation> cached_adjoint_evaluation;

        unsigned int minimum_degree = 2;
        unsigned int maximum_degree = 2;
        std::array<Postprocess::SphericalHarmonicCoefficients, 4> observed_coefficients;
        std::vector<double> weights;
        /** Positive data scales used to form dimensionless residuals. */
        std::array<double, 4> field_normalization_scales = {{1.0, 1.0, 1.0, 1.0}};
        /** Relative preferences for surface/CMB topography and geoid fields. */
        std::array<double, 4> field_weights = {{1.0, 1.0, 1.0, 1.0}};
        double density_above = 0.0;
        double density_below = 9900.0;
        bool output_forward_coefficient_components = false;
        mutable unsigned int forward_output_index = 0;
    };
  }
}

#endif
