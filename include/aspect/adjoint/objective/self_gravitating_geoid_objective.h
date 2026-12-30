/*
  Copyright (C) 2011 - 2024 by the authors of the ASPECT code.

  This file is part of ASPECT.
*/

#ifndef _aspect_adjoint_objective_self_gravitating_geoid_objective_h
#define _aspect_adjoint_objective_self_gravitating_geoid_objective_h

#include <aspect/adjoint/objective/graph_objective.h>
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
    class SelfGravitatingGeoidObjective : public Objective::GraphObjective<dim>,
      public Objective::NativeConservativeInterface<dim>
    {
      public:
        Objective::NativeConservativeSeed<dim> native_conservative_seed() const override;
        static void declare_parameters(ParameterHandler &prm);
        void parse_parameters(ParameterHandler &prm) override;
        void begin_evaluation() const override;
        void end_evaluation() const override;
        std::set<std::string> required_forward_postprocessors() const override;

      private:
        using Base = Objective::GraphObjective<dim>;
        using Graph = typename Base::Graph;
        using Result = typename Base::Result;
        using Scalar = typename Base::Scalar;
        using Inputs = Postprocess::SelfGravitatingGeoidOperatorInputs;

        struct ForwardEvaluation
        {
          Inputs inputs;
          Postprocess::SelfGravitatingGeoidCoefficients forward_solution;
        };

        Scalar build(Graph &, bool evaluating) const override;
        Scalar observation(Graph &, bool evaluating, Objective::NativeConservativeSeed<dim> *) const;
        Inputs assemble_operator_inputs() const;
        void write_forward_coefficient_components(
          const Inputs &inputs,
          const Postprocess::SelfGravitatingGeoidCoefficients &forward_solution) const;
        const ForwardEvaluation &forward_evaluation() const;
        void collect(const Inputs &forward, const Inputs &dual, Result &out) const;

        bool automatic = false;
        bool include_potential_feedback = true;

        /** These objects are invalidated at the end of every workflow run. */
        mutable bool evaluation_active = false;
        mutable std::unique_ptr<ForwardEvaluation> cached_forward_evaluation;

        unsigned int minimum_degree = 2;
        unsigned int maximum_degree = 2;
        std::array<Postprocess::SphericalHarmonicCoefficients, 4> observed_coefficients;
        std::array<std::vector<double>, 4> weights;
        /** Positive data scales used to form dimensionless residuals. */
        std::array<double, 4> field_normalization_scales = {{1.0, 1.0, 1.0, 1.0}};
        /** Relative preferences for surface/CMB topography and geoid fields. */
        std::array<double, 4> field_weights = {{1.0, 1.0, 1.0, 1.0}};
        bool write_coefficients = false;
        double density_above = 0.0;
        double density_below = 9900.0;
        bool output_forward_coefficient_components = false;
        mutable unsigned int forward_output_index = 0;
    };
  }
}

#endif
