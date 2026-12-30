/*
  Copyright (C) 2011 - 2024 by the authors of the ASPECT code.

  This file is part of ASPECT.
*/

#ifndef _aspect_adjoint_objective_self_gravitating_geoid_objective_h
#define _aspect_adjoint_objective_self_gravitating_geoid_objective_h

#include <aspect/adjoint/objective/graph_objective.h>
#include <aspect/postprocess/self_gravitating_geoid_operator.h>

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
        std::set<std::string> required_forward_postprocessors() const override;

      private:
        using Base = Objective::GraphObjective<dim>;
        using Graph = typename Base::Graph;
        using Result = typename Base::Result;
        using Scalar = typename Base::Scalar;
        Scalar build(Graph &, bool evaluating) const override;
        Scalar observation(Graph &, bool evaluating, Objective::NativeConservativeSeed<dim> *) const;
        Postprocess::SelfGravitatingGeoidOperatorInputs inputs() const;
        using Inputs = Postprocess::SelfGravitatingGeoidOperatorInputs;
        void collect(const Inputs &forward, const Inputs &dual, Result &out) const;
        bool automatic = false;
        bool include_potential_feedback = true;

        unsigned int minimum_degree = 2;
        unsigned int maximum_degree = 2;
        std::array<Postprocess::SphericalHarmonicCoefficients, 4> observed_coefficients;
        std::array<std::vector<double>,4> weights;
        bool write_coefficients = false;
        double density_above = 0.0;
        double density_below = 9900.0;
    };
  }
}

#endif
