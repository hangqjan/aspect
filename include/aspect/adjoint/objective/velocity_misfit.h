/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_objective_velocity_misfit_h
#define _aspect_adjoint_objective_velocity_misfit_h
#include <aspect/adjoint/objective/objective_functional.h>
#include <deal.II/base/parsed_function.h>
namespace aspect
{
  namespace Adjoint
  {
    /** Frozen, instantaneous velocity-only functional in Cartesian coordinates.
     * Its RHS is the positive derivative J_u. Admission to a transpose workflow
     * is separate from objective evaluation. */
    template <int dim>
    class VelocityMisfit : public Objective::Interface<dim>,public Objective::InstantaneousInterface<dim>
    {
      public:
        VelocityMisfit();
        static void declare_parameters(ParameterHandler &prm);
        void parse_parameters(ParameterHandler &prm) override;
        double evaluate() const override;
        void assemble_adjoint_right_hand_side(LinearAlgebra::BlockVector &rhs) const override;
        void add_direct_kernel_contributions(const std::string &,KernelRepository<dim> &) const override {}
      private:
        double integrate(LinearAlgebra::BlockVector *rhs) const;
        Functions::ParsedFunction<dim> target;
        std::vector<std::pair<Point<dim>,Tensor<1,dim>>> observations;
        double weight=1;
        bool linear=false;
        bool top_only=false;
    };
  }
}
#endif
