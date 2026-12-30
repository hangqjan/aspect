/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_objective_conservative_cbf_misfit_h
#define _aspect_adjoint_objective_conservative_cbf_misfit_h
#include <aspect/adjoint/objective/objective_functional.h>
#include <aspect/adjoint/operators/conservative_cbf_controls.h>
#include <deal.II/base/parsed_function.h>
namespace aspect
{
  namespace Adjoint
  {
    /** Positive-seed conservative CBF objective, gated independently of legacy
     * dynamic topography. Its density control is explicitly CG1; eta is P0. */
    template<int dim> class ConservativeCBFMisfit : public Objective::Interface<dim>,public Objective::InstantaneousInterface<dim>,public Objective::NativeConservativeInterface<dim>
    {
      public:
        ConservativeCBFMisfit();
        static void declare_parameters(ParameterHandler &prm);
        void parse_parameters(ParameterHandler &prm) override;
        double evaluate() const override;
        std::set<std::string> required_forward_postprocessors() const override;
        void assemble_adjoint_right_hand_side(LinearAlgebra::BlockVector &rhs) const override;
        void add_direct_kernel_contributions(const std::string &,KernelRepository<dim> &) const override {}
        Objective::NativeConservativeSeed<dim> native_conservative_seed() const override;
        void finalize_controls(const LinearAlgebra::BlockVector &positive_adjoint) const;
        const ConservativeCBFControlGradients &gradients() const;
        const Q1DensityControl<dim> &density_space() const;
      private:
        double integrate_boundary(bool bottom,LinearAlgebra::BlockVector *nodal_seed) const;
        std::vector<ConservativeCBFResult<dim>> direct_paths() const;
        Functions::ParsedFunction<dim> surface_target,cmb_target;
        struct Sample {Point<dim> position; double height;};
        std::array<std::vector<Sample>,2> observations;
        bool write_samples=false,write_patches=false;
        bool automatic_loss=false;
        double surface_weight=1,cmb_weight=0;
        mutable std::unique_ptr<ConservativeCBFControls<dim>> controls;
        mutable std::unique_ptr<ConservativeCBFControlGradients> last_gradients;
    };
  }
}
#endif
