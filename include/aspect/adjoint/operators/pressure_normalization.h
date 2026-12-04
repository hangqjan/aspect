/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_pressure_normalization_h
#define _aspect_adjoint_pressure_normalization_h

#include <aspect/simulator_access.h>
#include <string>

namespace aspect
{
  namespace Adjoint
  {
    /**
     * The native pressure normalization as a physical-state operation.
     *
     * For the actual surface/volume mean F and constant pressure vector n,
     * N(x)=x+n*(target-F^T*x). Thus N'(v)=v-n*(F^T*v) and
     * N'^T(q)=q-F*(n^T*q). Neither derivative projects a Stokes RHS onto
     * the range of its transpose. Physical-to-algebraic pressure scaling
     * and constraint pullback belong to the caller, after this operation.
     *
     * Inputs and outputs are owned-only full-system vectors in physical
     * coordinates. The native forward call uses a temporary ghosted view
     * and never replaces the simulator solution or its normalization offset.
     *
     * The admitted pressure space is continuous, non-melt, in a separate
     * velocity/pressure block layout, with no constrained pressure DoFs.
     * Velocity constraints are not applied here. This preserves the scope
     * of the validated instantaneous operator rather than treating a
     * condensed mean as a full-state functional on hanging/periodic pressure.
     *
     * Collective construction/actions. Recreate this object after changes
     * to the mesh, mapping, DoF distribution, constraints or normalization
     * configuration; its cached mean is a fixed-discretization snapshot.
     */
    template <int dim>
    class PressureNormalization : public SimulatorAccess<dim>
    {
      public:
        using Vector = LinearAlgebra::BlockVector;

        explicit PressureNormalization(Simulator<dim> &simulator);

        Vector forward(const Vector &physical_state) const;
        Vector jvp(const Vector &physical_direction) const;
        Vector vjp(const Vector &physical_seed) const;

        const Vector &mean_functional() const;
        const Vector &constant_pressure_mode() const;
        double target_pressure() const;

      private:
        void validate(const Vector &vector) const;

        Vector mean;
        Vector constant;
        std::string mode;
        double target;
    };
  }
}
#endif
