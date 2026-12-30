/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_reference_profile_visco_plastic_h
#define _aspect_reference_profile_visco_plastic_h

#include <aspect/material_model/visco_plastic.h>

namespace aspect
{
  namespace MaterialModel
  {
    /** Use the prescribed reference profile for mass conservation and
     * compressible stress. The one-phase-per-composition VP equation of
     * state provides pressure-independent buoyancy at fixed T and composition. */
    template <int dim>
    class ReferenceProfileViscoPlastic final : public ViscoPlastic<dim>
    {
      public:
        static void declare_parameters(ParameterHandler &) {} // Shared Visco Plastic section.
        bool is_compressible() const override { return true; }
        void parse_parameters(ParameterHandler &prm) override
        {
          AssertThrow(this->get_parameters().use_conservative_reference_density_discretization,
                      ExcMessage("Reference profile visco plastic requires conservative weak form."));
          ViscoPlastic<dim>::parse_parameters(prm);
        }
    };
  }
}
#endif
