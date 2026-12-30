/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_automatic_loss_h
#define _aspect_adjoint_automatic_loss_h
#include <aspect/global.h>
#ifdef DEAL_II_TRILINOS_WITH_SACADO
#  include <deal.II/differentiation/ad.h>
#  include <Sacado_Fad_SFad.hpp>
#endif

namespace aspect::Adjoint::Objective
{
  template<typename Number>
  Number squared_loss(const Number &prediction, const double target,
                      const double scale, const double weight)
  {
    const Number residual=(prediction-target)/scale;
    return 0.5*weight*residual*residual;
  }

  inline void require_sacado()
  {
#ifndef DEAL_II_TRILINOS_WITH_SACADO
    AssertThrow(false,ExcMessage("Automatic objective derivatives require deal.II with Sacado."));
#endif
  }

  /** Differentiate the scalar loss before applying the observation transpose. */
  inline double loss_seed(const double prediction, const double target,
                          const double scale, const double weight, const bool automatic)
  {
    if (automatic)
      {
#ifdef DEAL_II_TRILINOS_WITH_SACADO
        using Active=Sacado::Fad::SFad<double,1>;
        return squared_loss(Active(1,0,prediction),target,scale,weight).dx(0);
#else
        require_sacado();
#endif
      }
    return weight*((prediction-target)/scale)/scale;
  }
}
#endif
