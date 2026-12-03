/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#ifndef _aspect_adjoint_operators_stokes_strain_pair_h
#define _aspect_adjoint_operators_stokes_strain_pair_h

#include <deal.II/base/symmetric_tensor.h>

namespace aspect
{
  namespace Adjoint
  {
    /**
     * Strain contraction used by isotropic Stokes momentum residuals, without
     * the factor 2 eta. The compressible policy uses the three-dimensional
     * constitutive law also for two-dimensional plane motion. In particular,
     * double-contracting two trace-subtracted 2D tensors is not equivalent.
     *
     * This pure helper does not select a formulation or evaluate materials.
     */
    template <int dim>
    double stokes_strain_pair(const dealii::SymmetricTensor<2,dim> &first,
                              const double first_divergence,
                              const dealii::SymmetricTensor<2,dim> &second,
                              const double second_divergence,
                              const bool compressible_stress)
    {
      return first * second
             - (compressible_stress ? first_divergence * second_divergence / 3.0 : 0.0);
    }
  }
}

#endif
