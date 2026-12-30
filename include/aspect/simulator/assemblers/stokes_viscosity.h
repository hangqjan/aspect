/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#ifndef _aspect_simulator_assemblers_stokes_viscosity_h
#define _aspect_simulator_assemblers_stokes_viscosity_h

#include <deal.II/base/symmetric_tensor.h>

namespace aspect
{
  namespace Assemblers
  {
    // Unweighted matrix entries. Return a materialized Number so that AD
    // expression templates cannot retain references to temporaries.
    template <typename Number, int dim>
    inline Number viscous_strain_entry(const Number &eta,
                                       const dealii::SymmetricTensor<2,dim> &test,
                                       const dealii::SymmetricTensor<2,dim> &trial)
    {
      return eta * 2.0 * (test * trial);
    }

    // The three-dimensional trace correction also applies to plane flow.
    template <typename Number>
    inline Number compressible_viscosity_entry(const Number &eta,
                                               const double test_divergence,
                                               const double trial_divergence)
    {
      return -(eta * 2.0 / 3.0 * (test_divergence * trial_divergence));
    }
  }
}

#endif
