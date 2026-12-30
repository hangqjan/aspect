/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#ifndef _aspect_consistent_strain_h
#define _aspect_consistent_strain_h

#include <deal.II/base/symmetric_tensor.h>

namespace aspect
{
  namespace Utilities
  {
    namespace Tensors
    {
      template <int dim, typename Number>
      dealii::SymmetricTensor<2,dim,Number> consistent_deviator(const dealii::SymmetricTensor<2,dim,Number> &input)
      {
        dealii::SymmetricTensor<2,dim,Number> output = input;

        const Number volumetric_value = trace(input) / 3.;
        for (unsigned int d = 0; d < dim; ++d)
          output[d][d] -= volumetric_value;

        return output;
      }



      template <int dim, typename Number>
      Number consistent_second_invariant_of_deviatoric_tensor(const dealii::SymmetricTensor<2,dim,Number> &t)
      {
        if (dim == 2)
          // Under plane strain assumption, t is not a 2D tensor, but a "slice" of
          // a 3D tensor. Therefore, t[2][2] is generally not zero, but equals to
          // -(t[0][0] + t[1][1]).
          return -( t[0][0] * t[0][0] + t[1][1] * t[1][1]
                    + (t[0][0] + t[1][1]) * (t[0][0] + t[1][1])
                    + t[0][1] * t[0][1] * 2.0
                  ) * 0.5;
        else
          return second_invariant(t);
      }
    }
  }
}

#endif
