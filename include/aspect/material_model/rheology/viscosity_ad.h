/*
  Copyright (C) 2026 by the ASPECT authors.
  Licensed under the GNU GPL version 2 or later.
*/
#ifndef _aspect_viscosity_ad_h
#define _aspect_viscosity_ad_h

#include <aspect/consistent_strain.h>
#include <deal.II/differentiation/ad.h>
#include <Sacado_Fad_SFad.hpp>

namespace aspect
{
  namespace MaterialModel
  {
    namespace ViscosityAD
    {
      template <int dim>
      constexpr unsigned int directions = 1 + dealii::SymmetricTensor<2,dim>::n_independent_components;

      template <int dim>
      using Fixed = Sacado::Fad::SFad<double,directions<dim>>;

      template <typename Number, int dim>
      Number invariant(const dealii::SymmetricTensor<2,dim> &strain, const unsigned int width = directions<dim>)
      {
        dealii::SymmetricTensor<2,dim,Number> active;
        for (unsigned int k=1; k<directions<dim>; ++k)
          active.access_raw_entry(k-1) = Number(width,k,strain.access_raw_entry(k-1));
        const auto dev = Utilities::Tensors::consistent_deviator(active);
        return -Utilities::Tensors::consistent_second_invariant_of_deviatoric_tensor(dev);
      }

      template <typename Number, int dim>
      void extract(const Number &eta, double &dp, dealii::SymmetricTensor<2,dim> &de)
      {
        dp = eta.size() ? eta.dx(0) : 0.0;
        for (unsigned int k=1; k<directions<dim>; ++k)
          {
            const auto ij = dealii::SymmetricTensor<2,dim>::unrolled_to_component_indices(k-1);
            // Newton's double contraction counts both off-diagonal entries.
            de[ij] = eta.size() ? eta.dx(k) * (ij[0]==ij[1] ? 1.0 : 0.5) : 0.0;
          }
      }
    }
  }
}

#endif
