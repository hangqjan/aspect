/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef ASPECT_TEST_NATIVE_CBF_ADAPTER_H
#define ASPECT_TEST_NATIVE_CBF_ADAPTER_H
#include <aspect/adjoint/operators/conservative_cbf.h>
#include "native_cbf_mutation.h"
namespace aspect { namespace Adjoint {
template<int dim> class NativeCBFPrototype
{
 public:
  explicit NativeCBFPrototype(const Simulator<dim> &sim) : simulator(sim) {}
  ConservativeCBFResult<dim> apply(const LinearAlgebra::BlockVector &seed,
                                 Postprocess::DynamicTopographyBoundary boundary,
                                 bool omit_compressible=false) const
  {
    if (omit_compressible)
      return NativeCBFCompressibilityMutation<dim>(simulator).apply(seed,boundary,true);
    return ConservativeCBF<dim>(simulator).apply(seed,boundary);
  }
 private:
  const Simulator<dim> &simulator;
};
}}
#endif
