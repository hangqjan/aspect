/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/stokes_gauged_diagnostic.h>
#include <deal.II/lac/full_matrix.h>
#include <cmath>

namespace aspect
{
  namespace Adjoint
  {
    GaugedStokesDiagnosticResult solve_gauged_stokes_transpose_diagnostic(
      const AssembledStokesLinearization &view,
      const LinearAlgebra::BlockVector &seed,
      const LinearAlgebra::BlockVector &mean)
    {
      const auto nv=view.matrix.block(0,0).m(), np=view.matrix.block(1,1).m();
      AssertThrow(view.partitioning.size()==2 && nv+np<=1000
                  && view.partitioning[0].n_elements()==nv && view.partitioning[1].n_elements()==np,
                  ExcMessage("Gauged Stokes diagnostic is serial and limited to 1000 Stokes DoFs."));
      AssertThrow(seed.n_blocks()>=2 && mean.n_blocks()>=2
                  && seed.block(0).size()==nv && seed.block(1).size()==np
                  && mean.block(0).size()==nv && mean.block(1).size()==np,
                  ExcMessage("Gauged Stokes diagnostic seed/gauge block sizes differ."));
      GaugedStokesDiagnosticResult result;
      for (types::global_dof_index i=0; i<nv+np; ++i)
        {
          AssertThrow(!view.constraints.is_constrained(i) || view.constraints.get_inhomogeneity(i)==0,
                      ExcMessage("Gauged diagnostic requires homogeneous constraints."));
          if (!view.constraints.is_constrained(i)) result.free_indices.push_back(i);
        }
      const unsigned int n=result.free_indices.size();
      FullMatrix<double> K(n,n),border(n+1,n+1);
      Vector<double> p(n),F(n),j(n),test(n),rhs(n+1),solution(n+1),residual(n+1);
      for (unsigned int i=0; i<n; ++i)
        {
          const auto gi=result.free_indices[i];
          const unsigned int b=gi<nv ? 0 : 1;
          const auto row=gi-(b ? nv : 0);
          p[i]=b;
          F[i]=mean.block(b)[row];
          j[i]=seed.block(b)[row];
          AssertThrow(std::isfinite(F[i]) && std::isfinite(j[i]),ExcMessage("Nonfinite diagnostic seed/gauge."));
          for (unsigned int k=0; k<n; ++k)
            {
              const auto gk=result.free_indices[k];
              const unsigned int c=gk<nv ? 0 : 1;
              K(i,k)=view.matrix.block(b,c).el(row,gk-(c ? nv : 0));
            }
        }
      AssertThrow(std::abs(F*p-1)<1e-11,ExcMessage("Pressure diagnostic mean must satisfy F^T n_p=1."));
      K.vmult(test,p);
      AssertThrow(test.l2_norm()<1e-11*std::max(1.0,K.frobenius_norm()),ExcMessage("Constant pressure is not an actual right null mode."));
      K.Tvmult(test,p);
      AssertThrow(test.l2_norm()<1e-11*std::max(1.0,K.frobenius_norm()),ExcMessage("Constant pressure is not an actual left null mode; normalized completion is unsupported here."));
      p/=p.l2_norm();
      for (unsigned int i=0; i<n; ++i)
        {
          rhs[i]=j[i];
          border(i,n)=F[i];
          border(n,i)=p[i];
          for (unsigned int k=0; k<n; ++k) border(i,k)=K(k,i);
        }
      auto inverse=border;
      inverse.gauss_jordan();
      inverse.vmult(solution,rhs);
      border.vmult(residual,solution);
      residual-=rhs;
      result.relative_augmented_residual=residual.l2_norm()/std::max(1.0,rhs.l2_norm());
      AssertThrow(std::isfinite(result.relative_augmented_residual) && result.relative_augmented_residual<1e-8,
                  ExcMessage("Gauged transpose diagnostic true residual failed."));
      result.free_values.reinit(n);
      for (unsigned int i=0; i<n; ++i) result.free_values[i]=solution[i];
      result.gauge_multiplier=solution[n];
      return result;
    }
  }
}
