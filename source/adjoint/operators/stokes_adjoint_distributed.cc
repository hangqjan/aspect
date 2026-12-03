/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/adjoint/operators/boundary_conditions.h>
#include <aspect/adjoint/operators/stokes_coefficient_vjp.h>
#include <aspect/simulator/assemblers/stokes.h>
#include <aspect/simulator.h>
#include <aspect/simulator/solver/stokes_block.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_gmres.h>
#include <cmath>

namespace aspect
{
  namespace Adjoint
  {
    namespace
    {
      double scalar(const LinearAlgebra::Vector &v,const MPI_Comm comm)
      {
        return dealii::Utilities::MPI::sum(v.locally_owned_elements().is_element(0) ? v[0] : 0.0,comm);
      }

      void put_scalar(LinearAlgebra::Vector &v,const double value)
      {
        // Call set on every rank, including zero-owned scalar partitions.
        // Owner-only VectorReference assignment can implicitly flush an Add
        // phase on only one rank and mismatch subsequent MPI collectives.
        const types::global_dof_index index=0;
        v.set(v.locally_owned_elements().is_element(0) ? 1 : 0,&index,&value);
        v.compress(VectorOperation::insert);
      }

      /** [[K^T,F],[Z^T,0]]. Z is the verified normalized pressure left mode. */
      class AugmentedTranspose
      {
        public:
          AugmentedTranspose(const LinearAlgebra::BlockSparseMatrix &K,
                             const LinearAlgebra::Vector &F,const LinearAlgebra::Vector &Z,const MPI_Comm comm)
            :K(K),F(F),Z(Z),comm(comm) {}
          void vmult(LinearAlgebra::BlockVector &dst,const LinearAlgebra::BlockVector &src) const
          {
            K.block(0,0).Tvmult(dst.block(0),src.block(0));
            K.block(1,0).Tvmult_add(dst.block(0),src.block(1));
            K.block(0,1).Tvmult(dst.block(1),src.block(0));
            K.block(1,1).Tvmult_add(dst.block(1),src.block(1));
            dst.block(1).add(scalar(src.block(2),comm),F);
            put_scalar(dst.block(2),Z*src.block(1));
          }
        private:
          const LinearAlgebra::BlockSparseMatrix &K;
          const LinearAlgebra::Vector &F,&Z;
          const MPI_Comm comm;
      };

      /** Flexible lower triangular approximation using actual A AMG and
       * primal viscosity-weighted pressure mass. The scalar border is solved
       * explicitly; no projection of the physical operator or RHS occurs. */
      class AugmentedPreconditioner
      {
        public:
          AugmentedPreconditioner(const LinearAlgebra::BlockSparseMatrix &K,
                                  const LinearAlgebra::SparseMatrix &M,
                                  const LinearAlgebra::PreconditionAMG &amg,
                                  const LinearAlgebra::PreconditionBase &mp,
                                  const LinearAlgebra::Vector &F,const LinearAlgebra::Vector &Z,const MPI_Comm comm)
            :K(K),M(M),amg(amg),mp(mp),Z(Z),comm(comm),inverse_F(F),temporary(F)
          {
            inverse_mass(inverse_F,F);
            denominator=Z*inverse_F;
            AssertThrow(std::isfinite(denominator) && std::abs(denominator)>1e-30,
                        ExcMessage("M2b pressure-mass/gauge border is singular."));
          }
          void vmult(LinearAlgebra::BlockVector &dst,const LinearAlgebra::BlockVector &src) const
          {
            dst.block(0)=0;
            const double norm=src.block(0).l2_norm();
            if (norm>1e-50)
              {
                SolverControl control(2000,.01*norm);
                SolverCG<LinearAlgebra::Vector> cg(control);
                cg.solve(K.block(0,0),dst.block(0),src.block(0),amg);
              }
            K.block(0,1).Tvmult(temporary,dst.block(0));
            temporary.sadd(-1,1,src.block(1));
            inverse_mass(dst.block(1),temporary);
            const double nu=(scalar(src.block(2),comm)+Z*dst.block(1))/denominator;
            dst.block(1)*=-1;
            dst.block(1).add(nu,inverse_F);
            put_scalar(dst.block(2),nu);
          }
        private:
          void inverse_mass(LinearAlgebra::Vector &dst,const LinearAlgebra::Vector &src) const
          {
            const double norm=src.l2_norm();
            dst=0;
            if (norm>1e-50)
              {
                SolverControl control(1000,.01*norm);
                SolverCG<LinearAlgebra::Vector> cg(control);
                cg.solve(M,dst,src,mp);
              }
          }
          const LinearAlgebra::BlockSparseMatrix &K;
          const LinearAlgebra::SparseMatrix &M;
          const LinearAlgebra::PreconditionAMG &amg;
          const LinearAlgebra::PreconditionBase &mp;
          const LinearAlgebra::Vector &Z;
          const MPI_Comm comm;
          LinearAlgebra::Vector inverse_F;
          mutable LinearAlgebra::Vector temporary;
          double denominator;
      };
    }

    template <int dim>
    DistributedStokesTransposeDiagnostics StokesAdjointSolver<dim>::solve_conservative_transpose(
      const LinearAlgebra::BlockVector &seed,const LinearAlgebra::BlockVector &mean,
      LinearAlgebra::BlockVector &adjoint,const double tolerance,const unsigned int maximum_iterations) const
    {
      AssertThrow(simulator.parameters.use_conservative_reference_density_discretization
                  && simulator.Amg_preconditioner && simulator.Mp_preconditioner
                  && !simulator.rebuild_stokes_matrix && !simulator.rebuild_stokes_preconditioner,
                  ExcMessage("M2b requires a current conservative primal matrix and initialized AMG/mass preconditioners."));
      const StokesCoefficientPullback<dim> capabilities(*simulator.assemblers, {},standard_stokes_coefficient_derivatives<dim>());
      unsigned int conservative_terms=0,base_terms=0,normalized_terms=0;
      for (const auto &term : simulator.assemblers->stokes_system)
        {
          conservative_terms+=typeid(*term)==typeid(Assemblers::StokesConservativeReferenceDensityTerm<dim>);
          base_terms+=typeid(*term)==typeid(Assemblers::StokesIncompressibleTerms<dim>);
          normalized_terms+=typeid(*term)==typeid(Assemblers::StokesImplicitReferenceDensityCompressibilityTerm<dim>);
        }
      AssertThrow(conservative_terms==1 && base_terms==1 && normalized_terms==0,
                  ExcMessage("M2b requires exactly one native base and conservative continuity assembler."));
      const auto view=assembled_linearization();
      const auto comm=this->get_mpi_communicator();
      bool valid=std::isfinite(tolerance) && tolerance>0 && maximum_iterations>0
                 && seed.n_blocks()>=2 && mean.n_blocks()>=2
                 && &adjoint!=&simulator.solution && &adjoint!=&simulator.system_rhs
                 && &adjoint!=&simulator.current_linearization_point && &adjoint!=&simulator.pressure_shape_function_integrals;
      if (valid)
        for (unsigned int b=0; b<2; ++b)
          {
            const bool matching=seed.block(b).locally_owned_elements()==view.partitioning[b]
                                && mean.block(b).locally_owned_elements()==view.partitioning[b];
            valid &= matching;
            if (matching)
              for (const auto i : view.partitioning[b])valid &= std::isfinite(seed.block(b)[i]) && std::isfinite(mean.block(b)[i]);
          }
      for (unsigned int b=2; b<seed.n_blocks(); ++b)
        for (const auto i : seed.block(b).locally_owned_elements())valid &= seed.block(b)[i]==0;
      for (unsigned int b=2; b<mean.n_blocks(); ++b)
        for (const auto i : mean.block(b).locally_owned_elements())valid &= mean.block(b)[i]==0;
      AssertThrow(dealii::Utilities::MPI::min(static_cast<unsigned int>(valid),comm)==1,
                  ExcMessage("M2b requires finite matching algebraic seed/gauge partitions and positive tolerance."));
      AssertThrow(mean.block(0).l2_norm()==0,ExcMessage("M2b pressure mean must have zero velocity component."));
      auto partition=view.partitioning;
      IndexSet one(1);
      if (dealii::Utilities::MPI::this_mpi_process(comm)==0)one.add_index(0);
      partition.push_back(one);
      LinearAlgebra::BlockVector rhs(partition,comm),x(partition,comm),residual(partition,comm);
      rhs=0;
      x=0;
      rhs.block(0)=seed.block(0);
      rhs.block(1)=seed.block(1);
      LinearAlgebra::BlockVector constant(view.partitioning,comm),check(view.partitioning,comm);
      constant=0;
      const auto nv=view.matrix.block(0,0).m();
      bool homogeneous=true;
      for (unsigned int b=0; b<2; ++b)
        for (const auto i : view.partitioning[b])
          {
            const auto gi=(b ? nv : 0)+i;
            if (view.constraints.is_constrained(gi))
              {
                homogeneous &= view.constraints.get_inhomogeneity(gi)==0 && rhs.block(b)[i]==0 && mean.block(b)[i]==0;
                rhs.block(b)[i]=0;
              }
            else if (b==1)constant.block(1)[i]=1;
          }
      AssertThrow(dealii::Utilities::MPI::min(static_cast<unsigned int>(homogeneous),comm)==1,
                  ExcMessage("M2b requires homogeneous Stokes constraints and already-condensed seed/gauge slots."));
      constant.compress(VectorOperation::insert);
      rhs.compress(VectorOperation::insert);
      AssertThrow(std::abs(mean.block(1)*constant.block(1)-1)<1e-10,ExcMessage("M2b mean must satisfy F^T n_p=1."));
      aspect::internal::StokesBlock K(view.matrix);
      double matrix_norm=0;
      for (unsigned int b=0; b<2; ++b)for (unsigned int c=0; c<2; ++c)matrix_norm+=std::pow(view.matrix.block(b,c).frobenius_norm(),2);
      matrix_norm=std::sqrt(matrix_norm);
      AssertThrow(std::isfinite(matrix_norm) && matrix_norm>0,ExcMessage("M2b requires a finite nonzero actual Stokes matrix."));
      K.vmult(check,constant);
      AssertThrow(check.l2_norm()<1e-10*std::max(1.0,matrix_norm),ExcMessage("M2b actual right pressure mode check failed."));
      K.Tvmult(check,constant);
      AssertThrow(check.l2_norm()<1e-10*std::max(1.0,matrix_norm),ExcMessage("M2b actual left pressure mode check failed."));
      constant/=constant.l2_norm();
      AugmentedTranspose op(view.matrix,mean.block(1),constant.block(1),comm);
      AugmentedPreconditioner preconditioner(view.matrix,simulator.system_preconditioner_matrix.block(1,1),
                                             *simulator.Amg_preconditioner,*simulator.Mp_preconditioner,
                                             mean.block(1),constant.block(1),comm);
      DistributedStokesTransposeDiagnostics report;
      const double norm=rhs.l2_norm();
      report.requested_tolerance=tolerance*norm;
      if (norm>0)
        for (unsigned int attempt=0; attempt<4; ++attempt)
          {
            if (report.iterations>=maximum_iterations)break;
            SolverControl control(maximum_iterations-report.iterations,report.requested_tolerance);
            SolverFGMRES<LinearAlgebra::BlockVector> solver(control,
                                                            typename SolverFGMRES<LinearAlgebra::BlockVector>::AdditionalData(100));
            solver.solve(op,x,rhs,preconditioner);
            report.iterations+=control.last_step();
            report.estimated_residual=control.last_value();
            op.vmult(residual,x);
            residual-=rhs;
            report.true_residual=residual.l2_norm();
            if (std::isfinite(report.true_residual) && report.true_residual<=1.05*report.requested_tolerance)break;
            ++report.true_residual_restarts;
          }
      AssertThrow(std::isfinite(report.true_residual) && report.true_residual<=1.05*report.requested_tolerance,
                  ExcMessage("M2b true augmented residual failed; no adjoint is returned."));
      report.gauge_multiplier=scalar(x.block(2),comm);
      LinearAlgebra::BlockVector result(this->introspection().index_sets.system_partitioning,comm);
      result=0;
      result.block(0)=x.block(0);
      result.block(1)=x.block(1);
      AffineConstraints<double> homogeneous_constraints;
      BoundaryConditions<dim> boundaries;
      boundaries.build_homogeneous_constraints(view.constraints,homogeneous_constraints);
      homogeneous_constraints.distribute(result);
      adjoint=result;
      return report;
    }
  }
}
namespace aspect
{
#define INSTANTIATE(dim) \
  template Adjoint::DistributedStokesTransposeDiagnostics Adjoint::StokesAdjointSolver<dim>::solve_conservative_transpose( \
      const LinearAlgebra::BlockVector &,const LinearAlgebra::BlockVector &,LinearAlgebra::BlockVector &,double,unsigned int) const;
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}
