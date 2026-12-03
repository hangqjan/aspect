/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include "common.h"
#include <aspect/adjoint/operators/stokes_coefficient_vjp.h>
#include <aspect/adjoint/operators/stokes_gauged_diagnostic.h>
#include <aspect/simulator/assemblers/stokes.h>
#include <sstream>
#include <deal.II/lac/block_sparsity_pattern.h>

namespace
{
  template <int dim> void conservative_vjp()
  {
    using namespace aspect;
    using namespace aspect::Adjoint;
    Assemblers::Manager<dim> manager;
    manager.stokes_system.push_back(std::make_unique<Assemblers::StokesIncompressibleTerms<dim>>());
    manager.stokes_system.push_back(std::make_unique<Assemblers::StokesConservativeReferenceDensityTerm<dim>>());
    StokesCoefficientPullback<dim> pullback(manager, {},standard_stokes_coefficient_derivatives<dim>());
    std::vector<StokesCoefficientPoint<dim>> points(3);
    std::vector<StokesResidualCotangent<dim>> seeds(3);
    for (unsigned int q=0; q<3; ++q)
      {
        points[q].JxW=.3+.1*q;
        points[q].reference_density=2+q;
        for (unsigned int d=0; d<dim; ++d)
          {
            points[q].velocity[d]=.4+d+.2*q;
            seeds[q].pressure_gradient[d]=-.3+.4*d+.1*q;
          }
      }
    // Missing gravity direction and depth derivative are valid for this weak form.
    MaterialModelOutputAdjoints<dim> material(3);
    StokesReferenceSampleAdjoints reference(3);
    for (const double s :
    {
      .1,1.,7.
    })
    {
      reference=StokesReferenceSampleAdjoints(3);
      pullback.add(manager, {}, {points,seeds,s,StokesCoefficientSampling::unaveraged},material,reference);
      for (unsigned int q=0; q<3; ++q)
        {
          double expected=0;
          for (unsigned int d=0; d<dim; ++d)expected+=s*points[q].velocity[d]*seeds[q].pressure_gradient[d]*points[q].JxW;
          REQUIRE(reference.densities[q]==Approx(expected));
          REQUIRE(reference.depth_derivatives[q]==0);
        }
    }
    seeds[0].pressure_gradient[0]=std::numeric_limits<double>::quiet_NaN();
    const auto old=reference.densities;
    bool caught=false;
    try
      {
        pullback.add(manager, {}, {points,seeds,1,StokesCoefficientSampling::unaveraged},material,reference);
      }
    catch (const dealii::ExceptionBase &)
      {
        caught=true;
      }
    REQUIRE(caught);
    REQUIRE(reference.densities==old);
  }
}
TEST_CASE("Conservative Stokes reference VJP has its own pressure-gradient edge", "[stokes-conservative]")
{
  conservative_vjp<2>();
  conservative_vjp<3>();
}

TEST_CASE("Conservative gauged transpose preserves raw and normalized pressure seeds", "[stokes-conservative]")
{
  using namespace dealii;
  namespace LA=aspect::LinearAlgebra;
  using namespace aspect::Adjoint;
  if (Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD)!=1) return;
  IndexSet owned(2);
  owned.add_range(0,2);
  const std::vector<IndexSet> partition(2,owned);
  dealii::BlockDynamicSparsityPattern pattern(partition);
  for (unsigned int b=0; b<2; ++b)for (unsigned int c=0; c<2; ++c)
      for (unsigned int i=0; i<2; ++i)for (unsigned int j=0; j<2; ++j)pattern.block(b,c).add(i,j);
  const double entries[4][4]= {{1,0,1,-1},{0,1,2,-2},{3,1,0,0},{-3,-1,0,0}};
  for (const double s :
  {
    .1,1.,7.
  })
  {
    LA::BlockSparseMatrix matrix;
    matrix.reinit(partition,pattern,MPI_COMM_WORLD);
    for (unsigned int i=0; i<4; ++i)for (unsigned int j=0; j<4; ++j)
        matrix.block(i/2,j/2).set(i%2,j%2,entries[i][j]*(i>=2 ? s : 1)*(j>=2 ? s : 1));
    matrix.compress(VectorOperation::insert);
    LA::BlockVector seed(partition,MPI_COMM_WORLD),mean(partition,MPI_COMM_WORLD);
    mean=0;
    mean.block(1)[0]=.25;
    mean.block(1)[1]=.75;
    seed.block(0)[0]=.3;
    seed.block(0)[1]=-.4;
    seed.block(1)[0]=1.2*s;
    seed.block(1)[1]=-.2*s;
    AffineConstraints<double> constraints;
    constraints.close();
    const AssembledStokesLinearization view
    {
      matrix,seed,mean,seed,constraints,partition,s,1,true
    };
    const auto raw=solve_gauged_stokes_transpose_diagnostic(view,seed,mean);
    REQUIRE(raw.gauge_multiplier==Approx(s));
    REQUIRE(raw.free_values[0]==Approx(1.17));
    REQUIRE(raw.free_values[1]==Approx(-.11));
    REQUIRE(raw.free_values[2]==Approx(-.145/s));
    REQUIRE(raw.free_values[3]==Approx(.145/s));
    seed.block(1)[0]=.95*s;
    seed.block(1)[1]=-.95*s;
    const auto normalized=solve_gauged_stokes_transpose_diagnostic(view,seed,mean);
    REQUIRE(std::abs(normalized.gauge_multiplier)<1e-12);
    for (unsigned int i=0; i<4; ++i)REQUIRE(normalized.free_values[i]==Approx(raw.free_values[i]));
  }
}
