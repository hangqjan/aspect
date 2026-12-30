/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#include "common.h"

#include <aspect/adjoint/operators/stokes_coefficient_vjp.h>
#include <aspect/simulator/assemblers/stokes.h>

#ifdef DEAL_II_TRILINOS_WITH_SACADO
#  include <aspect/simulator/assemblers/stokes_viscosity.h>
#  include <deal.II/differentiation/ad.h>
#endif

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <new>
#include <sstream>

namespace
{
  using namespace aspect::Adjoint;

  template <typename Action>
  void expect_error(const Action &action, const std::string &text)
  {
    bool caught = false;
    try
      {
        action();
      }
    catch (const dealii::ExceptionBase &error)
      {
        caught = true;
        std::ostringstream message;
        error.print_info(message);
        REQUIRE_THAT(message.str(), Contains(text));
      }
    REQUIRE(caught);
  }

  template <int dim>
  void select_terms(aspect::Assemblers::Manager<dim> &manager, const unsigned int terms)
  {
    manager.reset();
    if (terms & 1)
      manager.stokes_system.push_back(std::make_unique<aspect::Assemblers::StokesIncompressibleTerms<dim>>());
    if (terms & 2)
      manager.stokes_system.push_back(std::make_unique<aspect::Assemblers::StokesCompressibleStrainRateViscosityTerm<dim>>());
    if (terms & 4)
      manager.stokes_system.push_back(std::make_unique<aspect::Assemblers::StokesImplicitReferenceDensityCompressibilityTerm<dim>>());
  }

  template <int dim>
  struct CellOracle
  {
    struct Basis
    {
      std::array<std::array<double,3>,3> strain = {};
      dealii::Tensor<1,dim> velocity;
      double pressure = 0.0;
      double divergence = 0.0;
    };

    dealii::Triangulation<dim> triangulation;
    dealii::FESystem<dim> fe {dealii::FE_Q<dim>(2), dim, dealii::FE_Q<dim>(1), 1};
    dealii::DoFHandler<dim> dofs {triangulation};
    dealii::MappingQ1<dim> mapping;
    dealii::QGauss<dim> quadrature {3};
    std::vector<std::vector<Basis>> basis;
    std::vector<StokesCoefficientPoint<dim>> points;
    std::vector<StokesResidualCotangent<dim>> seeds;
    std::vector<double> state, dual, eta, density;

    CellOracle()
    {
      dealii::Point<dim> lower, upper;
      for (unsigned int d = 0; d < dim; ++d)
        {
          lower[d] = -0.2 * (d+1);
          upper[d] = 1.1 + 0.4 * d;
        }
      dealii::GridGenerator::hyper_rectangle(triangulation, lower, upper);
      dofs.distribute_dofs(fe);
      dealii::FEValues<dim> values(mapping, fe, quadrature,
                                   dealii::update_values | dealii::update_gradients | dealii::update_JxW_values);
      values.reinit(dofs.begin_active());
      const dealii::FEValuesExtractors::Vector velocity(0);
      const dealii::FEValuesExtractors::Scalar pressure(dim);
      state.resize(fe.dofs_per_cell);
      dual.resize(fe.dofs_per_cell);
      for (unsigned int i = 0; i < state.size(); ++i)
        {
          state[i] = std::sin(0.7*(i+1));
          dual[i] = std::cos(0.31*(i+2));
        }
      points.resize(quadrature.size());
      seeds.resize(quadrature.size());
      basis.resize(quadrature.size(), std::vector<Basis>(fe.dofs_per_cell));
      eta.resize(quadrature.size());
      density.resize(quadrature.size());
      for (unsigned int q = 0; q < quadrature.size(); ++q)
        {
          auto &point = points[q];
          point.JxW = values.JxW(q);
          point.reference_density = 3.0 + 0.1*q;
          point.reference_density_depth_derivative = 0.4 + 0.03*q;
          eta[q] = 1.7 + 0.3*std::sin(q+1);
          density[q] = 2.2 + 0.1*std::cos(q+1);
          for (unsigned int d = 0; d < dim; ++d)
            point.gravity[d] = -0.7 - 0.2*d;
          for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
            {
              auto &shape = basis[q][i];
              const auto strain = values[velocity].symmetric_gradient(i, q);
              shape.velocity = values[velocity].value(i, q);
              shape.pressure = values[pressure].value(i, q);
              // Explicit components and trace, independent of the VJP helper.
              for (unsigned int a = 0; a < dim; ++a)
                {
                  shape.divergence += strain[a][a];
                  for (unsigned int b = 0; b < dim; ++b)
                    shape.strain[a][b] = strain[a][b];
                }
              point.velocity += state[i] * shape.velocity;
              point.strain_rate += state[i] * strain;
              point.divergence += state[i] * values[velocity].divergence(i,q);
              seeds[q].velocity += dual[i] * shape.velocity;
              seeds[q].strain_rate += dual[i] * strain;
              seeds[q].divergence += dual[i] * values[velocity].divergence(i,q);
              seeds[q].pressure += dual[i] * shape.pressure;
            }
        }
    }

    /** Independent dense local K,b assembly, followed by ell^T(Kx-b). */
    double residual(const unsigned int terms, const double scaling,
                    const std::vector<double> &viscosities,
                    const std::vector<double> &densities,
                    const std::vector<StokesCoefficientPoint<dim>> &samples) const
    {
      const unsigned int n = fe.dofs_per_cell;
      dealii::FullMatrix<double> matrix(n,n);
      dealii::Vector<double> rhs(n), x(n), ell(n), result(n);
      for (unsigned int i = 0; i < n; ++i)
        {
          x[i] = state[i];
          ell[i] = dual[i];
        }
      for (unsigned int q = 0; q < samples.size(); ++q)
        for (unsigned int i = 0; i < n; ++i)
          {
            const auto &test = basis[q][i];
            const auto &sample = samples[q];
            if (terms & 1)
              rhs[i] += densities[q] * (sample.gravity * test.velocity) * sample.JxW;
            for (unsigned int j = 0; j < n; ++j)
              {
                const auto &trial = basis[q][j];
                double ordinary = 0.0, deviatoric = 0.0;
                for (unsigned int a = 0; a < 3; ++a)
                  for (unsigned int b = 0; b < 3; ++b)
                    {
                      ordinary += test.strain[a][b] * trial.strain[a][b];
                      const double stress = trial.strain[a][b] - (a == b ? trial.divergence/3.0 : 0.0);
                      deviatoric += test.strain[a][b] * stress;
                    }
                double entry = 0.0;
                if (terms & 1)
                  entry += 2.0*viscosities[q]*ordinary
                           - scaling*(test.divergence*trial.pressure + test.pressure*trial.divergence);
                if (terms & 2)
                  entry += 2.0*viscosities[q]*(deviatoric-ordinary);
                if (terms & 4)
                  entry -= scaling*test.pressure*(sample.reference_density_depth_derivative/sample.reference_density)
                           * ((sample.gravity/sample.gravity.norm()) * trial.velocity);
                matrix(i,j) += entry*sample.JxW;
              }
          }
      matrix.vmult(result, x);
      result -= rhs;
      return ell * result;
    }
  };

  template <int dim>
  void check_local_finite_differences()
  {
    CellOracle<dim> cell;
    std::ofstream csv;
    if (const char *directory = std::getenv("ASPECT_M1B_FD_CSV_DIR"))
      {
        const auto rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
        const auto path = std::filesystem::path(directory) / ("local_fd_dim_" + std::to_string(dim)
                                                              + "_rank_" + std::to_string(rank) + ".csv");
        if (std::filesystem::exists(path))
          throw std::runtime_error("M1b FD export refuses to overwrite " + path.string());
        csv.open(path);
        if (!csv)
          throw std::runtime_error("Cannot create M1b FD export " + path.string());
        csv << std::setprecision(17)
            << "dimension,terms,pressure_scaling,control,step,predicted,observed,absolute_error,scaled_error\n";
      }
    double maximum_scaled_error = 0.0;
    unsigned int comparisons = 0;
    const auto registry = standard_stokes_coefficient_derivatives<dim>();
    for (const unsigned int terms :
    {
      1u,2u,4u,3u,7u
    })
    for (const double scaling :
    {
      0.2,1.0,7.0
    })
    {
      aspect::Assemblers::Manager<dim> manager;
      select_terms(manager, terms);
      StokesCoefficientPullback<dim> pullback(manager, {}, registry);
      MaterialModelOutputAdjoints<dim> material(cell.points.size());
      StokesReferenceSampleAdjoints reference(cell.points.size());
      pullback.add(manager, {}, {cell.points, cell.seeds, scaling, StokesCoefficientSampling::unaveraged}, material, reference);
      std::vector<double> log_seed(cell.points.size());
      add_log_viscosity_pullback(cell.eta, material, log_seed);

      for (unsigned int control = 0; control < 6; ++control)
        {
          std::vector<double> de(cell.points.size()), dr(de.size()), d0(de.size()), dz(de.size());
          for (unsigned int q = 0; q < de.size(); ++q)
            {
              const double direction = 0.3 + 0.05*std::sin(0.8*(q+1));
              if (control == 0 || control == 4 || control == 5) de[q] = direction;
              if (control == 1 || control == 5) dr[q] = -0.7*direction;
              if (control == 2 || control == 5) d0[q] = 0.4*direction;
              if (control == 3 || control == 5) dz[q] = -0.2*direction;
            }
          double predicted = 0.0;
          for (unsigned int q = 0; q < de.size(); ++q)
            predicted += (control == 4 ? log_seed[q] : material.viscosities[q])*de[q]
                         + material.densities[q]*dr[q] + reference.densities[q]*d0[q]
                         + reference.depth_derivatives[q]*dz[q];
          for (const double h :
          {
            1.e-3, 2.e-4, 4.e-5
          })
          {
            auto ep = cell.eta, em = cell.eta, rp = cell.density, rm = cell.density;
            auto pp = cell.points, pm = cell.points;
            for (unsigned int q = 0; q < de.size(); ++q)
              {
                if (control == 4)
                  {
                    ep[q] *= std::exp(h*de[q]);
                    em[q] *= std::exp(-h*de[q]);
                  }
                else
                  {
                    ep[q] += h*de[q];
                    em[q] -= h*de[q];
                  }
                rp[q] += h*dr[q];
                rm[q] -= h*dr[q];
                pp[q].reference_density += h*d0[q];
                pm[q].reference_density -= h*d0[q];
                pp[q].reference_density_depth_derivative += h*dz[q];
                pm[q].reference_density_depth_derivative -= h*dz[q];
              }
            const double observed = (cell.residual(terms,scaling,ep,rp,pp)-cell.residual(terms,scaling,em,rm,pm))/(2.0*h);
            if (csv.is_open())
              csv << dim << ',' << terms << ',' << scaling << ',' << control << ',' << h << ','
                  << predicted << ',' << observed << ',' << std::abs(observed-predicted) << ','
                  << std::abs(observed-predicted)/(1.0+std::abs(predicted)) << '\n';
            INFO("dim=" << dim << " terms=" << terms << " scaling=" << scaling << " control=" << control << " h=" << h);
            REQUIRE(observed == Approx(predicted).epsilon(2.e-6).margin(2.e-8));
            maximum_scaled_error = std::max(maximum_scaled_error, std::abs(observed-predicted)/(1.0+std::abs(predicted)));
            ++comparisons;
          }
        }
    }
    std::cout << "M1b independent local FE finite differences dim=" << dim
              << " comparisons=" << comparisons << " max scaled error=" << maximum_scaled_error << '\n';
  }

#ifdef DEAL_II_TRILINOS_WITH_SACADO
  // Differentiate one quadrature sample at a time. Assemble the two forward
  // entries with shape functions, independently of the VJP's reconstructed
  // state and seed. Non-viscous terms are constant in this partial derivative.
  template <int dim>
  std::vector<double> sacado_viscosity_gradient(const CellOracle<dim> &cell,
                                                const unsigned int terms)
  {
    namespace AD = dealii::Differentiation::AD;
    using Helper = AD::ScalarFunction<dim, AD::NumberTypes::sacado_dfad, double>;
    using Number = typename Helper::ad_type;
    const dealii::FEValuesExtractors::Scalar viscosity(0);
    const dealii::FEValuesExtractors::Vector velocity(0);
    dealii::FEValues<dim> values(cell.mapping, cell.fe, cell.quadrature,
                                 dealii::update_gradients | dealii::update_JxW_values);
    values.reinit(cell.dofs.begin_active());
    const unsigned int n = cell.fe.dofs_per_cell;
    std::vector<double> result(cell.eta.size());
    for (unsigned int q = 0; q < result.size(); ++q)
      {
        Helper helper(1);
        helper.register_independent_variable(cell.eta[q], viscosity);
        const Number eta = helper.get_sensitive_variables(viscosity);
        Number contraction = 0.0;
        for (unsigned int i = 0; i < n; ++i)
          for (unsigned int j = 0; j < n; ++j)
            {
              Number entry = 0.0;
              if (terms & 1)
                entry += aspect::Assemblers::viscous_strain_entry(
                           eta, values[velocity].symmetric_gradient(i,q),
                           values[velocity].symmetric_gradient(j,q));
              if (terms & 2)
                entry += aspect::Assemblers::compressible_viscosity_entry(
                           eta, values[velocity].divergence(i,q),
                           values[velocity].divergence(j,q));
              contraction += cell.dual[i] * entry * cell.state[j] * values.JxW(q);
            }
        helper.register_dependent_variable(contraction);
        dealii::Vector<double> gradient(1);
        helper.compute_gradient(gradient);
        result[q] = gradient[0];
      }
    return result;
  }

  template <int dim>
  void check_sacado_viscosity(std::ostream *csv)
  {
    CellOracle<dim> cell;
    for (const unsigned int terms : {1u, 2u, 3u, 7u})
      {
        const auto ad = sacado_viscosity_gradient(cell, terms);
        aspect::Assemblers::Manager<dim> manager;
        select_terms(manager, terms);
        const auto registry = standard_stokes_coefficient_derivatives<dim>();
        StokesCoefficientPullback<dim> pullback(manager, {}, registry);
        for (const double scaling : {0.2, 1.0, 7.0})
          {
            INFO("dim=" << dim << " terms=" << terms << " pressure scaling=" << scaling);
            MaterialModelOutputAdjoints<dim> material(ad.size());
            StokesReferenceSampleAdjoints reference(ad.size());
            pullback.add(manager, {}, {cell.points, cell.seeds, scaling, StokesCoefficientSampling::unaveraged},
                         material, reference);
            double max_error = 0.0;
            double ad_direction = 0.0, hand_direction = 0.0;
            std::vector<double> direction(ad.size());
            for (unsigned int q = 0; q < ad.size(); ++q)
              {
                INFO("q=" << q);
                REQUIRE(ad[q] == Approx(material.viscosities[q]).epsilon(1.e-12).margin(1.e-13));
                max_error = std::max(max_error, std::abs(ad[q]-material.viscosities[q]));
                direction[q] = 0.3 + 0.05*std::sin(0.8*(q+1));
                ad_direction += ad[q]*direction[q];
                hand_direction += material.viscosities[q]*direction[q];
              }
            REQUIRE(std::abs(hand_direction) > 1.e-8);
            for (const double h : {1.e-3, 2.e-4, 4.e-5})
              {
                INFO("h=" << h);
                auto plus = cell.eta, minus = cell.eta;
                for (unsigned int q = 0; q < ad.size(); ++q)
                  {
                    plus[q] += h*direction[q];
                    minus[q] -= h*direction[q];
                  }
                const double fd = (cell.residual(terms,scaling,plus,cell.density,cell.points)
                                   - cell.residual(terms,scaling,minus,cell.density,cell.points))/(2.0*h);
                REQUIRE(fd == Approx(ad_direction).epsilon(2.e-6).margin(2.e-8));
                REQUIRE(fd == Approx(hand_direction).epsilon(2.e-6).margin(2.e-8));
                if (csv)
                  *csv << dim << ',' << terms << ',' << scaling << ',' << h << ','
                       << ad_direction << ',' << hand_direction << ',' << fd << ','
                       << max_error << '\n';
              }
          }
      }
  }
#endif

  template <int dim>
  class UnregisteredBase : public aspect::Assemblers::StokesIncompressibleTerms<dim>
  {};

  class ThrowingDerivative : public StokesCoefficientDerivative<2>
  {
    public:
      StokesCoefficientCapabilities capabilities() const override
      {
        return {StokesCoefficientEdge::implemented, StokesCoefficientEdge::independent, StokesCoefficientEdge::independent};
      }
      void add(const StokesCoefficientCellContext<2> &, MaterialModelOutputAdjoints<2> &material,
               StokesReferenceSampleAdjoints &) const override
      {
        material.viscosities[0] += 13.0;
        AssertThrow(false, dealii::ExcMessage("Test adapter failed after a partial contribution"));
      }
  };

  class IncompleteDerivative : public ThrowingDerivative
  {
    public:
      StokesCoefficientCapabilities capabilities() const override
      {
        return {};
      }
  };

  class ResizingDerivative : public ThrowingDerivative
  {
    public:
      void add(const StokesCoefficientCellContext<2> &, MaterialModelOutputAdjoints<2> &material,
               StokesReferenceSampleAdjoints &) const override
      {
        material.densities.clear();
      }
  };
}

#ifdef DEAL_II_TRILINOS_WITH_SACADO
TEST_CASE("Sacado Stokes viscosity entries match hand VJP and independent FE differences",
          "[adjoint][stokes-coefficient-vjp][stokes-sacado]")
{
  std::ostringstream csv;
  const bool export_csv = std::getenv("ASPECT_STOKES_SACADO_CSV") != nullptr;
  csv << std::setprecision(17) << "dim,terms,pressure_scaling,h,ad,hand,fd,max_point_error\n";
  check_sacado_viscosity<2>(export_csv ? &csv : nullptr);
  check_sacado_viscosity<3>(export_csv ? &csv : nullptr);
  if (export_csv)
    std::cout << csv.str();
}
#endif

TEST_CASE("adjoint Stokes coefficient VJPs match independent local FE residuals", "[adjoint][stokes-coefficient-vjp]")
{
  check_local_finite_differences<2>();
  check_local_finite_differences<3>();
}

TEST_CASE("adjoint Stokes coefficient binding refuses incomplete and stale physics", "[adjoint][stokes-coefficient-vjp]")
{
  using namespace aspect::Adjoint;
  CellOracle<2> cell;
  aspect::Assemblers::Manager<2> manager;
  select_terms(manager,7);
  auto registry = standard_stokes_coefficient_derivatives<2>();
  StokesCoefficientPullback<2> pullback(manager, {}, registry);
  REQUIRE(pullback.contributions().size() == 3);
  MaterialModelOutputAdjoints<2> material(cell.points.size());
  StokesReferenceSampleAdjoints reference(cell.points.size());
  const StokesCoefficientCellContext<2> context {cell.points,cell.seeds,1.0,StokesCoefficientSampling::unaveraged};
  manager.reset();
  expect_error([&]()
  {
    pullback.add(manager, {}, context, material, reference);
  }, "Stale");
  select_terms(manager,1);
  manager.stokes_system[0] = std::make_unique<UnregisteredBase<2>>();
  expect_error([&]()
  {
    StokesCoefficientPullback<2> bad(manager, {}, registry);
  }, "exact Stokes assembler");
  registry.add(typeid(UnregisteredBase<2>), {"plugin.incomplete","1",StokesAssemblerList::cell,StokesTermDomain::cell},
               [](const aspect::Assemblers::Interface<2> &)
  {
    return std::make_unique<IncompleteDerivative>();
  });
  expect_error([&]()
  {
    StokesCoefficientPullback<2> bad(manager, {}, registry);
  }, "Incomplete");
  select_terms(manager,1);
  manager.stokes_system.push_back(std::make_unique<aspect::Assemblers::StokesIncompressibleTerms<2>>());
  expect_error([&]()
  {
    StokesCoefficientPullback<2> bad(manager, {}, registry);
  }, "Repeated");
  manager.stokes_system.pop_back();
  manager.stokes_system_on_boundary_face.push_back(std::make_unique<aspect::Assemblers::StokesBoundaryTraction<2>>());
  expect_error([&]()
  {
    StokesCoefficientPullback<2> bad(manager, {}, registry);
  }, "Boundary-face");
  manager.stokes_system_on_boundary_face.clear();
  for (unsigned int option = 0; option < 4; ++option)
    {
      StokesAssemblyOptions options;
      if (option == 0) options.equal_order_stabilization = true;
      if (option == 1) options.additional_stokes_rhs = true;
      if (option == 2) options.prescribed_dilation = true;
      if (option == 3) options.elasticity = true;
      expect_error([&]()
      {
        StokesCoefficientPullback<2> bad(manager, options, registry);
      }, "does not support");
    }
  // An unrecognized preconditioner is numerical machinery, not residual physics.
  manager.stokes_preconditioner.push_back(std::make_unique<UnregisteredBase<2>>());
  manager.stokes_system.push_back(std::make_unique<aspect::Assemblers::StokesPressureRHSCompatibilityModification<2>>());
  StokesCoefficientPullback<2> auxiliary(manager, {}, registry);
  REQUIRE(auxiliary.contributions().size() == 1);
  REQUIRE(auxiliary.requires_global_compatibility_pullback());
}

TEST_CASE("adjoint Stokes coefficient VJPs accumulate once and fail transactionally", "[adjoint][stokes-coefficient-vjp]")
{
  using namespace aspect::Adjoint;
  CellOracle<2> cell;
  aspect::Assemblers::Manager<2> manager;
  select_terms(manager,7);
  auto registry = standard_stokes_coefficient_derivatives<2>();
  StokesCoefficientPullback<2> pullback(manager, {}, registry);
  const StokesCoefficientCellContext<2> context {cell.points,cell.seeds,2.0,StokesCoefficientSampling::unaveraged};
  MaterialModelOutputAdjoints<2> increment(cell.points.size()), accumulated(cell.points.size());
  StokesReferenceSampleAdjoints ref_increment(cell.points.size()), ref_accumulated(cell.points.size());
  for (unsigned int q = 0; q < cell.points.size(); ++q)
    {
      accumulated.viscosities[q]=3.0;
      accumulated.densities[q]=4.0;
      accumulated.specific_heat[q]=5.0;
      accumulated.thermal_conductivities[q]=6.0;
      ref_accumulated.densities[q]=7.0;
      ref_accumulated.depth_derivatives[q]=8.0;
    }
  pullback.add(manager, {}, context, increment, ref_increment);
  pullback.add(manager, {}, context, accumulated, ref_accumulated);
  pullback.add(manager, {}, context, accumulated, ref_accumulated);
  for (unsigned int q = 0; q < cell.points.size(); ++q)
    {
      REQUIRE(accumulated.viscosities[q] == Approx(3.0+2.0*increment.viscosities[q]));
      REQUIRE(accumulated.densities[q] == Approx(4.0+2.0*increment.densities[q]));
      REQUIRE(accumulated.specific_heat[q] == 5.0);
      REQUIRE(accumulated.thermal_conductivities[q] == 6.0);
      REQUIRE(ref_accumulated.densities[q] == Approx(7.0+2.0*ref_increment.densities[q]));
      REQUIRE(ref_accumulated.depth_derivatives[q] == Approx(8.0+2.0*ref_increment.depth_derivatives[q]));
    }
  const auto saved = accumulated;
  const auto saved_ref = ref_accumulated;
  const StokesCoefficientCellContext<2> averaged {cell.points,cell.seeds,2.0,StokesCoefficientSampling::averaged};
  expect_error([&]()
  {
    pullback.add(manager, {}, averaged, accumulated, ref_accumulated);
  }, "unaveraged");
  cell.points.back().JxW = std::numeric_limits<double>::quiet_NaN();
  expect_error([&]()
  {
    pullback.add(manager, {}, context, accumulated, ref_accumulated);
  }, "Non-finite");
  cell.points.back().JxW = 0.2;
  cell.points.back().reference_density = 0.0;
  expect_error([&]()
  {
    pullback.add(manager, {}, context, accumulated, ref_accumulated);
  }, "positive reference density");
  cell.points.back().reference_density = 2.0;
  cell.seeds.pop_back();
  expect_error([&]()
  {
    pullback.add(manager, {}, context, accumulated, ref_accumulated);
  }, "sizes");
  cell.seeds.emplace_back();
  select_terms(manager,1);
  manager.stokes_system[0] = std::make_unique<UnregisteredBase<2>>();
  registry.add(typeid(UnregisteredBase<2>), {"plugin.throwing","1",StokesAssemblerList::cell,StokesTermDomain::cell},
               [](const aspect::Assemblers::Interface<2> &)
  {
    return std::make_unique<ThrowingDerivative>();
  });
  StokesCoefficientPullback<2> throwing(manager, {}, registry);
  expect_error([&]()
  {
    throwing.add(manager, {}, context, accumulated, ref_accumulated);
  }, "partial contribution");
  REQUIRE(accumulated.viscosities == saved.viscosities);
  REQUIRE(accumulated.densities == saved.densities);
  REQUIRE(ref_accumulated.densities == saved_ref.densities);
  REQUIRE(ref_accumulated.depth_derivatives == saved_ref.depth_derivatives);

  std::vector<double> log_seed(cell.points.size(), 9.0);
  auto eta = cell.eta;
  eta.back() = -1.0;
  expect_error([&]()
  {
    add_log_viscosity_pullback(eta, increment, log_seed);
  }, "positive viscosity");
  REQUIRE(log_seed == std::vector<double>(cell.points.size(),9.0));
}

TEST_CASE("adjoint Stokes pressure-only residual seeds produce reference sample VJPs", "[adjoint][stokes-coefficient-vjp]")
{
  using namespace aspect::Adjoint;
  CellOracle<3> cell;
  for (auto &seed : cell.seeds)
    {
      seed.velocity = {};
      seed.strain_rate = {};
      seed.divergence = 0.0;
      seed.pressure = 1.2;
    }
  aspect::Assemblers::Manager<3> manager;
  select_terms(manager,7);
  StokesCoefficientPullback<3> pullback(manager, {}, standard_stokes_coefficient_derivatives<3>());
  MaterialModelOutputAdjoints<3> material(cell.points.size());
  StokesReferenceSampleAdjoints reference(cell.points.size());
  pullback.add(manager, {}, {cell.points,cell.seeds,4.0,StokesCoefficientSampling::unaveraged}, material, reference);
  double reference_norm = 0.0;
  for (unsigned int q = 0; q < cell.points.size(); ++q)
    {
      REQUIRE(material.viscosities[q] == 0.0);
      REQUIRE(material.densities[q] == 0.0);
      reference_norm += std::abs(reference.densities[q]) + std::abs(reference.depth_derivatives[q]);
    }
  REQUIRE(reference_norm > 1.e-3);
}

TEST_CASE("adjoint Stokes coefficient factories require explicit exact-type opt-in", "[adjoint][stokes-coefficient-vjp]")
{
  using namespace aspect::Adjoint;
  const StokesTermDescriptor descriptor
  {"plugin.base","1",StokesAssemblerList::cell,StokesTermDomain::cell
  };
  auto registry = standard_stokes_coefficient_derivatives<2>();
  expect_error([&]()
  {
    registry.add(typeid(UnregisteredBase<2>), descriptor, {});
  }, "factory is empty");
  registry.add(typeid(UnregisteredBase<2>), descriptor,
               [](const aspect::Assemblers::Interface<2> &)
  {
    aspect::Assemblers::StokesIncompressibleTerms<2> base;
    return standard_stokes_coefficient_derivatives<2>().create(base);
  });
  expect_error([&]()
  {
    registry.add(typeid(UnregisteredBase<2>), descriptor,
                 [](const aspect::Assemblers::Interface<2> &)
    {
      return std::make_unique<ThrowingDerivative>();
    });
  }, "Duplicate exact-type");
  CellOracle<2> cell;
  aspect::Assemblers::Manager<2> manager;
  manager.stokes_system.push_back(std::make_unique<UnregisteredBase<2>>());
  StokesCoefficientPullback<2> explicit_plugin(manager, {}, registry);
  MaterialModelOutputAdjoints<2> plugin_material(cell.points.size()), base_material(cell.points.size());
  StokesReferenceSampleAdjoints plugin_reference(cell.points.size()), base_reference(cell.points.size());
  const StokesCoefficientCellContext<2> context {cell.points,cell.seeds,1.0,StokesCoefficientSampling::unaveraged};
  explicit_plugin.add(manager, {}, context, plugin_material, plugin_reference);
  select_terms(manager,1);
  StokesCoefficientPullback<2> base(manager, {}, registry);
  base.add(manager, {}, context, base_material, base_reference);
  REQUIRE(plugin_material.viscosities == base_material.viscosities);
  REQUIRE(plugin_material.densities == base_material.densities);

  StokesCoefficientDerivativeRegistry<2> null_registry;
  null_registry.add(typeid(UnregisteredBase<2>), descriptor,
                    [](const aspect::Assemblers::Interface<2> &)
  {
    return std::unique_ptr<StokesCoefficientDerivative<2>>();
  });
  manager.stokes_system[0] = std::make_unique<UnregisteredBase<2>>();
  expect_error([&]()
  {
    StokesCoefficientPullback<2> bad(manager, {}, null_registry);
  }, "returned null");
}

TEST_CASE("adjoint Stokes coefficient binding detects address reuse with a new exact type", "[adjoint][stokes-coefficient-vjp]")
{
  using namespace aspect::Adjoint;
  using ForwardBase = aspect::Assemblers::StokesIncompressibleTerms<2>;
  static_assert(sizeof(ForwardBase) == sizeof(UnregisteredBase<2>), "Test fixture needs equal-sized objects.");
  CellOracle<2> cell;
  aspect::Assemblers::Manager<2> manager;
  select_terms(manager,1);
  StokesCoefficientPullback<2> binding(manager, {}, standard_stokes_coefficient_derivatives<2>());
  auto *storage = static_cast<ForwardBase *>(manager.stokes_system[0].release());
  storage->~ForwardBase();
  auto *replacement = new (storage) UnregisteredBase<2>();
  manager.stokes_system[0].reset(replacement);
  MaterialModelOutputAdjoints<2> material(cell.points.size());
  StokesReferenceSampleAdjoints reference(cell.points.size());
  expect_error([&]()
  {
    binding.add(manager, {}, {cell.points,cell.seeds,1.0,StokesCoefficientSampling::unaveraged},
                material,reference);
  }, "exact assembler type changed");
  REQUIRE(material.viscosities == std::vector<double>(cell.points.size(),0.0));
}

TEST_CASE("adjoint Stokes coefficient adapters cannot invalidate output shapes", "[adjoint][stokes-coefficient-vjp]")
{
  using namespace aspect::Adjoint;
  CellOracle<2> cell;
  aspect::Assemblers::Manager<2> manager;
  manager.stokes_system.push_back(std::make_unique<UnregisteredBase<2>>());
  auto registry = standard_stokes_coefficient_derivatives<2>();
  registry.add(typeid(UnregisteredBase<2>), {"plugin.resizing","1",StokesAssemblerList::cell,StokesTermDomain::cell},
               [](const aspect::Assemblers::Interface<2> &)
  {
    return std::make_unique<ResizingDerivative>();
  });
  StokesCoefficientPullback<2> binding(manager, {}, registry);
  MaterialModelOutputAdjoints<2> material(cell.points.size());
  StokesReferenceSampleAdjoints reference(cell.points.size());
  material.viscosities.assign(cell.points.size(),2.0);
  material.densities.assign(cell.points.size(),3.0);
  expect_error([&]()
  {
    binding.add(manager, {}, {cell.points,cell.seeds,1.0,StokesCoefficientSampling::unaveraged},
                material,reference);
  }, "changed output sizes");
  REQUIRE(material.viscosities == std::vector<double>(cell.points.size(),2.0));
  REQUIRE(material.densities == std::vector<double>(cell.points.size(),3.0));
}
