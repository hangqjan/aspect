/*
  Copyright (C) 2011 - 2024 by the authors of the ASPECT code.

  This file is part of ASPECT.
*/

#include <aspect/adjoint/objective/self_gravitating_geoid_objective.h>

#include <aspect/adjoint/operators/dynamic_topography_boundary_operator.h>
#include <aspect/adjoint/core/kernel_calculator.h>
#include <aspect/postprocess/boundary_densities.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/postprocess/forward_boundary_reduced_stress.h>
#include <aspect/simulator.h>
#include <aspect/material_model/reference_profile_visco_plastic.h>

#include <aspect/adjoint/objective/automatic_loss.h>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <limits>

namespace aspect::Adjoint::Objective
{
  template <>
  struct ObservationAdd<Postprocess::SelfGravitatingGeoidCoefficients>
  {
    using Fields = Postprocess::SelfGravitatingGeoidCoefficients;
    static void apply(Fields &a, const Fields &b)
    {
      for (const auto field : {&Fields::surface_topography, &Fields::cmb_topography,
                               &Fields::surface_geoid, &Fields::cmb_geoid})
        ObservationAdd<Harmonics>::apply(a.*field,b.*field);
    }
  };

  template <>
  struct ObservationAdd<Postprocess::SelfGravitatingGeoidOperatorInputs>
  {
    using Inputs = Postprocess::SelfGravitatingGeoidOperatorInputs;
    static void apply(Inputs &a, const Inputs &b)
    {
      ObservationAdd<Harmonics>::apply(a.surface_reduced_stress,b.surface_reduced_stress);
      ObservationAdd<Harmonics>::apply(a.cmb_reduced_stress,b.cmb_reduced_stress);
      ObservationAdd<Harmonics>::apply(a.density_moments.at_surface,b.density_moments.at_surface);
      ObservationAdd<Harmonics>::apply(a.density_moments.at_cmb,b.density_moments.at_cmb);
      for (const auto field : {&Inputs::top_boundary_density, &Inputs::bottom_boundary_density,
                               &Inputs::surface_gravity, &Inputs::outer_radius, &Inputs::inner_radius,
                               &Inputs::density_above, &Inputs::density_below})
        a.*field += b.*field;
    }
  };
}

namespace aspect
{
  namespace Adjoint
  {
    namespace
    {
      bool nonzero(const Postprocess::SphericalHarmonicCoefficients &coefficients)
      {
        return std::any_of(coefficients.cosine_coefficients().begin(),
                           coefficients.cosine_coefficients().end(),
                           [](const double value)
        {
          return value != 0.0;
        })
        || std::any_of(coefficients.sine_coefficients().begin(),
                       coefficients.sine_coefficients().end(),
                       [](const double value)
        {
          return value != 0.0;
        });
      }
    }

    template <int dim>
    Postprocess::SelfGravitatingGeoidOperatorInputs
    SelfGravitatingGeoidObjective<dim>::inputs() const
    {
      // Assemble all Simulator-dependent data once into the value-type input
      // of the pure spectral operator: density moments, reduced stresses,
      // radii, gravity, and boundary mean densities. The external densities
      // also enter the CBF topography conversion, so accepting inconsistent
      // values here would break forward/transpose duality.
      Postprocess::SelfGravitatingGeoidOperatorInputs result =
        Postprocess::compute_self_gravitating_geoid_inputs(*this, minimum_degree, maximum_degree);
      result.include_potential_feedback = include_potential_feedback;
      const double scale = std::max({1.0, std::abs(density_above), std::abs(density_below),
                                     std::abs(result.density_above), std::abs(result.density_below)
                                    });
      AssertThrow(std::abs(result.density_above - density_above) <= 1.e-12 * scale
                  && std::abs(result.density_below - density_below) <= 1.e-12 * scale,
                  ExcMessage("Self-gravitating geoid external densities must match the required "
                             "Postprocess/Dynamic topography Density above and Density below settings."));
      return result;
    }

    template <int dim>
    std::set<std::string>
    SelfGravitatingGeoidObjective<dim>::required_forward_postprocessors() const
    {
      return {"dynamic topography", "boundary densities"};
    }

    template <int dim>
    typename SelfGravitatingGeoidObjective<dim>::Scalar
    SelfGravitatingGeoidObjective<dim>::build(Graph &graph, const bool evaluating) const
    {
      return observation(graph,evaluating,nullptr);
    }

    template <int dim>
    Objective::NativeConservativeSeed<dim>
    SelfGravitatingGeoidObjective<dim>::native_conservative_seed() const
    {
      AssertThrow(dynamic_cast<const MaterialModel::ReferenceProfileViscoPlastic<dim> *>(&this->get_material_model())
                  && this->get_parameters().use_conservative_reference_density_discretization
                  && Utilities::MPI::n_mpi_processes(this->get_mpi_communicator())==1,
                  ExcMessage("Native self-gravity currently supports only serial closed VP rheology controls."));
      Objective::NativeConservativeSeed<dim> native;
      native.physical_state.reinit(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());
      native.physical_state=0.;
      Graph graph;
      Result result;
      const auto objective=observation(graph,false,&native);
      graph.reverse(objective,result);
      return native;
    }

    template <int dim>
    typename SelfGravitatingGeoidObjective<dim>::Scalar
    SelfGravitatingGeoidObjective<dim>::observation(Graph &graph, const bool evaluating,
                                                   Objective::NativeConservativeSeed<dim> *native) const
    {
      using Fields = Postprocess::SelfGravitatingGeoidCoefficients;
      const auto data = graph.input(inputs(),[this,native](const Inputs &in, const Inputs &dual, Result &out)
      {
        if (!native)
          {
            collect(in,dual,out);
            return;
          }
        // The admitted VP controls change rheology alone. Density moments
        // and mean densities are fixed at fixed T and composition. Propagate
        // both stress paths even if only the surface geoid was observed.
        using Side = Postprocess::DynamicTopographyBoundary;
        const ConservativeCBF<dim> cbf(this->get_simulator());
        const auto add = [&](const Objective::Harmonics &seed, const Side side, const double radius)
        {
          if (!nonzero(seed)) return;
          auto path=cbf.apply_reduced_stress(seed,side,radius);
          native->physical_state+=path.physical_state_dual;
          native->direct_paths.push_back(std::move(path));
        };
        add(dual.surface_reduced_stress,Side::surface,in.outer_radius);
        add(dual.cmb_reduced_stress,Side::cmb,in.inner_radius);
      });
      const Postprocess::SelfGravitatingGeoidOperator op;
      const auto solution = graph.map(data,[op](const Inputs &in) { return op.apply(in); },
                                     [this,op](const Inputs &in, const Fields &x, const Fields &q)
      {
#ifdef DEAL_II_TRILINOS_WITH_SACADO
        if (automatic)
          return op.sacado_pullback(in,x,q);
#endif
        auto transpose = op.apply_transpose(in,q);
        const auto matrix = op.matrix_density_sensitivity(in,x,transpose);
        Inputs dual{};
        dual.top_boundary_density = matrix.top_boundary_density;
        dual.bottom_boundary_density = matrix.bottom_boundary_density;
        dual.surface_reduced_stress = std::move(transpose.rhs_seeds.surface_reduced_stress);
        dual.cmb_reduced_stress = std::move(transpose.rhs_seeds.cmb_reduced_stress);
        dual.density_moments.at_surface = std::move(transpose.rhs_seeds.surface_density_moment);
        dual.density_moments.at_cmb = std::move(transpose.rhs_seeds.cmb_density_moment);
        return dual;
      });

      // The four losses share the solve. The reverse sweep adds their seeds
      // before running the implicit transpose, including for a zero seed.
      const std::array<Objective::Harmonics Fields::*,4> fields =
      {{&Fields::surface_topography,&Fields::cmb_topography,&Fields::surface_geoid,&Fields::cmb_geoid}};
      if (evaluating && write_coefficients && Utilities::MPI::this_mpi_process(this->get_mpi_communicator())==0)
        {
          std::ofstream file(this->get_output_directory()+"self_gravity_prediction.txt");
          file << std::setprecision(17);
          for (unsigned int i=0;i<solution.value().surface_geoid.size();++i)
            {
              for (const auto field:fields)
                file << (solution.value().*field).cosine(i) << ' ' << (solution.value().*field).sine(i) << ' ';
              file << '\n';
            }
          file.close();
          AssertThrow(file,ExcMessage("Failed writing self-gravity coefficients."));
        }
      const auto component_loss = [&](unsigned int k)
      {
        const auto field = fields[k];
        const auto component = graph.map(solution,[field](const Fields &x) { return x.*field; },
                                        [field](const Fields &,const auto &,const Objective::Harmonics &seed)
        {
          Fields q;
          for (auto *c : {&q.surface_topography,&q.cmb_topography,&q.surface_geoid,&q.cmb_geoid})
            c->reinit(seed.minimum_degree(),seed.maximum_degree());
          q.*field = seed;
          return q;
        });
        return this->loss(graph,component,observed_coefficients[k],weights[k],1.,automatic);
      };
      auto total = component_loss(0);
      for (unsigned int k=1; k<fields.size(); ++k)
        total = graph.sum(total,component_loss(k));
      return total;
    }

    template <int dim>
    void
    SelfGravitatingGeoidObjective<dim>::collect(const Inputs &forward_inputs,
                                               const Inputs &dual, Result &out) const
    {
      // The coupled spectral output depends on volume density by three
      // mathematically different paths: two explicit forcing moments and the
      // boundary mean densities inside A_l. The first two are the transpose of
      // b_l(rho); keep them separate from -z_l^T(dA_l/drho)x_l below.
      out.direct.add_contribution({"", "self-gravitating surface density moment",
                                PhysicalProperty::density
                               },
                               Postprocess::compute_self_gravitating_density_moment_transpose(
                                 *this, dual.density_moments.at_surface,
                                 forward_inputs.outer_radius, forward_inputs.inner_radius,
                                 Postprocess::SelfGravitatingDensityMoment::surface));
      out.direct.add_contribution({"", "self-gravitating CMB density moment",
                                PhysicalProperty::density
                               },
                               Postprocess::compute_self_gravitating_density_moment_transpose(
                                 *this, dual.density_moments.at_cmb,
                                 forward_inputs.outer_radius, forward_inputs.inner_radius,
                                 Postprocess::SelfGravitatingDensityMoment::cmb));

      // For A_l(rho_boundary)x_l=b_l, implicit differentiation contributes
      //
      //   dJ/drho_boundary = -z_l^T (dA_l/drho_boundary) x_l,
      //   A_l^T z_l = bar(x_l).
      //
      // Only the two area-weighted mantle means that construct A_l are chained
      // here. Explicit moments, CBF, and implicit-Stokes terms are independent
      // paths and must not be re-added through this contraction.
      Vector<double> matrix_density_kernel =
        Postprocess::compute_boundary_mean_density_transpose(
          *this, Postprocess::BoundaryMeanDensityBoundary::top,
          dual.top_boundary_density);
      matrix_density_kernel += Postprocess::compute_boundary_mean_density_transpose(
                                 *this, Postprocess::BoundaryMeanDensityBoundary::bottom,
                                 dual.bottom_boundary_density);
      out.direct.add_contribution({"", "self-gravity matrix density term",
                                PhysicalProperty::density
                               }, matrix_density_kernel);

      using Side = Postprocess::DynamicTopographyBoundary;
      const auto project = [&](const Objective::Harmonics &seed, const Side side,
                               const double radius, const double exterior)
      {
        if (nonzero(seed))
          this->boundary(out,side,exterior,[&](auto &v, double &area, double &pressure)
          {
            Postprocess::assemble_boundary_reduced_stress_transpose(
              *this,seed,side,radius,exterior,v,area,pressure);
          });
      };
      project(dual.surface_reduced_stress,Side::surface,forward_inputs.outer_radius,forward_inputs.density_above);
      project(dual.cmb_reduced_stress,Side::cmb,forward_inputs.inner_radius,forward_inputs.density_below);
    }

    template <int dim>
    void
    SelfGravitatingGeoidObjective<dim>::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      {
        prm.enter_subsection("Self-gravitating geoid");
        {
          prm.declare_entry("Include potential feedback", "true", Patterns::Bool(),
                            "Include the potential perturbations in both boundary stress balances. "
                            "False keeps the reduced stress projection and potential evaluation unchanged "
                            "for an objective-only comparison with uncoupled boundary deflections.");
          prm.declare_entry("Derivative backend", "analytic", Patterns::Selection("analytic|sacado"),
                            "Differentiate the coefficient loss and coupled spectral system. "
                            "Both backends share the finite element transposes.");
          prm.declare_entry("Write derivative RHS", "false", Patterns::Bool(),
                            "Write owned velocity and pressure RHS entries per rank for diagnostics.");
          prm.declare_entry("Minimum spherical harmonic degree", "2", Patterns::Integer(2),
                            "Minimum coupled self-gravity harmonic degree. The coupled operator is defined only for l >= 2.");
          prm.declare_entry("Maximum spherical harmonic degree", "2", Patterns::Integer(2),
                            "Maximum coupled self-gravity harmonic degree.");
          const std::array<const char *, 4> names = {{"surface topography", "CMB topography",
              "surface geoid", "CMB geoid"
            }
          };
          for (const char *name : names)
            {
              prm.declare_entry("Observed " + std::string(name) + " cosine coefficients", "", Patterns::Anything(),
                                "Observed coupled coefficient values in degree-major order.");
              prm.declare_entry("Observed " + std::string(name) + " sine coefficients", "", Patterns::Anything(),
                                "Observed coupled coefficient values in degree-major order.");
            }
          prm.declare_entry("Write predicted coefficients","false",Patterns::Bool(),
                            "Write cosine/sine pairs for surface and CMB topography, then surface and CMB geoid.");
          prm.declare_entry("Field weights","1, 1, 1, 1",Patterns::List(Patterns::Double(0),4,4),
                            "Multipliers for surface topography, CMB topography, surface geoid and CMB geoid.");
          prm.declare_entry("Coefficient weights", "", Patterns::Anything(),
                            "Optional nonnegative degree/order weights shared by all four coupled fields and by cosine/sine.");
          prm.declare_entry("Surface density above", "0", Patterns::Double(0.0),
                            "Fixed exterior density above the surface. It must match Postprocess/Dynamic topography/Density above.");
          prm.declare_entry("CMB density below", "9900", Patterns::Double(0.0),
                            "Fixed exterior density below the CMB. It must match Postprocess/Dynamic topography/Density below.");
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();
    }

    template <int dim>
    void
    SelfGravitatingGeoidObjective<dim>::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      {
        prm.enter_subsection("Self-gravitating geoid");
        {
          this->pending.reset();
          include_potential_feedback = prm.get_bool("Include potential feedback");
          automatic = prm.get("Derivative backend") == "sacado";
          if (automatic)
            Objective::require_sacado();
          this->rhs_prefix = prm.get_bool("Write derivative RHS") ? "self_gravity_rhs_" : "";
          minimum_degree = prm.get_integer("Minimum spherical harmonic degree");
          maximum_degree = prm.get_integer("Maximum spherical harmonic degree");
          density_above = prm.get_double("Surface density above");
          density_below = prm.get_double("CMB density below");
          AssertThrow(minimum_degree >= 2 && minimum_degree <= maximum_degree,
                      ExcMessage("The self-gravitating geoid requires 2 <= minimum degree <= maximum degree."));
          const Postprocess::SphericalHarmonicCoefficients layout(minimum_degree,
                                                                  maximum_degree);
          const unsigned int count = layout.size();
          const std::array<const char *, 4> names = {{"surface topography", "CMB topography",
              "surface geoid", "CMB geoid"
            }
          };
          for (unsigned int field = 0; field < names.size(); ++field)
            {
              const std::vector<double> observed_cosine =
                Utilities::string_to_double(Utilities::split_string_list(
                                              prm.get("Observed " + std::string(names[field])
                                                      + " cosine coefficients")));
              const std::vector<double> observed_sine =
                Utilities::string_to_double(Utilities::split_string_list(
                                              prm.get("Observed " + std::string(names[field])
                                                      + " sine coefficients")));
              AssertThrow(observed_cosine.size() == count
                          && observed_sine.size() == count,
                          ExcMessage("Every coupled self-gravity observed coefficient list must contain exactly "
                                     + std::to_string(count) + " entries."));
              observed_coefficients[field].reinit(minimum_degree, maximum_degree);
              observed_coefficients[field].set_coefficients(observed_cosine,
                                                            observed_sine);
            }
          const std::string weight_string = prm.get("Coefficient weights");
          write_coefficients = prm.get_bool("Write predicted coefficients");
          const auto factors = Utilities::string_to_double(Utilities::split_string_list(prm.get("Field weights")));
          const auto common = weight_string.empty() ? std::vector<double>(count,1.0)
                              : Utilities::string_to_double(Utilities::split_string_list(weight_string));
          AssertThrow(common.size()==count && factors.size()==weights.size(),
                      ExcMessage("Invalid self-gravity coefficient or field weight count."));
          for (unsigned int k=0;k<weights.size();++k)
            {
              weights[k]=common;
              for (double &w:weights[k])
                {
                  AssertThrow(w>=0 && factors[k]>=0 && std::isfinite(w*factors[k]),
                              ExcMessage("Expected finite nonnegative self-gravity weights."));
                  w*=factors[k];
                }
            }
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();
    }
  }
}

namespace aspect
{
  namespace Adjoint
  {
    ASPECT_REGISTER_ADJOINT_OBJECTIVE(SelfGravitatingGeoidObjective,
                                      "self-gravitating geoid",
                                      "Coupled self-gravitating geoid objective with top/CMB CBF stress, "
                                      "density-moment, physical Stokes, and boundary-mean density matrix terms. "
                                      "It excludes gravity, geometry, and external-density matrix derivatives.")
  }
}
