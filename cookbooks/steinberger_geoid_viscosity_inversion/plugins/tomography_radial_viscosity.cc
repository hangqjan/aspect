/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.
*/

#include "tomography_radial_viscosity.h"

#include <aspect/adiabatic_conditions/interface.h>

#include <aspect/geometry_model/interface.h>
#include <aspect/material_model/interface.h>

#include <algorithm>
#include <cmath>

namespace aspect
{
  namespace MaterialModel
  {
    namespace
    {
      constexpr double gas_constant = 8.31446261815324;
    }

    template <int dim>
    void
    TomographyRadialViscosity<dim>::initialize()
    {
      density_scaling_profile.initialize(this->get_mpi_communicator());
      temperature_scaling_profile.initialize(this->get_mpi_communicator());
      density_scaling_index = density_scaling_profile.get_column_index_from_name("density_scaling");
      temperature_scaling_index = temperature_scaling_profile.get_column_index_from_name("temperature_scaling");
      density_profile_coordinates = density_scaling_profile.get_interpolation_point_coordinates();
      temperature_profile_coordinates = temperature_scaling_profile.get_interpolation_point_coordinates();
      vs_anomaly_index = this->introspection().compositional_index_for_name("vs_anomaly");
      if (use_density_correction_field)
        density_correction_index =
          this->introspection().compositional_index_for_name("density_correction");
      if (use_lithosphere_density_parameterization)
        {
          lab_depth_lookup.initialize();
          if (use_file_geographic_mask)
            {
              const std::string filename = geographic_mask_data_directory
                                           + geographic_mask_file_name;
              this->get_pcout() << "   Loading geographic mask lookup file "
                                << filename << '.' << std::endl;
              geographic_mask_lookup.load_file(filename, this->get_mpi_communicator());
            }
        }
    }

    template <int dim>
    double
    TomographyRadialViscosity<dim>::scaling_value(
      const Utilities::AsciiDataProfile<dim> &profile,
      const unsigned int column,
      const double depth,
      const std::string &profile_name) const
    {
      const std::vector<double> &coordinates =
        (&profile == &density_scaling_profile ? density_profile_coordinates : temperature_profile_coordinates);
      AssertThrow(!coordinates.empty(), ExcInternalError());

      if (depth < coordinates.front() || depth > coordinates.back())
        {
          AssertThrow(clamp_scaling_profiles,
                      ExcMessage("Depth " + std::to_string(depth) + " m is outside the "
                                 + profile_name + " profile range ["
                                 + std::to_string(coordinates.front()) + ", "
                                 + std::to_string(coordinates.back()) + "] m. "
                                 "Set 'Clamp scaling profiles at endpoints = true' only for an "
                                 "explicit endpoint-extension experiment."));
        }

      return profile.get_data_component(Point<1>(std::max(coordinates.front(),
                                                           std::min(depth, coordinates.back()))),
                                        column);
    }

    template <int dim>
    double
    TomographyRadialViscosity<dim>::tomography_weight(const double depth) const
    {
      // This is the uppermost-mantle transition used in the original
      // tomography_based_plate_motions plugin: 0 above the shallow reference
      // model and 1 in the tomography-controlled mantle.
      return 1.0 / (1.0 + std::exp((tomography_transition_depth - depth)
                                   / tomography_transition_width));
    }



    template <int dim>
    double
    TomographyRadialViscosity<dim>::geographic_mask_weight(const Point<dim> &position) const
    {
      if (!use_file_geographic_mask)
        return 1.0;

      AssertThrow(dim == 3, ExcNotImplemented());
      const std::array<double, dim> spherical_coordinates =
        Utilities::Coordinates::cartesian_to_spherical_coordinates<dim>(position);
      const Point<2> phi_theta(spherical_coordinates[1], spherical_coordinates[2]);
      const double weight = geographic_mask_lookup.get_data(phi_theta, 0);
      AssertThrow(weight >= -1e-8 && weight <= 1.0 + 1e-8,
                  ExcMessage("Geographic mask values must lie in [0,1]."));
      return std::max(0.0, std::min(1.0, weight));
    }



    template <int dim>
    double
    TomographyRadialViscosity<dim>::lithosphere_density_mask(const Point<dim> &position,
                                                               const double depth) const
    {
      const double lab_depth = lab_depth_lookup.get_lab_depth(position);
      const double effective_depth =
        (maximum_density_modification_depth > 0.0
         ? std::min(lab_depth, maximum_density_modification_depth)
         : lab_depth);
      const double vertical_weight =
        0.5 * (1.0 - std::tanh((depth - effective_depth)
                               / density_mask_transition_width));
      return geographic_mask_weight(position) * vertical_weight;
    }

    template <int dim>
    unsigned int
    TomographyRadialViscosity<dim>::layer_index(const double depth) const
    {
      return std::distance(layer_boundary_depths.begin(),
                           std::upper_bound(layer_boundary_depths.begin(),
                                            layer_boundary_depths.end(), depth));
    }

    template <int dim>
    double
    TomographyRadialViscosity<dim>::tomographic_temperature(const double depth,
                                                             const double delta_ln_vs,
                                                             const double reference_temperature_at_point) const
    {
      const double unconstrained_temperature =
        reference_temperature_at_point
        + tomography_weight(depth) * delta_ln_vs
        * scaling_value(temperature_scaling_profile,
                        temperature_scaling_index,
                        depth,
                        "temperature velocity scaling");
      return std::max(minimum_tomographic_temperature, unconstrained_temperature);
    }

    template <int dim>
    void
    TomographyRadialViscosity<dim>::evaluate(const MaterialModelInputs<dim> &in,
                                               MaterialModelOutputs<dim> &out) const
    {
      const std::shared_ptr<PrescribedTemperatureOutputs<dim>> prescribed_temperature =
        out.template get_additional_output_object<PrescribedTemperatureOutputs<dim>>();

      for (unsigned int q = 0; q < in.n_evaluation_points(); ++q)
        {
          const double depth = this->get_geometry_model().depth(in.position[q]);
          const double delta_ln_vs = in.composition[q][vs_anomaly_index];
          const double density_scaling = scaling_value(density_scaling_profile,
                                                        density_scaling_index,
                                                        depth,
                                                        "density velocity scaling");
          // The direct density conversion deliberately remains independent of
          // temperature. The reference temperature is used only to normalize
          // the lateral Arrhenius viscosity factor.
          const double reference_temperature_at_point =
            (use_adiabatic_reference_temperature
             ? this->get_adiabatic_conditions().temperature(in.position[q])
             : reference_temperature);
          const double tomography_temperature = tomographic_temperature(depth,
                                                                         delta_ln_vs,
                                                                         reference_temperature_at_point);
          const double eta_reference =
            std::pow(10.0, layer_log10_reference_viscosities[layer_index(depth)]);
          double viscosity = eta_reference;
          if (use_tomographic_viscosity_anomalies)
            {
              const double thermal_factor =
                std::exp(diffusion_activation_energy / gas_constant
                         * (1.0 / tomography_temperature
                            - 1.0 / reference_temperature_at_point));
              viscosity = eta_reference * thermal_factor;

              // Bound the anomaly relative to its layer reference viscosity,
              // not merely with global absolute limits. This preserves the
              // q_i control while keeping the Stokes system solvable.
              viscosity = std::max(eta_reference / maximum_tomographic_viscosity_contrast,
                                   std::min(eta_reference * maximum_tomographic_viscosity_contrast,
                                            viscosity));
            }

          out.viscosities[q] = std::max(minimum_viscosity,
                                        std::min(maximum_viscosity, viscosity));
          // With the lithosphere parameterization active, do not apply the
          // legacy global shallow-depth cutoff as well: M is the sole density
          // mask. The temperature and viscosity pathways retain their own
          // existing tomography transition.
          const double raw_tomography_density_anomaly =
            reference_density * tomography_density_anomaly_multiplier
            * density_scaling * delta_ln_vs;
          const double lithosphere_mask =
            (use_lithosphere_density_parameterization
             ? lithosphere_density_mask(in.position[q], depth)
             : 0.0);
          const double density_anomaly =
            (use_lithosphere_density_parameterization
             ? (1.0 + (tomography_retention_factor - 1.0)
                * lithosphere_mask)
               * raw_tomography_density_anomaly
               + lithosphere_mask * replacement_density_anomaly
             : tomography_weight(depth) * raw_tomography_density_anomaly);
          out.densities[q] = reference_density + density_anomaly
                             + (use_density_correction_field
                                ? in.composition[q][density_correction_index]
                                : 0.0);
          out.thermal_expansion_coefficients[q] = 0.0;
          out.compressibilities[q] = 0.0;
          out.specific_heat[q] = reference_specific_heat;
          out.thermal_conductivities[q] = thermal_conductivity;
          out.entropy_derivative_pressure[q] = 0.0;
          out.entropy_derivative_temperature[q] = 0.0;

          for (unsigned int c = 0; c < in.composition[q].size(); ++c)
            out.reaction_terms[q][c] = 0.0;

          if (prescribed_temperature != nullptr)
            prescribed_temperature->prescribed_temperature_outputs[q] = tomography_temperature;
        }
    }

    template <int dim>
    bool
    TomographyRadialViscosity<dim>::is_compressible() const
    {
      return false;
    }



    template <int dim>
    unsigned int
    TomographyRadialViscosity<dim>::n_viscosity_controls() const
    {
      return layer_log10_reference_viscosities.size();
    }



    template <int dim>
    std::vector<std::string>
    TomographyRadialViscosity<dim>::viscosity_control_names() const
    {
      std::vector<std::string> names;
      names.reserve(n_viscosity_controls());
      for (unsigned int i = 0; i < n_viscosity_controls(); ++i)
        names.push_back("log10 reference viscosity layer " + std::to_string(i));
      return names;
    }



    template <int dim>
    std::vector<double>
    TomographyRadialViscosity<dim>::viscosity_controls() const
    {
      return layer_log10_reference_viscosities;
    }



    template <int dim>
    void
    TomographyRadialViscosity<dim>::set_viscosity_controls(const std::vector<double> &controls)
    {
      AssertThrow(controls.size() == n_viscosity_controls(),
                  ExcMessage("The scalar-viscosity control vector has the wrong length."));
      layer_log10_reference_viscosities = controls;
      clipped_control_points = 0;
    }



    template <int dim>
    void
    TomographyRadialViscosity<dim>::viscosity_control_derivatives(
      const MaterialModelInputs<dim> &in,
      const MaterialModelOutputs<dim> &out,
      std::vector<std::vector<double>> &derivatives) const
    {
      derivatives.assign(n_viscosity_controls(),
                         std::vector<double>(in.n_evaluation_points(), 0.0));
      for (unsigned int q = 0; q < in.n_evaluation_points(); ++q)
        {
          const double depth = this->get_geometry_model().depth(in.position[q]);
          const unsigned int control = layer_index(depth);
          const double delta_ln_vs = in.composition[q][vs_anomaly_index];
          const double eta_reference = std::pow(10.0, layer_log10_reference_viscosities[control]);
          const double reference_temperature_at_point =
            (use_adiabatic_reference_temperature
             ? this->get_adiabatic_conditions().temperature(in.position[q])
             : reference_temperature);
          const double tomography_temperature = tomographic_temperature(depth,
                                                                         delta_ln_vs,
                                                                         reference_temperature_at_point);
          double unconstrained_viscosity = eta_reference;
          if (use_tomographic_viscosity_anomalies)
            {
              unconstrained_viscosity *=
                std::exp(diffusion_activation_energy / gas_constant
                         * (1.0 / tomography_temperature
                            - 1.0 / reference_temperature_at_point));
              unconstrained_viscosity =
                std::max(eta_reference / maximum_tomographic_viscosity_contrast,
                         std::min(eta_reference * maximum_tomographic_viscosity_contrast,
                                  unconstrained_viscosity));
            }
          const bool absolute_cap_active =
            (unconstrained_viscosity <= minimum_viscosity
             || unconstrained_viscosity >= maximum_viscosity);
          if (absolute_cap_active)
            ++clipped_control_points;
          else
            {
              AssertThrow(std::abs(out.viscosities[q] - unconstrained_viscosity)
                          <= 1e-12 * std::max(1.0, unconstrained_viscosity),
                          ExcMessage("Scalar-viscosity derivative was evaluated with material outputs "
                                     "from a different control state."));
              derivatives[control][q] = std::log(10.0) * out.viscosities[q];
            }
        }
    }



    template <int dim>
    unsigned int
    TomographyRadialViscosity<dim>::clipped_viscosity_control_points() const
    {
      return clipped_control_points;
    }

    template <int dim>
    void
    TomographyRadialViscosity<dim>::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Material model");
      {
        prm.enter_subsection("Tomography radial viscosity");
        {
          prm.declare_entry("Reference density", "3300", Patterns::Double(0),
                            "Constant density reference for the direct Vs-to-density mapping. Units: kg/m^3.");
          prm.declare_entry("Tomography density anomaly multiplier", "1", Patterns::Double(0),
                            "Multiplier for the direct tomography density anomaly. A value of one "
                            "uses the standard rho_bar*w(z)*s_rho(z)*delta(ln Vs) conversion; zero "
                            "removes only that direct density anomaly while retaining the tomographic "
                            "temperature and viscosity paths. This is useful for density-field inversion "
                            "experiments initialized from the radial reference density.");
          prm.declare_entry("Reference temperature", "1600", Patterns::Double(0),
                            "Temperature at zero Vs anomaly when Use adiabatic reference temperature is false. Units: K.");
          prm.declare_entry("Use adiabatic reference temperature", "false", Patterns::Bool(),
                            "If true, use ASPECT's active Adiabatic conditions model as the "
                            "depth-dependent zero-anomaly temperature in the tomography-to-temperature "
                            "conversion and in the relative Arrhenius viscosity factor. This does not "
                            "alter the direct Vs-to-density conversion.");
          prm.declare_entry("Minimum tomographic temperature", "273", Patterns::Double(0),
                            "Lower bound applied to the Vs-derived temperature before it enters "
                            "the viscosity law. This keeps the direct all-depth mapping defined "
                            "where the tomography grid has nonphysical shallow anomalies. Units: K.");
          prm.declare_entry("Tomography transition depth", "300e3", Patterns::Double(0),
                            "Depth of the midpoint of the shallow-reference to tomography transition. "
                            "This uses the 300 km transition of tomography_based_plate_motions. Units: m.");
          prm.declare_entry("Tomography transition width", "20e3", Patterns::Double(0),
                            "Width of the logistic shallow-reference to tomography transition. "
                            "This uses the 20 km transition width of tomography_based_plate_motions. Units: m.");
          prm.declare_entry("Use tomographic viscosity anomalies", "true", Patterns::Bool(),
                            "If true, map the masked tomography temperature into the Newtonian viscosity. "
                            "If false, viscosity is exactly the layer reference value 10^q_i; density and "
                            "prescribed temperature still use tomography. Use false for the radial-viscosity "
                            "forward/adjoint baseline.");
          prm.declare_entry("Maximum tomographic viscosity contrast", "1e3", Patterns::Double(1),
                            "Maximum multiplicative viscosity anomaly relative to the local layer reference "
                            "viscosity when tomography anomalies are enabled. This is a symmetric cap in log "
                            "viscosity and is inactive when Use tomographic viscosity anomalies is false.");
          prm.declare_entry("Reference specific heat", "1250", Patterns::Double(0),
                            "Constant specific heat. Units: J/(kg K).");
          prm.declare_entry("Thermal conductivity", "4.0", Patterns::Double(0),
                            "Constant thermal conductivity. Units: W/(m K).");
          prm.declare_entry("Diffusion activation energy", "300e3", Patterns::Double(0),
                            "Activation energy E in eta/eta_ref=exp[E/R(1/T_tomo-1/T_ref)]. Units: J/mol.");
          prm.declare_entry("Layer boundary depths", "410e3, 660e3", Patterns::List(Patterns::Double(0)),
                            "Strictly increasing layer-boundary depths. Units: m.");
          prm.declare_entry("Layer log10 reference viscosities", "21, 21, 22", Patterns::List(Patterns::Double()),
                            "Control vector q_i=log10(eta_ref,i). It has one more entry than Layer boundary depths.");
          prm.declare_entry("Minimum viscosity", "1e18", Patterns::Double(0), "Viscosity lower bound. Units: Pa s.");
          prm.declare_entry("Maximum viscosity", "1e24", Patterns::Double(0), "Viscosity upper bound. Units: Pa s.");
          prm.declare_entry("Clamp scaling profiles at endpoints", "false", Patterns::Bool(),
                            "If false, fail outside a scaling profile. If true, use the nearest endpoint value; this is an explicit temporary policy for incomplete tomography scaling profiles.");
          prm.declare_entry("Use density correction field", "false", Patterns::Bool(),
                            "Use a second static compositional field named density_correction as an "
                            "additive density perturbation in kg/m^3. This field affects density "
                            "only: it does not enter the tomographic temperature or viscosity law. "
                            "Enable it for density-field inversion after the reference-viscosity "
                            "structure has been fixed.");

          prm.enter_subsection("Lithosphere density parameterization");
          {
            prm.declare_entry("Use lithosphere density parameterization", "false", Patterns::Bool(),
                              "If true, replace the historical global shallow-density transition by "
                              "an affine modification of the raw tomography density anomaly within "
                              "a fixed LAB-based mask. Temperature and viscosity remain on their "
                              "existing tomography paths.");
            prm.declare_entry("Maximum modification depth", "0", Patterns::Double(0),
                              "Maximum depth of the LAB-based density modification in m. A value of "
                              "zero means no additional depth cap, so the local LAB depth is used.");
            prm.declare_entry("Transition width", "20e3", Patterns::Double(0),
                              "Width w of the tanh mask. The 5--95 percent vertical transition is "
                              "approximately 2.944*w. Units: m.");
            prm.declare_entry("Tomography retention factor", "1", Patterns::Double(),
                              "a in delta_rho=[1+(a-1)M]delta_rho_tomo+M*b. Set 0 to replace, "
                              "1 to retain tomography, or an intermediate value for proportional compensation.");
            prm.declare_entry("Replacement density anomaly", "0", Patterns::Double(),
                              "Constant b added within the mask in kg/m^3. This is a net replacement "
                              "anomaly, not a separate thermal or chemical temperature contribution.");
            prm.declare_entry("Geographic mask source", "global", Patterns::Selection("global|file"),
                              "Use global for unit geographic weight, or file for a [0,1] spherical "
                              "surface mask. A file enables continent/craton masks without another LAB reader.");
            prm.declare_entry("Geographic mask data directory", "$ASPECT_SOURCE_DIR/data/initial-temperature/lithosphere-mask/",
                              Patterns::DirectoryName(),
                              "Directory containing the optional geographic mask file.");
            prm.declare_entry("Geographic mask file name", "geographic_mask.txt", Patterns::FileName(),
                              "Optional # POINTS surface grid with columns phi(rad), theta(rad), weight.");
            InitialTemperature::LABDepth::LABDepthLookup<dim>::declare_parameters(prm);
          }
          prm.leave_subsection();

          Utilities::AsciiDataProfile<dim>::declare_parameters(
            prm,
            "$ASPECT_SOURCE_DIR/cookbooks/tomography_based_plate_motions/input_data/",
            "rho_vs_scaling.txt",
            "Density velocity scaling");
          Utilities::AsciiDataProfile<dim>::declare_parameters(
            prm,
            "$ASPECT_SOURCE_DIR/cookbooks/tomography_based_plate_motions/input_data/",
            "dT_vs_scaling.txt",
            "Temperature velocity scaling");
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();
    }

    template <int dim>
    void
    TomographyRadialViscosity<dim>::parse_parameters(ParameterHandler &prm)
    {
      AssertThrow(this->introspection().compositional_name_exists("vs_anomaly"),
                  ExcMessage("Tomography radial viscosity requires one static compositional field named 'vs_anomaly'."));
      prm.enter_subsection("Material model");
      {
        prm.enter_subsection("Tomography radial viscosity");
        {
          reference_density = prm.get_double("Reference density");
          tomography_density_anomaly_multiplier = prm.get_double("Tomography density anomaly multiplier");
          reference_temperature = prm.get_double("Reference temperature");
          use_adiabatic_reference_temperature = prm.get_bool("Use adiabatic reference temperature");
          minimum_tomographic_temperature = prm.get_double("Minimum tomographic temperature");
          tomography_transition_depth = prm.get_double("Tomography transition depth");
          tomography_transition_width = prm.get_double("Tomography transition width");
          use_tomographic_viscosity_anomalies = prm.get_bool("Use tomographic viscosity anomalies");
          maximum_tomographic_viscosity_contrast = prm.get_double("Maximum tomographic viscosity contrast");
          reference_specific_heat = prm.get_double("Reference specific heat");
          thermal_conductivity = prm.get_double("Thermal conductivity");
          diffusion_activation_energy = prm.get_double("Diffusion activation energy");
          layer_boundary_depths = Utilities::string_to_double(Utilities::split_string_list(prm.get("Layer boundary depths")));
          layer_log10_reference_viscosities = Utilities::string_to_double(Utilities::split_string_list(prm.get("Layer log10 reference viscosities")));
          minimum_viscosity = prm.get_double("Minimum viscosity");
          maximum_viscosity = prm.get_double("Maximum viscosity");
          clamp_scaling_profiles = prm.get_bool("Clamp scaling profiles at endpoints");
          use_density_correction_field = prm.get_bool("Use density correction field");
          density_scaling_profile.parse_parameters(prm, "Density velocity scaling");
          temperature_scaling_profile.parse_parameters(prm, "Temperature velocity scaling");

          prm.enter_subsection("Lithosphere density parameterization");
          {
            use_lithosphere_density_parameterization =
              prm.get_bool("Use lithosphere density parameterization");
            maximum_density_modification_depth = prm.get_double("Maximum modification depth");
            density_mask_transition_width = prm.get_double("Transition width");
            tomography_retention_factor = prm.get_double("Tomography retention factor");
            replacement_density_anomaly = prm.get_double("Replacement density anomaly");
            use_file_geographic_mask = (prm.get("Geographic mask source") == "file");
            geographic_mask_data_directory =
              Utilities::expand_ASPECT_SOURCE_DIR(prm.get("Geographic mask data directory"));
            geographic_mask_file_name = prm.get("Geographic mask file name");
            if (use_lithosphere_density_parameterization)
              {
                AssertThrow(dim == 3,
                            ExcMessage("The lithosphere density parameterization is only available in 3d."));
                AssertThrow(density_mask_transition_width > 0.0,
                            ExcMessage("Lithosphere density-mask transition width must be strictly positive."));
                lab_depth_lookup.initialize_simulator(this->get_simulator());
                lab_depth_lookup.parse_parameters(prm);
              }
          }
          prm.leave_subsection();
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();

      AssertThrow(!use_density_correction_field
                  || this->introspection().compositional_name_exists("density_correction"),
                  ExcMessage("Use density correction field requires a second static compositional "
                             "field named 'density_correction'."));

      AssertThrow(layer_log10_reference_viscosities.size() == layer_boundary_depths.size() + 1,
                  ExcMessage("Layer log10 reference viscosities must contain exactly one more entry than Layer boundary depths."));
      AssertThrow(std::is_sorted(layer_boundary_depths.begin(), layer_boundary_depths.end())
                  && std::adjacent_find(layer_boundary_depths.begin(), layer_boundary_depths.end(),
                                        std::greater_equal<double>()) == layer_boundary_depths.end(),
                  ExcMessage("Layer boundary depths must be strictly increasing."));
      AssertThrow(minimum_viscosity <= maximum_viscosity,
                  ExcMessage("Minimum viscosity must not exceed Maximum viscosity."));
      AssertThrow(tomography_transition_width > 0.0,
                  ExcMessage("Tomography transition width must be strictly positive."));

      this->model_dependence.viscosity = NonlinearDependence::compositional_fields;
      this->model_dependence.density = NonlinearDependence::compositional_fields;
      this->model_dependence.compressibility = NonlinearDependence::none;
      this->model_dependence.specific_heat = NonlinearDependence::none;
      this->model_dependence.thermal_conductivity = NonlinearDependence::none;
    }

    template <int dim>
    void
    TomographyRadialViscosity<dim>::create_additional_named_outputs(MaterialModelOutputs<dim> &out) const
    {
      if (this->get_parameters().temperature_method == Parameters<dim>::AdvectionFieldMethod::prescribed_field
          && !out.template has_additional_output_object<PrescribedTemperatureOutputs<dim>>())
        out.additional_outputs.push_back(
          std::make_unique<PrescribedTemperatureOutputs<dim>>(out.n_evaluation_points()));
    }

    ASPECT_REGISTER_MATERIAL_MODEL(TomographyRadialViscosity,
                                   "tomography radial viscosity",
                                   "An incompressible instantaneous-inversion material model. It maps a static "
                                   "delta(ln Vs) compositional field directly to density and maps it to a "
                                   "prescribed temperature used in a Newtonian diffusion-viscosity law. "
                                   "Reference viscosities are the layerwise log10 controls q_i.")
  }
}
