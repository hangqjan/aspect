/*
  Copyright (C) 2026 by the ASPECT authors.

  This file is part of ASPECT.
*/

#ifndef aspect_cookbooks_radial_viscosity_inversion_tomography_radial_viscosity_h
#define aspect_cookbooks_radial_viscosity_inversion_tomography_radial_viscosity_h

#include <aspect/material_model/interface.h>
#include <aspect/adjoint/optimization/viscosity_control_interface.h>
#include <aspect/initial_temperature/lithosphere_mask.h>
#include <aspect/simulator_access.h>
#include <aspect/structured_data.h>

namespace aspect
{
  namespace MaterialModel
  {
    /**
     * An incompressible, Newtonian material model for instantaneous tomography
     * inversions. A static compositional field named ``vs_anomaly'' contains
     * delta(ln Vs). It drives density directly and drives a prescribed
     * temperature used solely for the viscosity law.  An optional second
     * static field named ``density_correction'' is an additive density
     * perturbation in kg/m^3.  It deliberately has no temperature or
     * viscosity path, which makes it suitable for a density-only inversion
     * with a frozen tomographic viscosity structure.
     *
     * An optional lithospheric density parameterization modifies the raw
     * tomography-derived density anomaly in a fixed spatial mask M:
     * delta_rho = [1 + (a-1) M] delta_rho_tomo + M b + delta_rho_control.
     * The mask combines a LAB-based vertical weight with a global or
     * file-based geographic weight. It affects density only.
     */
    template <int dim>
    class TomographyRadialViscosity : public Interface<dim>,
      public ::aspect::SimulatorAccess<dim>,
      public ::aspect::Adjoint::ViscosityControlInterface<dim>
    {
      public:
        void initialize() override;

        void evaluate(const MaterialModelInputs<dim> &in,
                      MaterialModelOutputs<dim> &out) const override;

        bool is_compressible() const override;

        static void declare_parameters(ParameterHandler &prm);
        void parse_parameters(ParameterHandler &prm) override;

        void create_additional_named_outputs(MaterialModelOutputs<dim> &out) const override;

        unsigned int n_viscosity_controls() const override;
        std::vector<std::string> viscosity_control_names() const override;
        std::vector<double> viscosity_controls() const override;
        void set_viscosity_controls(const std::vector<double> &controls) override;
        void viscosity_control_derivatives(
          const MaterialModelInputs<dim> &in,
          const MaterialModelOutputs<dim> &out,
          std::vector<std::vector<double>> &derivatives) const override;
        unsigned int clipped_viscosity_control_points() const override;

      private:
        double scaling_value(const Utilities::AsciiDataProfile<dim> &profile,
                             const unsigned int column,
                             const double depth,
                             const std::string &profile_name) const;

        double tomography_weight(const double depth) const;
        double lithosphere_density_mask(const Point<dim> &position,
                                        const double depth) const;
        double geographic_mask_weight(const Point<dim> &position) const;
        unsigned int layer_index(const double depth) const;
        double tomographic_temperature(const double depth,
                                       const double delta_ln_vs,
                                       const double reference_temperature_at_point) const;

        unsigned int vs_anomaly_index = numbers::invalid_unsigned_int;
        unsigned int density_correction_index = numbers::invalid_unsigned_int;
        unsigned int density_scaling_index = numbers::invalid_unsigned_int;
        unsigned int temperature_scaling_index = numbers::invalid_unsigned_int;

        Utilities::AsciiDataProfile<dim> density_scaling_profile;
        Utilities::AsciiDataProfile<dim> temperature_scaling_profile;
        InitialTemperature::LABDepth::LABDepthLookup<dim> lab_depth_lookup;
        Utilities::StructuredDataLookup<2> geographic_mask_lookup{1, 1.0};

        std::vector<double> density_profile_coordinates;
        std::vector<double> temperature_profile_coordinates;
        std::vector<double> layer_boundary_depths;
        std::vector<double> layer_log10_reference_viscosities;

        double reference_density = 3300.0;
        double tomography_density_anomaly_multiplier = 1.0;
        double reference_temperature = 1600.0;
        bool use_adiabatic_reference_temperature = false;
        double minimum_tomographic_temperature = 273.0;
        double tomography_transition_depth = 300e3;
        double tomography_transition_width = 20e3;
        bool use_tomographic_viscosity_anomalies = true;
        double maximum_tomographic_viscosity_contrast = 1e3;
        double reference_specific_heat = 1250.0;
        double thermal_conductivity = 4.0;
        double diffusion_activation_energy = 300e3;
        double minimum_viscosity = 1e18;
        double maximum_viscosity = 1e24;
        bool clamp_scaling_profiles = false;
        bool use_density_correction_field = false;
        bool use_lithosphere_density_parameterization = false;
        bool use_file_geographic_mask = false;
        double maximum_density_modification_depth = 0.0;
        double density_mask_transition_width = 20e3;
        double tomography_retention_factor = 1.0;
        double replacement_density_anomaly = 0.0;
        std::string geographic_mask_data_directory;
        std::string geographic_mask_file_name;
        mutable unsigned int clipped_control_points = 0;
    };
  }
}

#endif
