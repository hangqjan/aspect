#!/usr/bin/env python3
"""Convert LLNL delta(ln Vs) data into a terminal temperature observation.

The conversion exactly follows the temperature branch of
TomographyRadialViscosity used by the 28-layer Steinberger EGM08 case.  The
result is ASPECT structured data and is intentionally independent of the
forward model: the time-dependent adjoint case has no compositional field and
does not load the tomography material-model plugin.
"""

from __future__ import annotations

import argparse
import bisect
from pathlib import Path


DEFAULT_VS = Path("/home/bbkhangq/softwares/aspect_radial_viscosity_inversion/"
                  "cookbooks/radial_viscosity_inversion/input_data/"
                  "LLNL_vs_anomaly_surface_extended.txt")
DEFAULT_SCALING = Path("/home/bbkhangq/softwares/aspect_hang/"
                       "cookbooks/tomography_based_plate_motions/input_data/"
                       "dT_vs_scaling.txt")
STEINBERGER_SURFACE_TEMPERATURE = 285.0
STEINBERGER_CMB_TEMPERATURE = 3500.0


def read_scaling(path: Path) -> tuple[list[float], list[float]]:
    depths: list[float] = []
    values: list[float] = []
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("depth"):
            continue
        fields = stripped.split()
        depths.append(float(fields[0]))
        values.append(float(fields[1]))
    if len(depths) < 2 or any(right <= left for left, right in zip(depths, depths[1:])):
        raise ValueError(f"{path} must contain strictly increasing depth samples")
    return depths, values


def interpolated_clamped(depth: float, depths: list[float], values: list[float]) -> float:
    if depth <= depths[0]:
        return values[0]
    if depth >= depths[-1]:
        return values[-1]
    upper = bisect.bisect_right(depths, depth)
    lower = upper - 1
    fraction = (depth - depths[lower]) / (depths[upper] - depths[lower])
    return values[lower] + fraction * (values[upper] - values[lower])


def steinberger_reference_temperature(depth: float) -> float:
    """The adiabatic profile selected by the cited r5 EGM08 case."""
    import math

    adiabatic = lambda z: 1613.0 * math.exp(2.4e-7 * z)
    if depth < 100e3:
        return (STEINBERGER_SURFACE_TEMPERATURE
                + depth / 100e3
                * (adiabatic(100e3) - STEINBERGER_SURFACE_TEMPERATURE))
    if depth > 2690e3:
        return (adiabatic(2690e3)
                + (depth - 2690e3) / 200e3
                * (STEINBERGER_CMB_TEMPERATURE - adiabatic(2690e3)))
    return adiabatic(depth)


def initial_temperature_reference(depth: float, surface_temperature: float,
                                  mantle_temperature: float,
                                  lithosphere_thickness: float,
                                  cmb_temperature: float | None = None,
                                  cmb_tbl_thickness: float = 0.0,
                                  mantle_thickness: float = 2886e3) -> float:
    """Reference profile used by the forward initial-temperature function.

    When cmb_temperature and cmb_tbl_thickness > 0 are provided, includes a
    linear bottom thermal boundary layer ramping from mantle_temperature to
    cmb_temperature over the bottom cmb_tbl_thickness of the mantle, matching
    the forward model's inner Dirichlet boundary condition.
    """
    if depth < lithosphere_thickness:
        return (surface_temperature
                + (mantle_temperature - surface_temperature)
                * depth / lithosphere_thickness)
    if cmb_temperature is not None and cmb_tbl_thickness > 0.0:
        cmb_start = mantle_thickness - cmb_tbl_thickness
        if depth > cmb_start:
            frac = min(1.0, (depth - cmb_start) / cmb_tbl_thickness)
            return mantle_temperature + (cmb_temperature - mantle_temperature) * frac
    return mantle_temperature


def convert(source: Path, scaling: Path, output: Path,
            outer_radius: float, inner_radius: float, transition_depth: float,
            transition_width: float, minimum_temperature: float,
            maximum_temperature: float | None, reference_profile: str,
            surface_temperature: float, mantle_temperature: float,
            lithosphere_thickness: float,
            cmb_temperature: float | None, cmb_tbl_thickness: float) -> None:
    import math

    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing observation: {output}")
    if mantle_temperature <= surface_temperature:
        raise ValueError("Mantle temperature must be greater than surface temperature")
    if lithosphere_thickness <= 0.0:
        raise ValueError("Lithosphere thickness must be positive")
    if maximum_temperature is not None and maximum_temperature < minimum_temperature:
        raise ValueError("Maximum temperature must not be less than minimum temperature")
    depths, scalings = read_scaling(scaling)
    source_lines = source.read_text().splitlines()
    points = next((line for line in source_lines if line.startswith("# POINTS:")), None)
    if points is None:
        raise ValueError(f"{source} lacks the required '# POINTS:' metadata")

    output.parent.mkdir(parents=True, exist_ok=True)
    minimum_seen = float("inf")
    maximum_seen = float("-inf")
    count = 0
    lower_clipped = 0
    upper_clipped = 0
    with output.open("x") as handle:
        handle.write("# Terminal temperature target generated from LLNL delta(ln Vs).\n")
        if reference_profile == "steinberger":
            handle.write("# Steinberger adiabatic reference profile with unscaled dT/dlnVs.\n")
        else:
            cmb_note = (
                f", and linear bottom TBL over {cmb_tbl_thickness / 1e3:g} km to {cmb_temperature:g} K"
                if (cmb_temperature is not None and cmb_tbl_thickness > 0.0)
                else ", then constant"
            )
            handle.write("# Initial-temperature reference: "
                         f"{surface_temperature:g} K at the surface, linear through "
                         f"{lithosphere_thickness / 1e3:g} km to "
                         f"{mantle_temperature:g} K{cmb_note}; "
                         "unscaled Steinberger dT/dlnVs.\n")
        clip_text = (f"{minimum_temperature:g} <= T <= {maximum_temperature:g} K"
                     if maximum_temperature is not None
                     else f"T >= {minimum_temperature:g} K")
        handle.write("# 300 km / 20 km shallow mask, endpoint-clamped dT/dlnVs, and "
                     f"{clip_text}.\n")
        handle.write(points + "\n")
        handle.write("r phi theta temperature\n")
        for line in source_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("r phi theta"):
                continue
            radius, phi, theta, delta_ln_vs = map(float, stripped.split()[:4])
            depth = outer_radius - radius
            mask = 1.0 / (1.0 + math.exp((transition_depth - depth) / transition_width))
            if reference_profile == "steinberger":
                reference_temperature = steinberger_reference_temperature(depth)
            else:
                reference_temperature = initial_temperature_reference(
                    depth, surface_temperature, mantle_temperature, lithosphere_thickness,
                    cmb_temperature=cmb_temperature, cmb_tbl_thickness=cmb_tbl_thickness,
                    mantle_thickness=(outer_radius - inner_radius))
            temperature = (reference_temperature + mask * delta_ln_vs
                           * interpolated_clamped(depth, depths, scalings))
            if temperature < minimum_temperature:
                temperature = minimum_temperature
                lower_clipped += 1
            if maximum_temperature is not None and temperature > maximum_temperature:
                temperature = maximum_temperature
                upper_clipped += 1
            handle.write(f"{radius:.12g} {phi:.12g} {theta:.12g} {temperature:.12g}\n")
            minimum_seen = min(minimum_seen, temperature)
            maximum_seen = max(maximum_seen, temperature)
            count += 1
    print(f"wrote {output} ({count} nodes; temperature range "
          f"{minimum_seen:.6g}..{maximum_seen:.6g} K; "
          f"lower/upper clipped={lower_clipped}/{upper_clipped})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vs-data", type=Path, default=DEFAULT_VS)
    parser.add_argument("--temperature-scaling", type=Path, default=DEFAULT_SCALING)
    parser.add_argument("--outer-radius", type=float, default=6371e3)
    parser.add_argument("--inner-radius", type=float, default=3485e3)
    parser.add_argument("--transition-depth", type=float, default=300e3)
    parser.add_argument("--transition-width", type=float, default=20e3)
    parser.add_argument("--minimum-temperature", type=float, default=273.0)
    parser.add_argument("--maximum-temperature", type=float)
    parser.add_argument("--reference-profile", choices=("steinberger", "initial-temperature"),
                        default="steinberger")
    parser.add_argument("--surface-temperature", type=float, default=273.15,
                        help="Surface temperature for the initial-temperature reference profile.")
    parser.add_argument("--mantle-temperature", type=float, default=1273.15,
                        help="Sub-lithospheric temperature for the initial-temperature reference profile.")
    parser.add_argument("--lithosphere-thickness", type=float, default=100e3,
                        help="Linear-ramp thickness for the initial-temperature reference profile.")
    parser.add_argument("--cmb-temperature", type=float, default=None,
                        help="Optional CMB temperature for a matching bottom thermal boundary layer.")
    parser.add_argument("--cmb-tbl-thickness", type=float, default=0.0,
                        help="Thickness (m) of optional bottom thermal boundary layer at the CMB.")
    args = parser.parse_args()
    convert(args.vs_data, args.temperature_scaling, args.output, args.outer_radius,
            args.inner_radius, args.transition_depth,
            args.transition_width, args.minimum_temperature,
            args.maximum_temperature, args.reference_profile, args.surface_temperature,
            args.mantle_temperature, args.lithosphere_thickness,
            args.cmb_temperature, args.cmb_tbl_thickness)


if __name__ == "__main__":
    main()
