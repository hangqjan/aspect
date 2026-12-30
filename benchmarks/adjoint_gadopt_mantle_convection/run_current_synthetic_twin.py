#!/usr/bin/env python3
"""Run a staged current-code ten-step TD-GADOPT synthetic-twin qualification.

This produces a fresh reference trajectory with the current ASPECT binary,
converts its terminal Q1 temperature to ASPECT structured data, and evaluates
either the independent Taylor check or a 12-iteration L-BFGS solve against
that target. The optional temperature-viscosity stage changes only the
otherwise constant simple-model viscosity into a smooth function of
temperature, exercising the T -> eta(T) -> Stokes -> T adjoint path. The
temperature-viscosity-entropy-viscosity stage additionally makes entropy
viscosity active in the temperature equation. The final staged variant also
adds a nonzero, time-dependent, tangential top-boundary velocity.
No retained compatibility executable or retired G-ADOPT diagnostic hook is
used.  The generated files live only below --work-dir.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCHMARK_DIR / "analysis"))
from vtk_io import scalar_grid  # noqa: E402


def run(command: list[str], *, cwd: Path, log: Path) -> None:
    """Run one command and retain its complete combined transcript."""
    completed = subprocess.run(command, cwd=cwd, text=True,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, check=False)
    log.write_text(completed.stdout)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed ({completed.returncode}): {' '.join(command)}\\n"
                           f"see {log}")


def write_structured_temperature(path: Path, x_values, y_values, grid) -> None:
    """Write the named structured-data form required by terminal observations."""
    with path.open("w") as output:
        output.write(f"# POINTS: {len(x_values)} {len(y_values)}\n")
        output.write("x y temperature\n")
        for j, y in enumerate(y_values):
            for i, x in enumerate(x_values):
                output.write(f"{float(x):.17g} {float(y):.17g} {float(grid[j, i]):.17g}\n")


def write_initial_temperature(path: Path, x_values, y_values, grid) -> None:
    """Write the legacy AsciiDataInitial column declaration expected for T."""
    with path.open("w") as output:
        output.write(f"# POINTS: {len(x_values)} {len(y_values)}\n")
        output.write("# x y T\n")
        for j, y in enumerate(y_values):
            for i, x in enumerate(x_values):
                output.write(f"{float(x):.17g} {float(y):.17g} {float(grid[j, i]):.17g}\n")


def write_initial_fields(data_dir: Path, resolution: int = 32) -> None:
    """Materialize the documented G-ADOPT profile and the anomaly-free guess."""
    coordinates = [index / resolution for index in range(resolution + 1)]
    truth = []
    guess = []
    for y in coordinates:
        background = 0.5 * (math.erf((1.0 - y) * 3.0) + math.erf(-3.0 * y) + 1.0)
        truth_row = []
        guess_row = []
        for x in coordinates:
            anomaly = 0.1 * math.exp(-0.5 * ((x - 0.5) ** 2 + (y - 0.2) ** 2) / 0.1 ** 2)
            truth_row.append(background + anomaly)
            guess_row.append(background)
        truth.append(truth_row)
        guess.append(guess_row)

    import numpy as np
    write_initial_temperature(data_dir / "truth_initial_temperature.txt",
                              coordinates, coordinates, np.asarray(truth))
    write_initial_temperature(data_dir / "initial_guess_temperature.txt",
                              coordinates, coordinates, np.asarray(guess))


def materialize_template(template: Path, destination: Path, work_dir: Path) -> None:
    text = template.read_text()
    if "__GADOPT_WORK_DIR__" not in text:
        raise RuntimeError(f"missing work-directory placeholder in {template}")
    destination.write_text(text.replace("__GADOPT_WORK_DIR__", str(work_dir)))


def append_stage_override(input_file: Path, stage: str) -> None:
    """Append one deliberately isolated physics change to a generated input."""
    if stage == "constant-viscosity":
        return
    if stage not in ("temperature-viscosity",
                     "temperature-viscosity-entropy-viscosity",
                     "temperature-viscosity-entropy-viscosity-time-dependent-boundary"):
        raise RuntimeError(f"unsupported synthetic-twin stage: {stage}")

    # The reference model has T0=0, which intentionally disables simple-model
    # thermal viscosity. Set T0=1 and beta=2 while leaving every other
    # G-ADOPT physical coefficient unchanged. Over T in [0,1], this supplies
    # a smooth, unsaturated factor from exp(2) to 1.
    override = (
        input_file.read_text()
        + "\n# Stage override: temperature-dependent viscosity.\n"
        + "subsection Material model\n"
        + "  set Material averaging = none\n"
        + "  subsection Simple model\n"
        + "    set Reference temperature = 1\n"
        + "    set Thermal viscosity exponent = 2\n"
        + "    set Minimum thermal prefactor = 1e-2\n"
        + "    set Maximum thermal prefactor = 1e2\n"
        + "  end\n"
        + "end\n"
    )
    if stage in ("temperature-viscosity-entropy-viscosity",
                 "temperature-viscosity-entropy-viscosity-time-dependent-boundary"):
        # The low physical conductivity moves this otherwise smooth ten-step
        # trajectory into the entropy-viscosity-controlled regime. The
        # deliberately explicit parameters match the established advection-
        # dominated adjoint fixtures.
        override += (
            "\n# Stage override: activate entropy-viscosity stabilization.\n"
            "subsection Material model\n"
            "  subsection Simple model\n"
            "    set Thermal conductivity = 1e-12\n"
            "  end\n"
            "end\n"
            "\nsubsection Discretization\n"
            "  subsection Stabilization parameters\n"
            "    set cR = 1\n"
            "    set beta = 0.5\n"
            "  end\n"
            "end\n"
        )
    if stage == "temperature-viscosity-entropy-viscosity-time-dependent-boundary":
        # The top field is always tangential. Its period is comparable to the
        # fixed four-unit forward time step, so every stored constraint graph
        # has a different inhomogeneity while preserving u.n = 0.
        override += (
            "\n# Stage override: time-dependent tangential top velocity.\n"
            "subsection Boundary velocity model\n"
            "  set Tangential velocity boundary indicators = left, right, bottom\n"
            "  set Prescribed velocity boundary indicators = top x: function\n"
            "  subsection Function\n"
            "    set Variable names = x, y, t\n"
            "    set Function expression = 1e-3*sin(2*pi*t/10); 0\n"
            "  end\n"
            "end\n"
        )
    input_file.write_text(override)


def append_inverse_archive_override(input_file: Path, anchor_spacing: int) -> None:
    """Override only the inverse archive cadence for replay qualification."""
    if anchor_spacing < 1:
        raise RuntimeError("trajectory anchor spacing must be positive")
    if anchor_spacing == 1:
        return
    input_file.write_text(
        input_file.read_text()
        + "\n# Stage override: sparse inverse trajectory anchors.\n"
        + "subsection Adjoint\n"
        + "  subsection Time dependent\n"
        + f"    set Trajectory anchor spacing = {anchor_spacing}\n"
        + "  end\n"
        + "end\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="Current ASPECT executable.")
    parser.add_argument("--work-dir", type=Path, required=True,
                        help="Empty or new directory for generated inputs and outputs.")
    parser.add_argument("--mode", choices=("taylor", "optimize"), default="taylor",
                        help="Run the derivative qualification or the 12-step L-BFGS check.")
    parser.add_argument("--stage",
                        choices=("constant-viscosity", "temperature-viscosity",
                                 "temperature-viscosity-entropy-viscosity",
                                 "temperature-viscosity-entropy-viscosity-time-dependent-boundary"),
                        default="constant-viscosity",
                        help="Incremental physics stage applied to both truth and inverse.")
    parser.add_argument("--trajectory-anchor-spacing", type=int, default=1,
                        help="Inverse trajectory anchor cadence; values above one exercise replay.")
    parser.add_argument("--keep", action="store_true",
                        help="Allow a non-empty work directory; never deletes its contents.")
    arguments = parser.parse_args()

    binary = arguments.binary.resolve()
    work_dir = arguments.work_dir.resolve()
    if not binary.is_file():
        raise RuntimeError(f"ASPECT executable does not exist: {binary}")
    if work_dir.exists() and any(work_dir.iterdir()) and not arguments.keep:
        raise RuntimeError(f"refusing to reuse non-empty work directory: {work_dir}")
    work_dir.mkdir(parents=True, exist_ok=True)
    data_dir = work_dir / "data"
    data_dir.mkdir(exist_ok=True)

    write_initial_fields(data_dir)
    truth_input = work_dir / "truth_10step_32.prm"
    inverse_input = work_dir / f"inverse_10step_32_{arguments.mode}.prm"
    materialize_template(BENCHMARK_DIR / "gadopt_synthetic_twin_truth_10step_32.prm",
                         truth_input, work_dir)
    inverse_template = (
        "gadopt_synthetic_twin_inverse_10step_32_taylor.prm"
        if arguments.mode == "taylor"
        else "gadopt_synthetic_twin_inverse_10step_32_optimize.prm"
    )
    materialize_template(BENCHMARK_DIR / inverse_template,
                         inverse_input, work_dir)
    append_stage_override(truth_input, arguments.stage)
    append_stage_override(inverse_input, arguments.stage)
    append_inverse_archive_override(inverse_input, arguments.trajectory_anchor_spacing)

    run([str(binary), "--validate", str(truth_input)], cwd=ROOT,
        log=work_dir / "truth_validate.log")
    run([str(binary), "--validate", str(inverse_input)], cwd=ROOT,
        log=work_dir / "inverse_validate.log")
    run([str(binary), str(truth_input)], cwd=ROOT, log=work_dir / "truth.log")

    truth_vtu = work_dir / "truth_output" / "solution" / "solution-00010.0000.vtu"
    if not truth_vtu.is_file():
        raise RuntimeError(f"terminal truth visualization is missing: {truth_vtu}")
    x_values, y_values, temperature = scalar_grid(truth_vtu, "T")
    # ASPECT's Q2 visualization sampling has twice the 32-cell Q1
    # temperature resolution, so the exported terminal observation is 65x65.
    if len(x_values) != 65 or len(y_values) != 65:
        raise RuntimeError("expected the 65 by 65 visualization truth grid, got "
                           f"{len(x_values)} by {len(y_values)}")
    write_structured_temperature(data_dir / "terminal_temperature_truth.txt",
                                 x_values, y_values, temperature)

    inverse_log = work_dir / f"inverse_{arguments.mode}.log"
    run([str(binary), str(inverse_input)], cwd=ROOT, log=inverse_log)
    print("PASS: current-code TD-GADOPT synthetic-twin "
          f"{arguments.stage} {arguments.mode} run completed in {work_dir}")
    if arguments.mode == "taylor":
        print(f"Inspect {inverse_log} for ASPECT_O6_TAYLOR_SUMMARY.")
    else:
        print(f"Inspect {inverse_log} for ASPECT_O6_OPTIMIZE.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"FAIL: {error}", file=sys.stderr)
        raise SystemExit(1)
