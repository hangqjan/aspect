#!/usr/bin/env python3
"""Exercise terminal scalar observations through function and file sources.

The four versioned inputs are intentionally tiny and use constant targets:
T=1/2 and C_llsvp=3/8 for equality, and T=1/4 and C_llsvp=1/8 for a
controlled mismatch.  The 3x3 structured grids represent constants exactly,
so the expected function/file interpolation error is zero.  The numerical
tolerances below only cover floating-point assembly and MPI reductions.

The driver needs the read-only `Output terminal seed diagnostics` seam.  It
reconstructs rank-local diagnostic entries by their canonical global index;
it never compares vectors in rank-local ordering.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Mapping, Sequence, Tuple


ROOT = pathlib.Path(__file__).resolve().parents[3]
FIXTURE_DIR = pathlib.Path(__file__).resolve().parent

# The targets are powers of two, exactly representable in binary. The target
# field, the manually sampled file, and the Q2 interpolation are consequently
# exact for this setup.  These tolerances are deliberately several orders of
# magnitude above machine epsilon but far below the controlled seed scale.
ABS_TOLERANCE = 5.0e-12
REL_TOLERANCE = 5.0e-11
ZERO_OBJECTIVE_TOLERANCE = 5.0e-12
ZERO_SEED_TOLERANCE = 5.0e-11
NONZERO_MINIMUM = 1.0e-6
LEAKAGE_ABSOLUTE_TOLERANCE = 5.0e-11
LEAKAGE_RELATIVE_TOLERANCE = 5.0e-10


@dataclasses.dataclass(frozen=True)
class FieldSpec:
    name: str
    function_prm: str
    file_prm: str
    function_truth: float
    function_mismatch: float
    file_truth: str
    file_mismatch: str
    data_column: str
    diagnostic_field_type: str
    diagnostic_field_name: str


FIELD_SPECS: Tuple[FieldSpec, ...] = (
    FieldSpec("temperature", "temperature_function.prm", "temperature_file.prm",
              0.5, 0.25, "temperature_truth.txt", "temperature_perturbed.txt",
              "temperature", "temperature", "temperature"),
    FieldSpec("composition", "composition_function.prm", "composition_file.prm",
              0.375, 0.125, "composition_truth.txt", "composition_perturbed.txt",
              "llsvp", "composition", "llsvp"),
)


@dataclasses.dataclass
class SeedDiagnostic:
    field_type: str
    field_index: int
    composition_index: int
    field_name: str
    selected_block: int
    global_vector_size: int
    global_l2_norm: float
    terminal_objective_evaluation_count: int
    objectives: Dict[str, float]
    block_l2_norms: Dict[int, float]
    values: Dict[int, float]


def close(first: float, second: float,
          absolute: float = ABS_TOLERANCE,
          relative: float = REL_TOLERANCE) -> bool:
    return abs(first - second) <= absolute + relative * max(abs(first), abs(second))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def expand_includes(path: pathlib.Path, stack: Tuple[pathlib.Path, ...] = ()) -> str:
    """Expand benchmark includes while retaining ordinary parameter contents."""
    path = path.resolve()
    if path in stack:
        chain = " -> ".join(str(item) for item in (*stack, path))
        raise RuntimeError(f"Recursive parameter include: {chain}")

    lines: List[str] = []
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("include "):
            include_name = stripped.split(None, 1)[1].replace("$ASPECT_SOURCE_DIR", str(ROOT))
            include_path = pathlib.Path(include_name)
            if not include_path.is_absolute():
                include_path = path.parent / include_path
            lines.append(expand_includes(include_path, (*stack, path)))
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


def append_positive_overrides(text: str, spec: FieldSpec, representation: str,
                              situation: str, output_dir: pathlib.Path) -> str:
    """Override only the reference representation and the run output path."""
    require(representation in ("function", "file"), f"Unknown representation {representation}")
    require(situation in ("truth", "mismatch"), f"Unknown situation {situation}")
    text += f"\nset Output directory = {output_dir}\n"
    if representation == "function":
        target = spec.function_truth if situation == "truth" else spec.function_mismatch
        subsection = "Temperature field" if spec.name == "temperature" else "Composition field"
        text += ("\nsubsection Adjoint\n"
                 f"  subsection {subsection}\n"
                 "    subsection Target function\n"
                 f"      set Function constants = target={target:.17g}\n"
                 "    end\n"
                 "  end\n"
                 "end\n")
    else:
        data_file = spec.file_truth if situation == "truth" else spec.file_mismatch
        subsection = "Temperature field" if spec.name == "temperature" else "Composition field"
        text += ("\nsubsection Adjoint\n"
                 f"  subsection {subsection}\n"
                 "    subsection Observation file\n"
                 f"      set Data file name = {data_file}\n"
                 "    end\n"
                 "  end\n"
                 "end\n")
    return text


def write_positive_input(run_dir: pathlib.Path, spec: FieldSpec,
                         representation: str, situation: str) -> pathlib.Path:
    fixture = FIXTURE_DIR / (spec.function_prm if representation == "function" else spec.file_prm)
    output_dir = run_dir / "output"
    text = append_positive_overrides(expand_includes(fixture), spec, representation,
                                     situation, output_dir)
    input_path = run_dir / "input.prm"
    input_path.write_text(text)
    return input_path


def run_command(command: Sequence[str], cwd: pathlib.Path, log_path: pathlib.Path,
                expect_success: bool) -> str:
    completed = subprocess.run(command, cwd=cwd, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               check=False)
    log_path.write_text(completed.stdout)
    if expect_success and completed.returncode != 0:
        raise RuntimeError(
            f"ASPECT failed with exit code {completed.returncode}: {' '.join(command)}\n"
            f"Screen output saved to {log_path}\n{completed.stdout}")
    if not expect_success and completed.returncode == 0:
        raise RuntimeError(
            f"Negative case unexpectedly succeeded: {' '.join(command)}\n"
            f"Screen output saved to {log_path}\n{completed.stdout}")
    return completed.stdout


def aspect_command(binary: pathlib.Path, mpi_launcher: str, ranks: int,
                   input_path: pathlib.Path) -> List[str]:
    if ranks == 1:
        return [str(binary), str(input_path)]
    return [mpi_launcher, "-np", str(ranks), str(binary), str(input_path)]


def parse_metadata_line(line: str) -> Tuple[str, List[str]]:
    fields = line[1:].strip().split()
    require(len(fields) >= 1, f"Malformed terminal-seed metadata line: {line!r}")
    return fields[0], fields[1:]


def parse_rank_file(path: pathlib.Path) -> Tuple[Dict[str, str], Dict[str, float],
                                                  Dict[int, float], Dict[int, float]]:
    """Return scalar metadata, objectives, block norms, and locally owned data."""
    metadata: Dict[str, str] = {}
    objectives: Dict[str, float] = {}
    block_norms: Dict[int, float] = {}
    values: Dict[int, float] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            key, fields = parse_metadata_line(line)
            if key == "objective":
                require(len(fields) >= 2, f"Malformed objective record in {path}: {line}")
                name = " ".join(fields[:-1])
                value = float(fields[-1])
                previous = objectives.get(name)
                require(previous is None or close(previous, value),
                        f"Conflicting objective values for {name!r} in {path}")
                objectives[name] = value
            elif key == "block_l2_norm":
                require(len(fields) == 2, f"Malformed block norm in {path}: {line}")
                block = int(fields[0])
                value = float(fields[1])
                previous = block_norms.get(block)
                require(previous is None or close(previous, value),
                        f"Conflicting block norm for block {block} in {path}")
                block_norms[block] = value
            elif key != "global_dof_index":
                metadata[key] = " ".join(fields)
            continue

        fields = line.split()
        require(len(fields) == 2, f"Malformed terminal-seed data row in {path}: {line}")
        index = int(fields[0])
        value = float(fields[1])
        require(math.isfinite(value), f"Non-finite terminal seed value at global DoF {index} in {path}")
        previous = values.get(index)
        require(previous is None or close(previous, value),
                f"Duplicate terminal-seed value for global DoF {index} in {path}")
        values[index] = value
    return metadata, objectives, block_norms, values


def compare_metadata(first: Mapping[str, str], second: Mapping[str, str],
                     path: pathlib.Path) -> None:
    for key in ("field_type", "field_index", "composition_index", "field_name",
                "selected_block", "global_vector_size", "global_l2_norm",
                "terminal_objective_evaluation_count"):
        require(key in first, f"Terminal seed diagnostic {path} is missing metadata '{key}'")
        require(key in second, f"Terminal seed diagnostic {path} has inconsistent metadata '{key}'")
        if key == "global_l2_norm":
            require(close(float(first[key]), float(second[key])),
                    f"Rank-local metadata disagree for {key} in {path}")
        else:
            require(first[key] == second[key],
                    f"Rank-local metadata disagree for {key} in {path}: {first[key]!r} != {second[key]!r}")


def load_seed_diagnostic(output_dir: pathlib.Path, spec: FieldSpec) -> SeedDiagnostic:
    if spec.name == "temperature":
        pattern = "adjoint_terminal_seed_temperature_rank_*.txt"
    else:
        pattern = "adjoint_terminal_seed_composition_*_rank_*.txt"
    files = sorted(output_dir.rglob(pattern))
    require(files, "No terminal-seed diagnostics were written. Ensure the input enables "
                   "'Adjoint/Diagnostics/Output terminal seed diagnostics' and that the "
                   "ASPECT executable contains the read-only diagnostics seam.")

    first_metadata: Dict[str, str] | None = None
    first_objectives: Dict[str, float] | None = None
    first_block_norms: Dict[int, float] | None = None
    combined_values: Dict[int, float] = {}
    for path in files:
        metadata, objectives, block_norms, values = parse_rank_file(path)
        if first_metadata is None:
            first_metadata = metadata
            first_objectives = objectives
            first_block_norms = block_norms
        else:
            compare_metadata(first_metadata, metadata, path)
            require(first_objectives is not None and first_block_norms is not None,
                    "Internal diagnostics parser error")
            require(first_objectives.keys() == objectives.keys(),
                    f"Rank-local objective records disagree in {path}")
            for name, value in objectives.items():
                require(close(first_objectives[name], value),
                        f"Rank-local objective records disagree for {name!r} in {path}")
            require(first_block_norms.keys() == block_norms.keys(),
                    f"Rank-local block-norm records disagree in {path}")
            for block, value in block_norms.items():
                require(close(first_block_norms[block], value),
                        f"Rank-local block norm records disagree for block {block} in {path}")

        for index, value in values.items():
            previous = combined_values.get(index)
            require(previous is None or close(previous, value),
                    f"Global DoF {index} is owned by multiple ranks with different values")
            combined_values[index] = value

    require(first_metadata is not None and first_objectives is not None
            and first_block_norms is not None, "No parseable terminal-seed diagnostic records")
    required_keys = ("field_type", "field_index", "composition_index", "field_name",
                     "selected_block", "global_vector_size", "global_l2_norm",
                     "terminal_objective_evaluation_count")
    for key in required_keys:
        require(key in first_metadata,
                f"Terminal-seed diagnostic is missing required metadata '{key}'")

    global_size = int(first_metadata["global_vector_size"])
    require(global_size > 0, "Terminal-seed diagnostic reports a non-positive global vector size")
    for index in combined_values:
        require(0 <= index < global_size,
                f"Terminal-seed global DoF {index} lies outside [0, {global_size})")

    return SeedDiagnostic(
        field_type=first_metadata["field_type"],
        field_index=int(first_metadata["field_index"]),
        composition_index=int(first_metadata["composition_index"]),
        field_name=first_metadata["field_name"],
        selected_block=int(first_metadata["selected_block"]),
        global_vector_size=global_size,
        global_l2_norm=float(first_metadata["global_l2_norm"]),
        terminal_objective_evaluation_count=int(
            first_metadata["terminal_objective_evaluation_count"]),
        objectives=first_objectives,
        block_l2_norms=first_block_norms,
        values=combined_values,
    )


def assert_structured_target(spec: FieldSpec, data_file: str, expected: float) -> None:
    """Confirm the test data has an exactly representable constant target."""
    path = FIXTURE_DIR / data_file
    points: Tuple[int, int] | None = None
    header: List[str] | None = None
    rows: List[List[float]] = []
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            marker = "POINTS:"
            if marker in line:
                values = line.split(marker, 1)[1].split()
                points = (int(values[0]), int(values[1]))
            continue
        fields = line.split()
        if header is None:
            header = [field.lower() for field in fields]
        else:
            rows.append([float(field) for field in fields])

    require(points == (3, 3), f"{path} must be a 3x3 Cartesian fixture, got {points}")
    require(header is not None and spec.data_column.lower() in header,
            f"{path} is missing named data column {spec.data_column!r}")
    require(header.index(spec.data_column.lower()) > 2,
            f"{path} must place the selected data column after x and y")
    require(header[2] == "decoy",
            f"{path} must keep a decoy first data column to test named selection")
    require(len(rows) == 9, f"{path} must contain nine Cartesian data rows")
    column = header.index(spec.data_column.lower())
    maximum_error = max(abs(row[column] - expected) for row in rows)
    require(maximum_error == 0.0,
            f"{path} is not an exact constant target: max nodal error {maximum_error:.3e}")
    print(f"{path.name}: exact structured target; max nodal interpolation input error = {maximum_error:.1e}")


def objective_value(seed: SeedDiagnostic) -> float:
    require(len(seed.objectives) == 1,
            f"Expected exactly one existing terminal objective evaluation, found {len(seed.objectives)}")
    return next(iter(seed.objectives.values()))


def reconstructed_l2_norm(values: Mapping[int, float]) -> float:
    return math.sqrt(math.fsum(value * value for value in values.values()))


def validate_case(spec: FieldSpec, representation: str, situation: str,
                  ranks: int, seed: SeedDiagnostic) -> None:
    require(seed.field_type.lower() == spec.diagnostic_field_type,
            f"{spec.name}/{representation}/{situation}/np{ranks}: expected field type "
            f"{spec.diagnostic_field_type!r}, got {seed.field_type!r}")
    if spec.diagnostic_field_name:
        require(seed.field_name == spec.diagnostic_field_name,
                f"{spec.name}/{representation}/{situation}/np{ranks}: expected field name "
                f"{spec.diagnostic_field_name!r}, got {seed.field_name!r}")
    require(seed.selected_block in seed.block_l2_norms,
            f"{spec.name}/{representation}/{situation}/np{ranks}: missing selected block norm")
    if spec.name == "temperature":
        require(seed.field_index == 0 and seed.composition_index == -1,
                f"{spec.name}/{representation}/{situation}/np{ranks}: invalid temperature "
                f"field identity ({seed.field_index}, {seed.composition_index})")
    else:
        require(seed.composition_index == 0 and seed.field_index == 1,
                f"{spec.name}/{representation}/{situation}/np{ranks}: invalid llsvp "
                f"field identity ({seed.field_index}, {seed.composition_index})")
    require(len(seed.objectives) == 1,
            f"{spec.name}/{representation}/{situation}/np{ranks}: terminal objectives were "
            f"recorded {len(seed.objectives)} times, expected exactly once")
    require(seed.terminal_objective_evaluation_count == 1,
            f"{spec.name}/{representation}/{situation}/np{ranks}: terminal objectives were "
            f"evaluated {seed.terminal_objective_evaluation_count} times, expected exactly once")

    vector_norm = reconstructed_l2_norm(seed.values)
    require(close(vector_norm, seed.global_l2_norm),
            f"{spec.name}/{representation}/{situation}/np{ranks}: reconstructed vector norm "
            f"{vector_norm:.16e} differs from diagnostic {seed.global_l2_norm:.16e}")
    selected_norm = seed.block_l2_norms[seed.selected_block]
    objective = objective_value(seed)

    if situation == "truth":
        require(abs(objective) <= ZERO_OBJECTIVE_TOLERANCE,
                f"{spec.name}/{representation}/truth/np{ranks}: objective {objective:.16e} is not zero")
        require(seed.global_l2_norm <= ZERO_SEED_TOLERANCE,
                f"{spec.name}/{representation}/truth/np{ranks}: seed norm "
                f"{seed.global_l2_norm:.16e} is not zero")
        return

    require(objective > NONZERO_MINIMUM,
            f"{spec.name}/{representation}/mismatch/np{ranks}: objective is not positive")
    require(selected_norm > NONZERO_MINIMUM,
            f"{spec.name}/{representation}/mismatch/np{ranks}: selected field block has zero seed")
    for block, norm in seed.block_l2_norms.items():
        if block == seed.selected_block:
            continue
        limit = LEAKAGE_ABSOLUTE_TOLERANCE + LEAKAGE_RELATIVE_TOLERANCE * selected_norm
        require(norm <= limit,
                f"{spec.name}/{representation}/mismatch/np{ranks}: leakage into block {block}: "
                f"{norm:.16e} > {limit:.16e}")


def compare_vectors(label: str, first: SeedDiagnostic, second: SeedDiagnostic) -> None:
    require(first.global_vector_size == second.global_vector_size,
            f"{label}: global vector sizes differ")
    indices = set(first.values) | set(second.values)
    max_difference = 0.0
    squared_difference = 0.0
    for index in indices:
        left = first.values.get(index, 0.0)
        right = second.values.get(index, 0.0)
        difference = abs(left - right)
        max_difference = max(max_difference, difference)
        squared_difference += difference * difference
        require(close(left, right),
                f"{label}: terminal seed differs at global DoF {index}: {left:.16e} != {right:.16e}")
    print(f"{label}: full-vector max abs difference = {max_difference:.3e}; "
          f"L2 difference = {math.sqrt(squared_difference):.3e}")


def compare_equivalent(label: str, first: SeedDiagnostic, second: SeedDiagnostic) -> None:
    require(first.selected_block == second.selected_block,
            f"{label}: selected system blocks differ")
    require(first.objectives.keys() == second.objectives.keys(),
            f"{label}: objective records differ")
    for name, value in first.objectives.items():
        require(close(value, second.objectives[name]),
                f"{label}: objective {name!r} differs: {value:.16e} != "
                f"{second.objectives[name]:.16e}")
    require(close(first.global_l2_norm, second.global_l2_norm),
            f"{label}: global terminal seed norms differ")
    require(first.block_l2_norms.keys() == second.block_l2_norms.keys(),
            f"{label}: block-norm metadata differs")
    for block, value in first.block_l2_norms.items():
        require(close(value, second.block_l2_norms[block]),
                f"{label}: block {block} terminal seed norms differ")
    compare_vectors(label, first, second)


NEGATIVE_CASES: Tuple[Tuple[str, str], ...] = (
    ("missing_file.prm", "not found"),
    ("missing_data_column.prm", "There is no data column named absent_column"),
    ("invalid_metadata.prm", "Could not successfully read in the file header"),
    ("slice_requires_spherical_shell.prm",
     "Slicing an ascii dataset is only supported when using a spherical shell geometry"),
    ("invalid_observation_source.prm", "Observation source"),
    ("invalid_file_format.prm", "Unsupported terminal observation file format"),
)


def run_negative_cases(binary: pathlib.Path, mpi_launcher: str, work_root: pathlib.Path) -> None:
    del mpi_launcher  # Negative integration cases are intentionally serial.
    for name, expected_substring in NEGATIVE_CASES:
        source = FIXTURE_DIR / "negative" / name
        run_dir = work_root / "negative" / source.stem
        run_dir.mkdir(parents=True)
        output_dir = run_dir / "output"
        text = expand_includes(source) + f"\nset Output directory = {output_dir}\n"
        input_path = run_dir / "input.prm"
        input_path.write_text(text)
        screen_output = run_command([str(binary), str(input_path)], ROOT,
                                    run_dir / "screen-output", expect_success=False)
        require(expected_substring in screen_output,
                f"Negative fixture {name} did not emit stable substring "
                f"{expected_substring!r}; see {run_dir / 'screen-output'}")
        print(f"negative/{name}: rejected as expected ({expected_substring!r})")


def parse_ranks(text: str) -> List[int]:
    ranks = [int(value) for value in text.split(",") if value.strip()]
    require(ranks, "At least one MPI rank count is required")
    require(all(value > 0 for value in ranks), "MPI rank counts must be positive")
    require(len(set(ranks)) == len(ranks), "MPI rank counts must be unique")
    return ranks


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare function and structured-file terminal observation seeds in serial and MPI.")
    parser.add_argument("binary", nargs="?", default=str(ROOT / "build-debug" / "aspect-debug"),
                        help="Path to the ASPECT executable containing the observation and diagnostics changes.")
    parser.add_argument("--mpirun", default="mpirun",
                        help="MPI launcher used for multi-rank cases (default: mpirun).")
    parser.add_argument("--ranks", default="1,2",
                        help="Comma-separated MPI rank counts (default: 1,2).")
    parser.add_argument("--work-dir", type=pathlib.Path,
                        help="Parent directory for retained run directories instead of a temporary directory.")
    parser.add_argument("--keep", action="store_true",
                        help="Keep temporary run directories after success or failure.")
    parser.add_argument("--skip-negative", action="store_true",
                        help="Skip the six serial negative observation-integration cases.")
    args = parser.parse_args()

    binary = pathlib.Path(args.binary).resolve()
    require(binary.is_file(), f"ASPECT executable does not exist: {binary}")
    ranks = parse_ranks(args.ranks)
    if any(rank > 1 for rank in ranks):
        require(shutil.which(args.mpirun) is not None,
                f"MPI launcher not found: {args.mpirun}")

    for spec in FIELD_SPECS:
        assert_structured_target(spec, spec.file_truth, spec.function_truth)
        assert_structured_target(spec, spec.file_mismatch, spec.function_mismatch)

    temporary_root: pathlib.Path | None = None
    if args.work_dir is None:
        temporary_root = pathlib.Path(tempfile.mkdtemp(prefix="aspect-volume-observation-"))
        work_root = temporary_root
    else:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        work_root = pathlib.Path(tempfile.mkdtemp(prefix="aspect-volume-observation-",
                                                  dir=args.work_dir))

    try:
        results: Dict[Tuple[str, str, str, int], SeedDiagnostic] = {}
        for rank_count in ranks:
            for spec in FIELD_SPECS:
                for situation in ("truth", "mismatch"):
                    for representation in ("function", "file"):
                        label = f"{spec.name}_{representation}_{situation}_np{rank_count}"
                        run_dir = work_root / "positive" / label
                        run_dir.mkdir(parents=True)
                        input_path = write_positive_input(run_dir, spec, representation, situation)
                        command = aspect_command(binary, args.mpirun, rank_count, input_path)
                        run_command(command, ROOT, run_dir / "screen-output", expect_success=True)
                        seed = load_seed_diagnostic(run_dir / "output", spec)
                        validate_case(spec, representation, situation, rank_count, seed)
                        results[(spec.name, representation, situation, rank_count)] = seed
                        print(f"{label}: objective={objective_value(seed):.16e}; "
                              f"seed L2={seed.global_l2_norm:.16e}; "
                              f"selected block={seed.selected_block}")

        for rank_count in ranks:
            for spec in FIELD_SPECS:
                for situation in ("truth", "mismatch"):
                    compare_equivalent(
                        f"{spec.name}/{situation}/function-vs-file/np{rank_count}",
                        results[(spec.name, "function", situation, rank_count)],
                        results[(spec.name, "file", situation, rank_count)])

        if 1 in ranks and 2 in ranks:
            for spec in FIELD_SPECS:
                for representation in ("function", "file"):
                    for situation in ("truth", "mismatch"):
                        compare_equivalent(
                            f"{spec.name}/{representation}/{situation}/serial-vs-np2",
                            results[(spec.name, representation, situation, 1)],
                            results[(spec.name, representation, situation, 2)])

        if not args.skip_negative:
            run_negative_cases(binary, args.mpirun, work_root)

        print("PASS: terminal volume-observation function/file equivalence, block isolation, "
              "serial/MPI consistency, and focused negative integration checks succeeded.")
        return 0
    finally:
        if args.keep or args.work_dir is not None:
            print(f"Run directories retained in {work_root}")
        elif temporary_root is not None:
            shutil.rmtree(temporary_root)


if __name__ == "__main__":
    sys.exit(main())
