#!/usr/bin/env python3
"""Compare local coefficient VJPs with real initialized ASPECT assemblers."""

import argparse
import json
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aspect", type=Path, required=True)
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--ranks", type=int, choices=(1, 2), default=1)
    parser.add_argument("--mpi-exec", default="mpiexec")
    args = parser.parse_args()
    binary = args.aspect.resolve(strict=True)
    plugin = args.plugin.resolve(strict=True)
    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=False)
    template = (Path(__file__).parent / "box.prm").read_text()
    pattern = re.compile(r"M1b actual forward assemblers verified: dim=(\d+) reference=(\d+) "
                         r"comparisons=(\d+) max_scaled_error=([0-9.eE+-]+) pressure_scaling=([0-9.eE+-]+)")
    results = []
    for dim in (2, 3):
        for compressible in (False, True):
            case = workdir / f"dim{dim}-compressible{int(compressible)}"
            case.mkdir()
            text = (f"set Dimension = {dim}\nset Additional shared libraries = {plugin}\n"
                    f"set Output directory = {case / 'output'}\n" + template)
            if dim == 3:
                text = text.replace("left, right, bottom, top", "left, right, bottom, top, front, back")
            if not compressible:
                text = text.replace("m1b frozen mechanical material", "simple")
                text = text.replace("set Mass conservation = implicit reference density profile",
                                    "set Mass conservation = incompressible")
            prm = case / "input.prm"
            prm.write_text(text)
            command = [str(binary), str(prm)]
            if args.ranks > 1:
                command = [args.mpi_exec, "-n", str(args.ranks)] + command
            with (case / "screen-output").open("w") as log:
                subprocess.run(command, cwd=case, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=180)
            matches = pattern.findall((case / "screen-output").read_text())
            if len(matches) != 1:
                raise RuntimeError(f"Expected exactly one successful assembler audit in {case}")
            found_dim, found_reference, comparisons, error, scaling = matches[0]
            if (int(found_dim), int(found_reference), int(comparisons)) != (dim, int(compressible), 5*2**dim):
                raise RuntimeError(f"Unexpected audit coverage in {case}: {matches[0]}")
            if float(scaling) != 2.3:
                raise RuntimeError(f"Non-unit pressure scaling fixture was not applied in {case}")
            results.append({"dimension": dim, "compressible_stress_and_implicit_reference": compressible,
                            "ranks": args.ranks, "comparisons": int(comparisons),
                            "maximum_scaled_fd_error": float(error), "pressure_scaling": float(scaling),
                            "result": "passed"})
    (workdir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
