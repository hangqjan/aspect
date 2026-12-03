#!/usr/bin/env python3
"""Check real post-signal capture and unchanged incompressible forward output."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aspect", type=Path, required=True)
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True,
                        help="New directory for inputs, logs and outputs; existing data is never removed.")
    parser.add_argument("--mpi-exec", default="mpiexec")
    parser.add_argument("--ranks", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    binary, plugin = args.aspect.resolve(strict=True), args.plugin.resolve(strict=True)
    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=False)
    template = (Path(__file__).parent / "box.prm").read_text()
    results = []
    for dim in (2, 3):
        outputs = []
        for insert_probe in (False, True):
            case = workdir / f"dim{dim}-probe{int(insert_probe)}"
            case.mkdir()
            text = (f"set Dimension = {dim}\n"
                    f"set Additional shared libraries = {plugin}\n"
                    f"set Output directory = {case / 'output'}\n" + template)
            if dim == 3:
                text = text.replace("left, right, bottom, top", "left, right, bottom, top, front, back")
            prm = case / "input.prm"
            prm.write_text(text)
            environment = os.environ.copy()
            environment["ASPECT_M1A_INSERT_PROBE"] = str(int(insert_probe))
            command = [str(binary), str(prm)]
            if args.ranks > 1:
                command = [args.mpi_exec, "-n", str(args.ranks)] + command
            with (case / "screen-output").open("w") as log:
                subprocess.run(command, cwd=case, env=environment,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            log_text = (case / "screen-output").read_text()
            if "M1a post-signal inventory verified" not in log_text:
                raise RuntimeError(f"Missing inventory assertion in {case}")
            rows = [line.split() for line in (case / "output/statistics").read_text().splitlines()
                    if line.strip() and not line.startswith("#")]
            if len(rows) != 1:
                raise RuntimeError(f"Expected a single forward timestep in {case}")
            outputs.append([float(value) for value in rows[0]])
        if len(outputs[0]) != len(outputs[1]):
            raise RuntimeError("Forward statistics layout changed")
        for before, after in zip(*outputs):
            if not math.isclose(before, after, rel_tol=1.e-12, abs_tol=1.e-14):
                raise RuntimeError(f"Probe changed forward statistics: {before} != {after}")
        results.append({"dimension": dim, "ranks": args.ranks,
                        "inventory_capture": "passed", "forward_statistics": "unchanged",
                        "columns_compared": len(outputs[0])})
    (workdir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
