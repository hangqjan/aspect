#!/usr/bin/env python3
"""Exercise the shared normalization module on Box/shell, two gauges and MPI."""
import argparse
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "instantaneous_prototype/base.prm"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aspect", type=Path, required=True)
    p.add_argument("--audit-plugin", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for geometry in ("box", "shell"):
        for gauge in ("surface", "volume"):
            for ranks in (1, 2):
                folder = args.output / f"{geometry}-{gauge}-np{ranks}"
                folder.mkdir(exist_ok=True)
                prm = BASE.read_text().replace("set Pressure normalization = surface",
                                                f"set Pressure normalization = {gauge}")
                prm = prm.replace("set List of postprocessors = instantaneous compressible prototype",
                                  "set List of postprocessors = pressure normalization integration audit")
                # The operator does not require the prototype material. That
                # fixture prescribes a surface-normalized initial pressure and
                # would invalidate a volume-normalization API test at setup.
                prm = prm.replace("set Model name = instantaneous compressible controls",
                                  "set Model name = simple")
                # This is an isolated state-operation test: no Stokes solve is
                # needed to initialize the FE space and evaluate native N.
                # Compressible solve integration is covered by the separate
                # full prototype suite, with its prescribed material/initial state.
                prm = prm.replace("no Advection, single Stokes", "no Advection, no Stokes")
                prm = prm.replace("Mass conservation = implicit reference density profile",
                                  "Mass conservation = incompressible")
                prm = prm.replace("Reference density discretization = conservative weak form",
                                  "Reference density discretization = normalized")
                if geometry == "box":
                    prm = prm.replace("set Model name = spherical shell\n  subsection Spherical shell\n    set Inner radius = 0.5\n    set Outer radius = 1\n  end",
                                      "set Model name = box")
                    prm = prm.replace("set Model name = radial constant", "set Model name = vertical")
                    prm = prm.replace("subsection Radial constant", "subsection Vertical")
                    prm = prm.replace("bottom, top", "left, right, bottom, top")
                    prm = prm.replace("Initial global refinement = 0", "Initial global refinement = 1")
                dimension = 2 if geometry == "box" else 3
                prm = (f"set Dimension = {dimension}\nset Additional shared libraries = {args.audit_plugin}\n"
                       f"set Output directory = {folder}/\n" + prm)
                (folder / "run.prm").write_text(prm)
                environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
                with (folder / "run.log").open("w") as log:
                    subprocess.run(["mpirun", "-np", str(ranks), str(args.aspect),
                                    str(folder / "run.prm")], env=environment,
                                   stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
                row = dict(geometry=geometry, gauge=gauge, mpi_ranks=ranks,
                           graph=json.loads((folder / "normalization-graph.json").read_text()),
                           api=json.loads((folder / "normalization-api.json").read_text()))
                rows.append(row)
                (args.output / "summary.json").write_text(json.dumps(rows, indent=2)+"\n")
                print(geometry, gauge, ranks, "passed", flush=True)


if __name__ == "__main__":
    main()
