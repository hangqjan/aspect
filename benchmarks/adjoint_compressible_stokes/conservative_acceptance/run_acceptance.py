#!/usr/bin/env python3
"""Audit the actual forward solve and an explicitly experimental discretization."""

import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from scipy.linalg import solve, svd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


from algebraic_oracle import read_system


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, choices=["debug", "release"])
    parser.add_argument("--output", type=Path, default=Path("/tmp/aspect-conservative-acceptance"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    build = "build-no-unity" if args.build == "debug" else "build-adjoint-release"
    binary = ROOT / build / "aspect"
    plugin = args.output / f"plugin-{args.build}" / f"libconservative_reference_acceptance.{args.build}.so"
    template = (HERE.parent / "m2a/box.prm").read_text()
    cases = []

    def add(mode, tolerance=1e-10, dim=2, refinement=1, beta=.8, load=.1,
            scaling=2.3, ranks=1, rho_star=1, tag="", purpose="audit"):
        c = dict(mode=mode, tolerance=tolerance, dim=dim, refinement=refinement, beta=beta,
                 load=load, scaling=scaling, ranks=ranks, rho_star=rho_star, purpose=purpose)
        c["name"] = f"{args.build}-{mode}-{dim}d-r{refinement}-b{beta}-f{load}-s{scaling}-rho{rho_star}-tol{tolerance}-mpi{ranks}{tag}"
        cases.append(c)

    add("normalized", 1e-4)
    add("normalized", 1e-8)
    add("conservative")
    add("normalized", 1e-10, load=0)
    if not args.quick:
        add("normalized", 1e-6)
        add("normalized", 1e-10)
        add("normalized", 1e-8, refinement=2)
        add("normalized", 1e-10, refinement=2)
        add("normalized", 1e-8, refinement=3)
        for dim, refinement in [(2, 2), (2, 3), (3, 1)]:
            add("conservative", dim=dim, refinement=refinement)
        add("normalized", 1e-8, dim=3)
        add("normalized", 1e-8, ranks=2)
        add("conservative", ranks=2)
        for scale in (.1, 10):
            add("conservative", scaling=scale)
        add("conservative", rho_star=3)
        add("conservative", beta=0)
        add("normalized", beta=0)
        add("conservative", 1e-12, tag="-fd-base", purpose="fd-base")
        for parameter, steps in [("beta", [.1, .02, .004]), ("load", [.001])]:
            for h in steps:
                for sign in (-1, 1):
                    add("conservative", 1e-12, tag=f"-fd-{parameter}-{h}-{sign}", purpose="fd",
                        **{parameter: (.8 if parameter == "beta" else .1) + sign*h})
                    cases[-1].update(fd_parameter=parameter, fd_step=h, fd_sign=sign)

    for dim, refinement in ([(2, 1)] if args.quick else [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2)]):
        for mode in ("normalized", "conservative"):
            add(mode, dim=dim, refinement=refinement, tag="-manufactured", purpose="manufactured")
    if not args.quick:
        add("conservative", ranks=2, tag="-manufactured-mpi", purpose="manufactured")

    if not args.quick:
        add("conservative", tag="-volume")
        cases[-1]["gauge"]="volume"
        add("normalized", 1e-4, tag="-explicit-normalized")
        cases[-1]["explicit_normalized"]=True
    results = []
    raw = {}
    for case in cases:
        folder = args.output / case["name"]
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("final_system.json", "assembled_system.json", "solver_controls.json"):
            (folder / name).unlink(missing_ok=True)
        prm = (f"set Dimension = {case['dim']}\nset Additional shared libraries = {plugin}\n"
               f"set Output directory = {folder}/\n" + template)
        prm = prm.replace("m2a frozen mechanical material", "conservative acceptance frozen")
        prm = prm.replace("set Nonlinear solver scheme = no Advection, no Stokes",
                          "set Nonlinear solver scheme = no Advection, single Stokes")
        prm = prm.replace("set List of postprocessors = m2a matrix export", "set List of postprocessors = m2a forward probe")
        prm += ("\nsubsection Solver parameters\nsubsection Stokes solver parameters\n"
                f"set Linear solver tolerance = {case['tolerance']}\n"
                "set Number of cheap Stokes solver steps = 20\n"
                "set Maximum number of expensive Stokes solver steps = 100\n"
                "set GMRES solver restart length = 100\nend\nend\n"
                f"subsection Mesh refinement\nset Initial global refinement = {case['refinement']}\nend\n"
                "subsection Adiabatic conditions model\nsubsection Function\n"
                f"set Function expression = 0;0;{case['rho_star']}*exp({case['beta']}*depth)\nend\nend\n")
        if case["mode"] == "conservative":
            prm += "subsection Formulation\nset Reference density discretization = conservative weak form\nend\n"
        if case.get("explicit_normalized"):
            prm += "subsection Formulation\nset Reference density discretization = normalized\nend\n"
        if case.get("gauge")=="volume":
            prm += "\nset Pressure normalization = volume\n"
        if case["purpose"] == "manufactured":
            prm = prm.replace("conservative acceptance frozen", "conservative acceptance manufactured")
            prm = prm.replace("set Surface pressure = 1.7", "set Surface pressure = 0")
            prm = prm.replace("set List of postprocessors = m2a forward probe", "set List of postprocessors = m2a forward probe, conservative manufactured errors")
        if case["dim"] == 3:
            prm += "subsection Boundary velocity model\nset Zero velocity boundary indicators = left, right, bottom, top, front, back\nend\n"
        if case["dim"] == 3 and case["purpose"] == "manufactured":
            prm += "subsection Boundary velocity model\nset Zero velocity boundary indicators = left, right, bottom, top\nset Tangential velocity boundary indicators = front, back\nend\n"
        (folder / "input.prm").write_text(prm)
        command = [str(binary), str(folder / "input.prm")]
        if case["ranks"] > 1:
            command = ["mpirun", "-np", str(case["ranks"])] + command
        env = dict(os.environ, M2C_CONTINUITY=case["mode"], M2A_LOAD=str(case["load"]),
                   M2A_SCALING=str(case["scaling"]), ACCEPTANCE_BETA=str(case["beta"]), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with (folder / "run.log").open("w") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=120)
        final = folder / "final_system.json"
        system = final if final.exists() else folder / "assembled_system.json"
        if not system.exists() or not (folder / "solver_controls.json").exists():
            raise RuntimeError(f"Forward probe failed before usable diagnostics: {folder}")
        report, matrices = read_system(system)
        controls = json.loads((folder / "solver_controls.json").read_text())
        active = controls["cheap"] if controls["cheap"]["success"] else controls["expensive"]
        absolute_tolerance = active["tolerance"]
        report.update(case, process_returncode=result.returncode, controls=controls,
                      requested_absolute_tolerance=absolute_tolerance,
                      floor_above_tolerance=report["absolute_residual_floor"] > absolute_tolerance,
                      true_residual_passed=(result.returncode == 0 and report.get("actual_residual_norm", np.inf)
                                            <= 1.05*absolute_tolerance + 1e-13*report["scaled_rhs_norm"]))
        report["reported_success_but_true_residual_failed"] = bool(
            result.returncode == 0 and active["success"] and not report["true_residual_passed"])
        if "actual_residual_norm" in report and active["last"] is not None:
            report["actual_to_reported_residual_ratio"] = report["actual_residual_norm"] / max(abs(active["last"]), 1e-300)
        if final.exists():
            pre, _ = read_system(folder / "assembled_system.json")
            if "actual_residual_norm" in pre:
                report["before_normalization"] = {key: pre[key] for key in (
                    "actual_residual_norm", "scaled_state_norm", "maximum_physical_pressure", "certified_residual_lower_bound")}
        if case["mode"] == "conservative":
            assert result.returncode == 0 and report["true_residual_passed"], report
            assert report["actual_velocity_reference_error"] < 2e-7, report
        elif result.returncode != 0:
            assert report["floor_above_tolerance"], report
        native = json.loads((folder / "native_checks.json").read_text())
        report["native_checks"] = native
        if "transpose_values" in native:
            K = matrices["K"]; F = np.array(native["transpose_mean"])
            n = len(F); pressure = (~matrices["velocity_mask"]).astype(float)
            Z = pressure / np.linalg.norm(pressure)
            border = np.block([[K.T, F[:, None]], [Z[None, :], np.zeros((1, 1))]])
            independent = np.linalg.solve(border, np.r_[native["transpose_seed"], 0])
            error = float(np.linalg.norm(independent[:-1]-native["transpose_values"])/max(1, np.linalg.norm(independent[:-1])))
            assert error < 1e-8
            report["native_transpose_reference_error"] = error
        if case["purpose"] == "manufactured":
            report["manufactured_errors"] = json.loads((folder / "manufactured_errors.json").read_text())
            assert report["true_residual_passed"], report
            if case["mode"] == "conservative":
                assert native["mass_moment_norm"] <= 1.1*absolute_tolerance+1e-12
        results.append(report)
        raw[case["name"]] = matrices
        print(f"{case['name']}: return={result.returncode}, floor/tol={report['absolute_residual_floor']/absolute_tolerance:.3e}, true_pass={report['true_residual_passed']}", flush=True)

    comparisons = []
    base = next(c for c in results if c["mode"] == "conservative" and c["purpose"] == "audit")
    for c in results:
        if c["mode"] == "conservative" and c["purpose"] == "audit" and c["dim"] == 2 and c["refinement"] == 1 and c["beta"] == .8 and c["purpose"] == "audit":
            if c["rho_star"] == 1:
                a, b = raw[base["name"]], raw[c["name"]]
                assert a["keys"] == b["keys"]
                error = np.linalg.norm(a["physical_matrix"]-b["physical_matrix"])/max(1, np.linalg.norm(a["physical_matrix"]))
                assert error < 1e-12
                comparisons.append(dict(first=base["name"], second=c["name"], error=float(error)))
            assert abs(c["reference_objective"]-base["reference_objective"]) < 1e-10

    finite_differences = []
    model_comparison = {}
    if not args.quick:
        original = next(c for c in results if c["mode"] == "normalized" and c["tolerance"] == 1e-4)
        A, B = raw[original["name"]], raw[base["name"]]
        velocity = A["velocity_mask"]
        assert np.linalg.norm(A["K"][velocity]-B["K"][velocity]) < 1e-12
        assert np.linalg.norm(A["b"]-B["b"]) < 1e-12
        difference = B["reference_state"]-A["reference_state"]
        model_comparison = dict(
            original_reference="L-completed bordered diagnostic; not an exact solution of the original incompatible equations",
            unchanged_momentum_matrix_error=float(np.linalg.norm(A["K"][velocity]-B["K"][velocity])),
            unchanged_rhs_error=float(np.linalg.norm(A["b"]-B["b"])),
            continuity_relative_difference=float(np.linalg.norm(A["K"][~velocity]-B["K"][~velocity])/np.linalg.norm(A["K"][~velocity])),
            velocity_relative_difference=float(np.linalg.norm(difference[velocity])/np.linalg.norm(A["reference_state"][velocity])),
            objective_difference=base["reference_objective"]-original["reference_objective"])
        inc = next(c for c in results if c["mode"] == "normalized" and c["beta"] == 0)
        cons = next(c for c in results if c["mode"] == "conservative" and c["beta"] == 0)
        assert np.linalg.norm(raw[inc["name"]]["K"]-raw[cons["name"]]["K"]) < 1e-12
        fd_base = next(c for c in results if c["purpose"] == "fd-base")
        for parameter, steps in [("beta", [.1, .02, .004]), ("load", [.001])]:
            predicted = fd_base[f"reference_{parameter}_derivative"]
            assert abs(predicted) > 1e-10
            for h in steps:
                pair = [next(c for c in results if c.get("fd_parameter") == parameter
                             and c.get("fd_step") == h and c.get("fd_sign") == sign) for sign in (-1, 1)]
                dense_fd = (pair[1]["reference_objective"]-pair[0]["reference_objective"])/(2*h)
                actual_fd = (pair[1]["actual_objective"]-pair[0]["actual_objective"])/(2*h)
                plus, minus = raw[pair[1]["name"]], raw[pair[0]["name"]]
                predicted_matrix = raw[fd_base["name"]]["dbeta" if parameter == "beta" else "dload"]
                observed_matrix = (plus["K"]-minus["K"])/(2*h) if parameter == "beta" else (plus["b"]-minus["b"])/(2*h)
                matrix_error = np.linalg.norm(observed_matrix-predicted_matrix)/np.linalg.norm(predicted_matrix)
                relative_error = abs(dense_fd-predicted)/abs(predicted)
                actual_error = abs(actual_fd-predicted)/abs(predicted)
                finite_differences.append(dict(parameter=parameter, step=h, predicted=predicted,
                                               dense_fd=dense_fd, actual_fd=actual_fd,
                                               relative_error=relative_error, actual_relative_error=actual_error,
                                               dense_taylor_remainder=abs(pair[1]["reference_objective"]-fd_base["reference_objective"]-h*predicted),
                                               actual_taylor_remainder=abs(pair[1]["actual_objective"]-fd_base["actual_objective"]-h*predicted),
                                               operator_direction_error=float(matrix_error)))
                if h == steps[-1]:
                    assert relative_error < 2e-5 and actual_error < 2e-5 and matrix_error < 2e-5
    convergence = []
    if not args.quick:
        for dim in (2, 3):
            for mode in ("normalized", "conservative"):
                rows = sorted([c for c in results if c["purpose"] == "manufactured" and c["dim"] == dim and c["mode"] == mode and c["ranks"] == 1], key=lambda c:c["refinement"])
                for old, new in zip(rows, rows[1:]):
                    rates = {k:float(np.log2(old["manufactured_errors"][k]/new["manufactured_errors"][k])) for k in ("velocity_l2", "pressure_l2", "mass_divergence_l2")}
                    assert rates["velocity_l2"] > 2.7 and rates["pressure_l2"] > 1.8 and rates["mass_divergence_l2"] > 1.8
                    convergence.append(dict(dim=dim,mode=mode,coarse=old["refinement"],fine=new["refinement"],rates=rates))
                assert rows[-1]["manufactured_errors"]["velocity_l2"] < rows[0]["manufactured_errors"]["velocity_l2"]
                assert rows[-1]["manufactured_errors"]["pressure_l2"] < rows[0]["manufactured_errors"]["pressure_l2"]
    summary = dict(build=args.build, manufactured_convergence=convergence, cases=results, physical_matrix_comparisons=comparisons,
                   model_comparison=model_comparison,
                   finite_differences=finite_differences, diagnostic_checks_passed=True,
                   conservative_parameter_opt_in=True, production_adjoint_enabled=False)
    (args.output / f"summary-{args.build}.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
