#!/usr/bin/env python3
"""Audit the actual forward solve and an explicitly experimental discretization."""

import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.linalg import solve, svd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read_system(path):
    d = json.loads(path.read_text())
    nv, np_ = d["nv"], d["np"]
    n = nv + np_
    free = np.flatnonzero(np.array(d["constrained"]) == 0)
    K = np.array(d["matrix"]).reshape(n, n)[np.ix_(free, free)]
    b = np.array(d["rhs"])[free]
    xyz = np.array(d["coordinates"]).reshape(n, d["dimension"])[free]
    component = np.array(d["components"])[free]
    pressure = (free >= nv).astype(float)
    scaling = np.where(pressure, d["scaling"], 1)
    j = np.sin(.3 + xyz @ np.arange(1, d["dimension"] + 1) + .4 * component) * (1-pressure)
    U, singular, Vh = svd(K)
    rank = int(np.sum(singular > 1e-11 * singular[0]))
    assert len(free) - rank == 1, (path, "unexpected nullity")
    L = U[:, -1]
    F = pressure / pressure.sum()
    # Conservative analytic left mode has no parameter dependence. For the
    # original incompatible problem L is an oracle completion, not a new solve.
    Z = pressure / np.linalg.norm(pressure) if d["conservative"] else L
    border = np.block([[K, Z[:, None]], [F[None, :], np.zeros((1, 1))]])
    reference = solve(border, np.r_[b, 0])
    dual = solve(border.T, np.r_[j, 0])
    assert np.linalg.norm(border @ reference - np.r_[b, 0]) < 1e-11
    assert np.linalg.norm(border.T @ dual - np.r_[j, 0]) < 1e-10
    dbeta = np.array(d["matrix_beta_derivative"]).reshape(n, n)[np.ix_(free, free)]
    dload = np.array(d["rhs_load_derivative"])[free]
    physical_left = scaling * L
    physical_left /= np.linalg.norm(physical_left)
    floor = float(abs(L @ b))
    report = dict(dofs=len(free), scaled_rhs_norm=float(np.linalg.norm(b)),
                  left_null_absolute_residual=float(np.linalg.norm(K.T @ L)),
                  absolute_residual_floor=floor, relative_residual_floor=floor/max(np.linalg.norm(b), 1e-30),
                  physical_relative_floor=float(abs(physical_left @ (b/scaling))/max(np.linalg.norm(b/scaling), 1e-30)),
                  constant_pressure_right_residual=float(np.linalg.norm(K @ pressure)/np.linalg.norm(K)),
                  constant_pressure_left_residual=float(np.linalg.norm(K.T @ pressure)/np.linalg.norm(K)),
                  left_velocity_norm=float(np.linalg.norm(L[pressure == 0])),
                  bordered_multiplier=float(reference[-1]), reference_objective=float(j @ reference[:-1]),
                  reference_beta_derivative=float(-dual[:-1] @ dbeta @ reference[:-1]),
                  reference_load_derivative=float(dual[:-1] @ dload))
    if d["conservative"]:
        assert report["constant_pressure_left_residual"] < 1e-12
        assert report["relative_residual_floor"] < 1e-11
    else:
        # A different residual completion is a different modified forward map
        # when b is incompatible. Do not silently choose one as the original.
        alternative = np.block([[K, pressure[:, None]], [F[None, :], np.zeros((1, 1))]])
        alt = solve(alternative, np.r_[b, 0])
        report["completion_choice_velocity_difference"] = float(np.linalg.norm((alt[:-1]-reference[:-1])[pressure == 0]))
        report["completion_choice_objective_difference"] = float(j @ (alt[:-1]-reference[:-1]))
    if "physical_solution" in d:
        x = np.array(d["physical_solution"])[free] / scaling
        residual = K @ x - b
        report["actual_residual_norm"] = float(np.linalg.norm(residual))
        report["actual_relative_residual"] = float(np.linalg.norm(residual)/max(np.linalg.norm(b), 1e-30))
        report["actual_left_residual"] = float(L @ residual)
        report["actual_objective"] = float(j @ x)
        report["actual_velocity_reference_error"] = float(np.linalg.norm((x-reference[:-1])[pressure == 0]))
        report["scaled_state_norm"] = float(np.linalg.norm(x))
        report["maximum_physical_pressure"] = float(np.max(np.abs(np.array(d["physical_solution"])[free][pressure == 1])))
        # A computed SVD mode has finite residual. Include its error times
        # ||x|| when testing a bound, especially before pressure normalization.
        report["certified_residual_lower_bound"] = max(0, floor-report["left_null_absolute_residual"]*np.linalg.norm(x))
        assert np.linalg.norm(residual)+1e-12 >= report["certified_residual_lower_bound"]
    keys = [(int(c), *np.round(p, 12)) for c, p in zip(component, xyz)]
    order = sorted(range(len(free)), key=lambda i: keys[i])
    return report, dict(K=K, b=b, dbeta=dbeta, dload=dload,
                        reference_state=reference[:-1], velocity_mask=(pressure == 0),
                        physical_matrix=(K/scaling[:, None]/scaling[None, :])[np.ix_(order, order)],
                        keys=sorted(keys))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, choices=["debug", "release"])
    parser.add_argument("--output", type=Path, default=Path("/tmp/aspect-compressibility-m2c"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    build = "build-no-unity" if args.build == "debug" else "build-adjoint-release"
    binary = ROOT / build / "aspect"
    material = Path("/tmp/aspect-compressibility-m2a") / f"plugin-{args.build}" / f"libadjoint_stokes_matrix_oracle.{args.build}.so"
    plugin = args.output / f"plugin-{args.build}" / f"libadjoint_stokes_compatibility_probe.{args.build}.so"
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

    results = []
    raw = {}
    for case in cases:
        folder = args.output / case["name"]
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("final_system.json", "assembled_system.json", "solver_controls.json"):
            (folder / name).unlink(missing_ok=True)
        prm = (f"set Dimension = {case['dim']}\nset Additional shared libraries = {material}, {plugin}\n"
               f"set Output directory = {folder}/\n" + template)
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
        if case["dim"] == 3:
            prm += "subsection Boundary velocity model\nset Zero velocity boundary indicators = left, right, bottom, top, front, back\nend\n"
        (folder / "input.prm").write_text(prm)
        command = [str(binary), str(folder / "input.prm")]
        if case["ranks"] > 1:
            command = ["mpirun", "-np", str(case["ranks"])] + command
        env = dict(os.environ, M2C_CONTINUITY=case["mode"], M2A_LOAD=str(case["load"]),
                   M2A_SCALING=str(case["scaling"]), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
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
        results.append(report)
        raw[case["name"]] = matrices
        print(f"{case['name']}: return={result.returncode}, floor/tol={report['absolute_residual_floor']/absolute_tolerance:.3e}, true_pass={report['true_residual_passed']}", flush=True)

    comparisons = []
    base = next(c for c in results if c["mode"] == "conservative" and c["purpose"] == "audit")
    for c in results:
        if c["mode"] == "conservative" and c["purpose"] == "audit" and c["dim"] == 2 and c["refinement"] == 1 and c["beta"] == .8:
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
    summary = dict(build=args.build, cases=results, physical_matrix_comparisons=comparisons,
                   model_comparison=model_comparison,
                   finite_differences=finite_differences, diagnostic_checks_passed=True,
                   conservative_is_experimental=True, production_adjoint_enabled=False)
    (args.output / f"summary-{args.build}.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
