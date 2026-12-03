#!/usr/bin/env python3
"""Run actual ASPECT assemblies and a separately computed dense M2a oracle.

No candidate Tvmult or production solver is used to construct the reference
transpose, nullspaces or bordered inverse. Dense exports stay outside the repo.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.linalg import solve, svd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def scaled_error(a, b):
    return float(np.linalg.norm(a - b) / max(1.0, np.linalg.norm(b)))


def audit(path, case):
    data = json.loads(path.read_text())
    nv, np_ = data["nv"], data["np"]
    n = nv + np_
    free = np.flatnonzero(np.array(data["constrained"]) == 0)
    E = np.array(data["embedding"]).reshape(n, n)[:, free]
    full = np.array(data["matrix"]).reshape(n, n)
    K = full[np.ix_(free, free)]
    raw = np.array(data["raw_matrix"]).reshape(n, n)
    checks = {}

    def check(name, actual, expected, tolerance=2e-10):
        error = scaled_error(np.asarray(actual), np.asarray(expected))
        checks[name] = error
        if not np.isfinite(error) or error >= tolerance:
            raise AssertionError(f"{case['name']}: {name} error={error:.6g}")

    check("constraint_condensation", K, E.T @ raw @ E)
    p = (free >= nv).astype(float)
    P = np.eye(len(free))
    if data["compatibility"]:
        v = np.array(data["pressure_integrals"])[free]
        P -= np.outer(v, p) / data["volume"]
        check("shape_integrals_partition_of_unity", v.sum(), data["volume"])
    check("assembled_rhs", np.array(data["rhs"])[free], P @ E.T @ data["raw_rhs"])
    before = np.array(data["compatibility_input"])[free]
    after = np.array(data["compatibility_output"])[free]
    check("actual_rhs_compatibility", after, P @ before)
    y = np.cos(np.arange(len(free)) + 0.41)
    check("rhs_map_transpose_dot", y @ after, (P.T @ y) @ before)
    check("rhs_map_idempotence", P @ P, P)

    for label in range(3):
        x = np.array(data[f"x{label}"])[free]
        y = np.array(data[f"y{label}"])[free]
        ax = np.array(data[f"Kx{label}"])[free]
        aty = np.array(data[f"KTy{label}"])[free]
        check(f"action_{label}", ax, K @ x)
        check(f"transpose_action_{label}", aty, K.T @ y)
        check(f"dot_{label}", y @ ax, x @ aty)
        check(f"add_{label}", np.array(data[f"add{label}"])[free], y + K @ x)
        check(f"transpose_add_{label}", np.array(data[f"Tadd{label}"])[free], x + K.T @ y)
        check(f"residual_{label}", np.array(data[f"residual{label}"])[free], y - K @ x)

    U, singular, Vh = svd(K)
    rank = int(np.sum(singular > 1e-11 * singular[0]))
    nullity = len(free) - rank
    if nullity != 1:
        raise AssertionError(f"{case['name']}: expected one pressure null mode, found {nullity}")
    N = Vh[rank:].T
    L = U[:, rank:]
    check("right_null", K @ N, np.zeros_like(N))
    check("left_null", K.T @ L, np.zeros_like(L))
    check("constant_pressure_null", K @ p, np.zeros_like(p))
    check("constant_pressure_span", N @ N.T @ p, p)

    F = E.T @ np.array(data["gauge_integrals"])
    check("gauge_partition_of_unity", F @ p, 1.0)
    normalizer = np.eye(len(free)) - np.outer(p, F)
    offset = np.array(data["normalization_offset"])[free]
    check("normalization_affine_offset", offset, p * (1.7 if case["gauge"] == "surface" else 0))
    input_ = np.array(data["normalization_input"])[free]
    output = np.array(data["normalization_output"])[free]
    check("actual_pressure_normalization", output, normalizer @ input_ + offset)
    check("normalization_idempotence", normalizer @ normalizer, normalizer)
    seed = np.cos(np.arange(len(free)) * 0.31)
    check("normalization_transpose_dot", seed @ (output - offset), (normalizer.T @ seed) @ input_)

    # A true independent bordered reference: preserve both left-null forcing
    # and pressure gauge. An incompatible RHS must produce a nonzero multiplier.
    border = np.block([[K, L], [F[None, :], np.zeros((1, 1))]])
    truth = np.sin(np.arange(len(free)) * 0.43)
    truth -= p * (F @ truth)
    b = K @ truth
    reference = solve(border, np.r_[b, 0], assume_a="gen")
    check("bordered_primal", reference[:-1], truth, 2e-9)
    check("compatible_multiplier", reference[-1], 0)
    incompatible = solve(border, np.r_[b + 0.25 * L[:, 0], 0], assume_a="gen")
    check("incompatible_multiplier_detected", incompatible[-1], 0.25)

    j = seed - N @ (N.T @ seed)
    dual = solve(border.T, np.r_[j, 0], assume_a="gen")
    check("bordered_transpose_residual", K.T @ dual[:-1], j)
    check("gauge_invariant_seed_multiplier", dual[-1], 0)
    check("inverse_duality", j @ reference[:-1], dual[:-1] @ b)
    raw_dual = solve(border.T, np.r_[seed, 0], assume_a="gen")
    check("raw_seed_transpose_border", K.T @ raw_dual[:-1] + F * raw_dual[-1], seed)
    check("raw_seed_gauge_multiplier", raw_dual[-1], float((N.T @ seed)[0] / (N.T @ F)[0]))
    check("dual_left_gauge", L.T @ raw_dual[:-1], np.zeros(1))
    # A second gauge changes only primal pressure for compatible data.
    G = p / (p @ p)
    alternative = np.block([[K, L], [G[None, :], np.zeros((1, 1))]])
    alt = solve(alternative, np.r_[b, 0], assume_a="gen")
    check("gauge_invariant_objective", j @ alt[:-1], j @ reference[:-1])

    actual_b = np.array(data["rhs"])[free]
    actual = solve(border, np.r_[actual_b, 0], assume_a="gen")
    defect = float(np.linalg.norm(L.T @ actual_b) / max(np.linalg.norm(actual_b), 1e-30))
    check("real_rhs_multiplier_equals_left_defect", actual[-1], (L.T @ actual_b)[0])
    check("real_rhs_augmented_residual", K @ actual[:-1] + L[:, 0] * actual[-1], actual_b)
    coords = np.array(data["coordinates"]).reshape(n, data["dimension"])
    rho = np.exp(case["beta"] * (1 - coords[free, -1])) * p
    candidate_error = float(np.linalg.norm(K.T @ rho) / max(np.linalg.norm(K) * np.linalg.norm(rho), 1e-30))
    scaling = np.where(free >= nv, data["scaling"], 1)
    physical = K / scaling[:, None] / scaling[None, :]
    physical_left = scaling * L[:, 0]
    physical_left /= np.linalg.norm(physical_left)
    physical_b = actual_b / scaling
    physical_defect = float(abs(physical_left @ physical_b) / max(np.linalg.norm(physical_b), 1e-30))
    check("physical_left_null", physical.T @ physical_left, np.zeros(len(free)))
    report = {
        **case, "dofs_full": n, "dofs_free": len(free), "rank": rank,
        "nontrivial_constraint_rows": int(np.sum(np.sum(np.abs(E), axis=1) > 0) - len(free)),
        "nullity": nullity, "rank_gap": float(singular[-2] / singular[0]),
        "nonsymmetry": float(np.linalg.norm(K-K.T)/np.linalg.norm(K)),
        "wrong_symmetric_transpose_error": scaled_error(K @ np.array(data["y0"])[free], K.T @ np.array(data["y0"])[free]),
        "left_velocity_norm": float(np.linalg.norm(L[free < nv])),
        "rho_pressure_only_left_null_residual": candidate_error,
        "real_rhs_relative_left_defect": defect,
        "real_rhs_physical_relative_left_defect": physical_defect,
        "real_rhs_border_multiplier": float(actual[-1]),
        "real_rhs_compatible_at_1e-10": bool(defect < 1e-10),
        "rhs_map_nonorthogonality": float(np.linalg.norm(P-P.T)),
        "normalizer_nonorthogonality": float(np.linalg.norm(normalizer-normalizer.T)),
        "max_check_error": max(checks.values()), "checks": checks,
    }
    # Coordinate/component sorting makes MPI numbering irrelevant. Undo both
    # pressure row and pressure unknown scaling before comparing assemblies.
    component = np.array(data["components"])
    keys = [(int(component[i]), *np.round(coords[i], 12)) for i in free]
    order = sorted(range(len(free)), key=lambda i: keys[i])
    return report, physical[np.ix_(order, order)], sorted(keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", choices=["debug", "release"], required=True)
    parser.add_argument("--output", type=Path, default=Path("/tmp/aspect-compressibility-m2a"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    binary = ROOT / ("build-no-unity" if args.build == "debug" else "build-adjoint-release") / "aspect"
    plugin = args.output / f"plugin-{args.build}" / f"libadjoint_stokes_matrix_oracle.{args.build}.so"
    if not plugin.exists():
        plugin = plugin.with_suffix(".dylib")
    cases = []
    for dim, refinement in [(2, 1), (2, 2), (3, 1)]:
        for mode, beta, load, scale, gauge, ranks in [
            ("incompressible", 0, .1, 2.3, "surface", 1),
            ("implicit", 0, .1, 2.3, "surface", 1),
            ("implicit", .8, 0, 2.3, "surface", 1),
            ("implicit", .8, .1, .1, "surface", 1),
            ("implicit", .8, .1, 2.3, "surface", 1),
            ("implicit", .8, .1, 10, "volume", 1),
            ("implicit", .8, .1, 2.3, "surface", 2),
        ]:
            if args.quick and (dim != 2 or refinement != 1 or scale != 2.3 or ranks != 1):
                continue
            case = dict(dim=dim, refinement=refinement, mode=mode, beta=beta,
                        load=load, scale=scale, gauge=gauge, ranks=ranks)
            case["name"] = f"{args.build}-{dim}d-r{refinement}-{mode}-b{beta}-f{load}-s{scale}-{gauge}-mpi{ranks}"
            cases.append(case)
    if not args.quick:
        base = next(c for c in cases if c["dim"] == 2 and c["refinement"] == 1
                    and c["beta"] == .8 and c["load"] == .1 and c["scale"] == 2.3 and c["ranks"] == 1)
        for ranks in (1, 2):
            case = dict(base, ranks=ranks, hanging=True)
            case["name"] = base["name"].replace("mpi1", f"hanging-mpi{ranks}")
            cases.append(case)
        case = dict(base, refinement=3)
        case["name"] = base["name"].replace("-r1-", "-r3-")
        cases.append(case)
        for refinement in (1, 2):
            case = dict(base, beta=.2, refinement=refinement)
            case["name"] = base["name"].replace("-r1-", f"-r{refinement}-").replace("-b0.8-", "-b0.2-")
            cases.append(case)
    reports = []
    comparisons = []
    physical_groups = {}
    for case in cases:
        folder = args.output / case["name"]
        folder.mkdir(parents=True, exist_ok=True)
        prm = (f"set Dimension = {case['dim']}\nset Additional shared libraries = {plugin}\n"
               f"set Output directory = {folder}/\n" + (HERE / "box.prm").read_text())
        prm += (f"\nset Pressure normalization = {case['gauge']}\nsubsection Mesh refinement\n"
                f"set Initial global refinement = {case['refinement']}\nend\n"
                "subsection Adiabatic conditions model\nsubsection Function\n"
                f"set Function expression = 0;0;exp({case['beta']}*depth)\nend\nend\n")
        if case["mode"] == "incompressible":
            prm += "subsection Formulation\nset Mass conservation = incompressible\nend\n"
        if case["dim"] == 3:
            prm += "subsection Boundary velocity model\nset Zero velocity boundary indicators = left, right, bottom, top, front, back\nend\n"
        if case.get("hanging"):
            prm += ("subsection Mesh refinement\nset Initial adaptive refinement = 1\n"
                    "set Strategy = minimum refinement function\n"
                    "subsection Minimum refinement function\nset Coordinate system = cartesian\n"
                    "set Variable names = x,y\nset Function expression = if(x<0.5,2,1)\nend\nend\n")
        (folder / "input.prm").write_text(prm)
        env = dict(os.environ, M2A_LOAD=str(case["load"]), M2A_SCALING=str(case["scale"]),
                   M2A_COMPRESSIBLE=str(int(case["mode"] == "implicit")), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        command = [str(binary), str(folder / "input.prm")]
        if case["ranks"] > 1:
            command = ["mpirun", "-np", str(case["ranks"])] + command
        with (folder / "run.log").open("w") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
        report, physical, keys = audit(folder / "matrix.json", case)
        if case.get("hanging") and not report["nontrivial_constraint_rows"]:
            raise AssertionError("Adaptive fixture did not exercise hanging-node constraints")
        reports.append(report)
        group = (case["dim"], case["refinement"], case["mode"], case["beta"], case["load"], case.get("hanging", False))
        if group in physical_groups:
            old_matrix, old_keys, old_case = physical_groups[group]
            assert keys == old_keys
            error = scaled_error(physical, old_matrix)
            assert error < 2e-11, (case["name"], "physical scaling/MPI matrix mismatch", error)
            comparisons.append(dict(first=old_case, second=case["name"], error=error))
        else:
            physical_groups[group] = physical, keys, case["name"]
        print(f"{case['name']}: max_check={report['max_check_error']:.3e}, real_rhs_defect={report['real_rhs_relative_left_defect']:.3e}", flush=True)
    result = dict(build=args.build, cases=reports, scaling_mpi_comparisons=comparisons,
                  diagnostic_checks_passed=True,
                  production_compatibility_gate_passed=all(r["real_rhs_compatible_at_1e-10"] for r in reports))
    (args.output / f"summary-{args.build}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
