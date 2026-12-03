#!/usr/bin/env python3
"""Real native ASPECT re-solves, derivative acceptance, and synthetic inversion.

Run under ../m3b/memory/guarded_run.py to bound the complete subprocess tree.
Each case retains its PRM, environment, native output, and JSON result.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


class Runs:
    def __init__(self, args):
        self.args = args
        self.count = 0
        args.output.mkdir(parents=True, exist_ok=True)

    def run(self, label, objective="full geoid", control="rho", epsilon=0,
            phase="reduced", tolerance="1e-12", pressure_scale=2.3,
            initial_pressure=0, m1=0, m2=0, target=""):
        self.count += 1
        folder = self.args.output / f"{self.count:04d}-{label}"
        folder.mkdir(exist_ok=True)
        prm = HERE.joinpath("base.prm").read_text().replace(
            "Linear solver tolerance = 1e-12", f"Linear solver tolerance = {tolerance}")
        if "geoid" in objective:
            surface = objective not in ("CMB geoid", "volume geoid")
            cmb = objective not in ("surface geoid", "volume geoid")
            prm += ("\nsubsection Postprocess\n subsection Geoid\n"
                    f" set Include surface topography contribution = {str(surface).lower()}\n"
                    f" set Include CMB topography contribution = {str(cmb).lower()}\n end\nend\n")
        prm = (f"set Dimension = 3\nset Additional shared libraries = {self.args.plugin}\n"
               f"set Output directory = {folder}/\n" + prm)
        folder.joinpath("run.prm").write_text(prm)
        settings = dict(PROTOTYPE_OBJECTIVE=objective, PROTOTYPE_CONTROL=control,
                        PROTOTYPE_EPSILON=str(epsilon), PROTOTYPE_PHASE=phase,
                        PROTOTYPE_PRESSURE_SCALE=str(pressure_scale),
                        PROTOTYPE_INITIAL_PRESSURE=str(initial_pressure),
                        PROTOTYPE_M1=str(m1), PROTOTYPE_M2=str(m2),
                        PROTOTYPE_TARGET_COEFFICIENTS=str(target),
                        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        folder.joinpath("environment.json").write_text(json.dumps(settings, indent=2))
        with folder.joinpath("run.log").open("w") as log:
            subprocess.run([str(self.args.aspect), str(folder / "run.prm")],
                           env=dict(os.environ, **settings), stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=120)
        result = json.loads(folder.joinpath("fixed-vjp.json" if phase == "fixed"
                                            else "prototype.json").read_text())
        result["folder"] = str(folder)
        return result

    def save(self, name, data):
        self.args.output.joinpath(name + ".json").write_text(json.dumps(data, indent=2) + "\n")

    def fixed(self):
        rows = []
        for objective in ("surface topography", "CMB topography", "mixed topography",
                          "surface geoid", "CMB geoid", "full geoid"):
            if self.args.objective and objective != self.args.objective:
                continue
            rows.append(dict(objective=objective, result=self.run("fixed", objective, phase="fixed")))
            self.save("fixed-summary", rows)
            print("fixed passed:", objective, flush=True)

    def taylor(self):
        rows = []
        for objective in ("surface topography", "CMB topography", "mixed topography",
                          "surface geoid", "CMB geoid", "full geoid"):
            if self.args.objective and objective != self.args.objective:
                continue
            base = self.run("taylor-base", objective)
            for control in ("eta", "rho", "mixed"):
                # Large enough to resolve weak eta curvature above solver noise.
                steps = [.08, .04, .02] if control == "eta" else [.02, .01, .005]
                positive = [self.run("taylor-plus", objective, control, h) for h in steps]
                negative = self.run("taylor-minus", objective, control, -steps[-1])
                gradient = base[control]
                remainder = [abs(r["objective"] - base["objective"] - h * gradient)
                             for r, h in zip(positive, steps)]
                orders = [math.log2(remainder[i] / remainder[i+1]) for i in (0, 1)]
                fd = (positive[-1]["objective"] - negative["objective"]) / (2 * steps[-1])
                half_step = steps[-1] / 2
                half_plus = self.run("central-half-plus", objective, control, half_step)
                half_minus = self.run("central-half-minus", objective, control, -half_step)
                fd_half = (half_plus["objective"] - half_minus["objective"]) / (2 * half_step)
                extrapolated = (4 * fd_half - fd) / 3
                error = abs(extrapolated - gradient)
                # Fixed, declared acceptance target; retain failures for diagnosis.
                passed = error < 1e-9 + 1e-5 * abs(gradient) and min(orders) > 1.8
                row = dict(objective=objective, control=control, steps=steps,
                           gradient=gradient, central_difference=fd,
                           central_half_difference=fd_half,
                           richardson_difference=extrapolated, error=error,
                           remainders=remainder, orders=orders, passed=passed, base=base,
                           positive=positive, negative=negative,
                           half_positive=half_plus, half_negative=half_minus)
                rows.append(row)
                self.save("taylor-summary", rows)
                print("Taylor:", objective, control, orders, error, passed, flush=True)
        if not all(row["passed"] for row in rows):
            raise RuntimeError("Reduced Taylor acceptance failed; see retained numerical evidence")

    def sensitivity(self):
        rows = []
        for objective in ("mixed topography", "full geoid"):
            base = self.run("sensitivity-base", objective)
            for changes in (dict(initial_pressure=.1), dict(initial_pressure=-.1),
                            dict(tolerance="1e-10"), dict(pressure_scale=.7),
                            dict(pressure_scale=7.1)):
                result = self.run("sensitivity", objective, **changes)
                rows.append(dict(objective=objective, changes=changes,
                                 objective_difference=result["objective"]-base["objective"],
                                 gradient_differences={k: result[k]-base[k] for k in ("eta", "rho", "mixed")},
                                 base=base, result=result))
                self.save("sensitivity-summary", rows)

    def inversion(self):
        import numpy as np
        from scipy.optimize import minimize
        truth = self.run("synthetic-truth", m1=.12, m2=-.08)
        target = Path(truth["folder"]) / "coefficients.txt"
        history = []
        def evaluate(x):
            r = self.run("inversion", m1=x[0], m2=x[1], target=target)
            history.append(dict(parameters=x.tolist(), objective=r["objective"],
                                gradient=[r["rho"], r["rho2"]], folder=r["folder"]))
            self.save("inversion-history", history)
            print("inversion:", history[-1], flush=True)
            return r["objective"], np.array([r["rho"], r["rho2"]])
        result = minimize(evaluate, np.zeros(2), jac=True, method="L-BFGS-B",
                          bounds=[(-.3, .3)] * 2,
                          options=dict(gtol=1e-10, ftol=1e-14, maxiter=30, maxls=12))
        summary = dict(truth=[.12, -.08], recovered=result.x.tolist(),
                       success=bool(result.success), message=str(result.message),
                       objective=float(result.fun), evaluations=result.nfev, iterations=result.nit,
                       reduction=history[0]["objective"] / max(float(result.fun), 1e-300))
        self.save("inversion-summary", summary)
        if not result.success or summary["reduction"] < 1e4 or max(abs(result.x-np.array([.12,-.08]))) > 1e-3:
            raise RuntimeError("Synthetic inversion acceptance failed")

    def density_point(self):
        # Exercise both inversion coordinates away from the zero-control point.
        point = [.12, -.08]
        base = self.run("nonzero-base", m1=point[0], m2=point[1])
        rows = []
        for i, key in enumerate(("rho", "rho2")):
            differences = []
            for h in (.005, .0025):
                values = []
                for sign in (1, -1):
                    x = point.copy()
                    x[i] += sign * h
                    values.append(self.run("nonzero-density", m1=x[0], m2=x[1])["objective"])
                differences.append((values[0] - values[1]) / (2 * h))
            fd = (4 * differences[1] - differences[0]) / 3
            error = abs(fd - base[key])
            rows.append(dict(direction=key, central_differences=differences,
                             extrapolated=fd, gradient=base[key], error=error,
                             passed=error < 1e-9 + 1e-5 * abs(base[key])))
            self.save("nonzero-density-summary", dict(point=point, rows=rows, base=base))
            print("Nonzero density:", key, error, rows[-1]["passed"], flush=True)
        if not all(r["passed"] for r in rows):
            raise RuntimeError("Nonzero density-point VJP acceptance failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aspect", type=Path, required=True)
    p.add_argument("--plugin", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--suite", choices=["fixed", "taylor", "sensitivity", "density_point", "inversion", "all"], default="all")
    p.add_argument("--objective", help="Limit fixed/Taylor suites to one objective")
    args = p.parse_args()
    runs = Runs(args)
    for suite in ("fixed", "taylor", "sensitivity", "density_point", "inversion"):
        if args.suite in (suite, "all"):
            getattr(runs, suite)()


if __name__ == "__main__":
    main()
