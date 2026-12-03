#!/usr/bin/env python3
"""Plot final forward residuals and the experimental conservative Taylor test."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    d = json.loads(args.summary.read_text())
    cases = sorted((c for c in d["cases"] if c["mode"] == "normalized" and c["dim"] == 2
                    and c["refinement"] == 1 and c["load"] == .1 and c["beta"] == .8 and c["ranks"] == 1),
                   key=lambda c: c["tolerance"])
    x = [c["tolerance"] for c in cases]
    reported = [c["controls"]["cheap" if c["controls"]["cheap"]["success"] else "expensive"]["last"] for c in cases]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
    ax = axes[0]
    ax.loglog(x, [c["actual_residual_norm"] for c in cases], "o-", label="Actual final residual")
    ax.loglog(x, reported, "s--", label="Solver-reported residual")
    ax.loglog(x, [c["requested_absolute_tolerance"] for c in cases], ":", color="0.35", label="Requested absolute tolerance")
    ax.axhline(cases[0]["absolute_residual_floor"], color="#a84e19", ls="-.", label="Left-null residual floor")
    cons = next(c for c in d["cases"] if c["mode"] == "conservative" and c["purpose"] == "audit")
    ax.loglog([cons["tolerance"]], [cons["actual_residual_norm"]], "*", color="#21794c", ms=11,
              label="Experimental conservative solve")
    ax.set(title="Original normalized model: 2D 2×2", xlabel="Requested relative tolerance", ylabel="Absolute residual norm")
    ax.grid(which="both", alpha=.18)
    ax.legend(fontsize=7.6, loc="best")
    ax = axes[1]
    fd = sorted((f for f in d["finite_differences"] if f["parameter"] == "beta"), key=lambda f: f["step"])
    h = np.array([f["step"] for f in fd])
    remainder = np.array([f["dense_taylor_remainder"] for f in fd])
    ax.loglog(h, remainder, "o-", label="Independent dense reference")
    ax.loglog(h, [f["actual_taylor_remainder"] for f in fd], "x--", label="Actual forward solves")
    ax.loglog(h, remainder[1]*(h/h[1])**2, ":", color="0.35", label="Second-order guide")
    ax.set(title="Experimental conservative model: beta Taylor test", xlabel="Parameter step h", ylabel="|J(beta+h) − J(beta) − h J′(beta)|")
    ax.grid(which="both", alpha=.18)
    ax.legend(fontsize=8)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
