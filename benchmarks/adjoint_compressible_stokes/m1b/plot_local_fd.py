#!/usr/bin/env python3
"""Plot recorded local-coefficient FD errors; these are not reduced gradients."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    for row, dim in enumerate((2, 3)):
        for col, (control, title) in enumerate(((4, "log viscosity"), (2, "reference-density sample"))):
            ax = axes[row][col]
            for label, directory in (("Debug", args.debug), ("Release", args.release)):
                with (directory / f"local_fd_dim_{dim}_rank_0.csv").open() as stream:
                    records = [r for r in csv.DictReader(stream)
                               if int(r["terms"]) == 7 and float(r["pressure_scaling"]) == 1.0
                               and int(r["control"]) == control]
                records.sort(key=lambda r: float(r["step"]))
                if len(records) != 3:
                    raise ValueError(f"Expected three steps for {dim}D {title}")
                ax.loglog([float(r["step"]) for r in records],
                          [max(float(r["scaled_error"]), 1.e-18) for r in records], "o-", label=label)
            ax.set_title(f"{dim}D {title}")
            ax.set_xlabel("FD step h")
            ax.set_ylabel("|FD - VJP| / (1 + |VJP|)")
            ax.grid(True, which="both", alpha=0.25)
            ax.legend()
    fig.suptitle("Local Stokes coefficient pullbacks against independent FE residuals")
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
