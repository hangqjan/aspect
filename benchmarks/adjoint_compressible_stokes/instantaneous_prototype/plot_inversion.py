#!/usr/bin/env python3
"""Export the actual native-geoid synthetic optimization history."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("history", type=Path)
p.add_argument("output", type=Path)
a = p.parse_args()
rows = json.loads(a.history.read_text())
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
indices = range(len(rows))
ax[0].semilogy(indices, [r["objective"] for r in rows], "o-", ms=3)
ax[0].set(xlabel="Forward/adjoint evaluation", ylabel="Geoid misfit (normalized by G)", title="Native full-geoid density inversion")
for i, truth in enumerate((.12, -.08)):
    line, = ax[1].plot(indices, [r["parameters"][i] for r in rows], "o-", ms=3, label=f"Density amplitude {i+1}")
    ax[1].axhline(truth, color=line.get_color(), ls="--", alpha=.6)
ax[1].set(xlabel="Forward/adjoint evaluation", ylabel="Q1 density amplitude", title="Dashed: synthetic truth")
ax[1].legend(frameon=False, fontsize=8)
for axis in ax:
    axis.grid(alpha=.2)
a.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.output, dpi=180)
fig.savefig(a.output.with_suffix(".pdf"))
