#!/usr/bin/env python3
"""Plot the manufactured convergence and discrete conservative moments."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("summary",type=Path);parser.add_argument("output",type=Path)
args=parser.parse_args();d=json.loads(args.summary.read_text())
fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
for mode,style in [("normalized","o--"),("conservative","s-")]:
    rows=sorted([c for c in d["cases"] if c["purpose"]=="manufactured" and c["dim"]==2 and c["ranks"]==1 and c["mode"]==mode],key=lambda c:c["refinement"])
    N=np.array([2**c["refinement"] for c in rows])
    for ax,key,title in zip(axes.flat,["velocity_l2","pressure_l2","mass_divergence_l2","mass_moment_norm"],
                            ["Velocity L2 error","Pressure L2 error","Strong mass divergence L2","Weak conservative moments (coefficient norm)"]):
        values=[c["native_checks"][key] if key=="mass_moment_norm" else c["manufactured_errors"][key] for c in rows]
        ax.loglog(N,values,style,label=mode);ax.set_title(title);ax.set_xlabel("Cells per direction");ax.grid(which="both",alpha=.2);ax.legend()
fig.savefig(args.output,dpi=180);plt.close(fig)
