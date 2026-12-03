#!/usr/bin/env python3
"""Compare distributed conservative transpose solves with independent borders."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["VECLIB_MAXIMUM_THREADS"]="1"
import numpy as np
from scipy.linalg import solve

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",choices=["debug","release"],required=True)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--output",type=Path,default=Path("/tmp/aspect-conservative-m2b"))
    args=parser.parse_args();runtime=Path("/tmp/aspect-conservative-acceptance")
    data=json.loads((runtime/f"summary-{args.build}.json").read_text())
    base=next(c for c in data["cases"] if c["mode"]=="conservative" and c["purpose"]=="audit")
    contexts=[base]
    if not args.quick:
        contexts += [c for c in data["cases"] if c["mode"]=="conservative" and c["purpose"] in ("audit","manufactured")
                     and c["ranks"]==1 and c["name"]!=base["name"]]
    binary=ROOT/("build-no-unity" if args.build=="debug" else "build-adjoint-release")/"aspect"
    plugin=args.output/f"plugin-{args.build}"/f"libconservative_m2b.{args.build}.so"
    results=[]
    for context in contexts:
        for ranks in (1,2):
            for mode in (("raw","velocity","gauge invariant") if context["name"]==base["name"] else ("raw","velocity")):
                name=context["name"]+f"-m2b-{mode}-np{ranks}";folder=args.output/name;folder.mkdir(parents=True,exist_ok=True)
                source=runtime/context["name"]
                prm=(source/"input.prm").read_text().replace(str(source)+"/",str(folder)+"/")
                prm=re.sub(r"(?m)^set Additional shared libraries = (.*)$",lambda m:m.group(0)+", "+str(plugin),prm)
                prm=re.sub(r"(?m)^(\s*set List of postprocessors = .*)$",r"\1, conservative distributed transpose checks",prm)
                (folder/"input.prm").write_text(prm)
                command=[str(binary),str(folder/"input.prm")]
                if ranks>1:command=["mpirun","-np",str(ranks)]+command
                env=dict(os.environ,M2C_CONTINUITY="conservative",M2A_LOAD=str(context["load"]),
                         M2A_SCALING=str(context["scaling"]),ACCEPTANCE_BETA=str(context["beta"]),M2B_SEED=mode,OMP_NUM_THREADS="1")
                with (folder/"run.log").open("w") as log:
                    process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    try: code=process.wait(timeout=180)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=10);raise
                if code:raise RuntimeError(f"M2b run failed: {folder}")
                d=json.loads((folder/"final_system.json").read_text());result=json.loads((folder/"m2b.json").read_text())
                n=d["nv"]+d["np"];free=np.flatnonzero(np.array(d["constrained"])==0)
                K=np.array(d["matrix"]).reshape(n,n)[np.ix_(free,free)]
                j=np.array(result["seed"])[free];F=np.array(result["mean"])[free];answer=np.array(result["answer"])[free]
                Z=(free>=d["nv"]).astype(float);Z/=np.linalg.norm(Z)
                border=np.block([[K.T,F[:,None]],[Z[None,:],np.zeros((1,1))]])
                reference=solve(border,np.r_[j,0]);observed=np.r_[answer,result["multiplier"]]
                residual=np.linalg.norm(border@observed-np.r_[j,0]);error=np.linalg.norm(answer-reference[:-1])/max(1,np.linalg.norm(reference[:-1]))
                assert result["true_residual"]<=1.05*result["tolerance"]
                assert residual<=1.1*result["tolerance"]+1e-13 and error<2e-7,(name,residual,error,result)
                if mode!="raw":assert abs(result["multiplier"])<1e-8
                row=dict(name=name,ranks=ranks,mode=mode,dim=context["dim"],refinement=context["refinement"],scaling=context["scaling"],
                         reference_error=float(error),independent_residual=float(residual),**{k:v for k,v in result.items() if not isinstance(v,list)})
                results.append(row);print(name,"iterations",row["iterations"],"reference error",error,flush=True)
    (args.output/f"summary-{args.build}.json").write_text(json.dumps(dict(build=args.build,cases=results,checks_passed=True),indent=2)+"\n")

if __name__=="__main__":main()
