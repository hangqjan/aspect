#!/usr/bin/env python3
"""Archive complete native acceptance snapshots, nullspaces and provenance."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["VECLIB_MAXIMUM_THREADS"]="1"
import numpy as np
from scipy.linalg import svd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime",type=Path,default=Path("/tmp/aspect-conservative-acceptance"))
    parser.add_argument("--destination",type=Path,default=HERE/"validation")
    args=parser.parse_args();dest=args.destination;dest.mkdir(parents=True,exist_ok=True)
    summaries={};jobs=[];metrics={};cross={};comparisons=[];manifest={}
    for build in ("debug","release"):
        summary=json.loads((args.runtime/f"summary-{build}.json").read_text());summaries[build]=summary
        assert len(summary["cases"])==42 and summary["diagnostic_checks_passed"]
        assert all(c["left_nullity"]==c["right_nullity"]==1 for c in summary["cases"])
        assert all(c["true_residual_passed"] for c in summary["cases"] if c["mode"]=="conservative")
        conservative=[c for c in summary["cases"] if c["mode"]=="conservative"]
        metrics[build]=dict(cases=42,conservative_cases=len(conservative),original_false_successes=sum(c["reported_success_but_true_residual_failed"] for c in summary["cases"]),
            max_native_reference_vjp_error=max(c["native_checks"]["reference_error"] for c in summary["cases"]),
            max_native_transpose_reference_error=max(c.get("native_transpose_reference_error",0) for c in summary["cases"]))
        shutil.copy2(args.runtime/f"summary-{build}.json",dest/f"summary-{build}.json")
        for label in ("build","build-final","build-verified","plugin-build","unit","unit-mpi2","regression","acceptance"):
            source=args.runtime/f"{label}-{build}.log"
            # Build logs use build-<mode>-final/verified and plugin-<mode>-build.
            if label=="build-final":source=args.runtime/f"build-{build}-final.log"
            if label=="build-verified":source=args.runtime/f"build-{build}-verified.log"
            if label=="plugin-build":source=args.runtime/f"plugin-{build}-build.log"
            if source.exists():shutil.copy2(source,dest/source.name)
        for c in summary["cases"]:
            folder=args.runtime/c["name"];target=dest/"cases"/c["name"];target.mkdir(parents=True,exist_ok=True)
            for name in ("input.prm","run.log","solver_controls.json","native_checks.json","manufactured_errors.json"):
                if (folder/name).exists():shutil.copy2(folder/name,target/name)
            for name in ("assembled_system.json","final_system.json"):
                jobs.append((folder/name,target/(name+".gz")))
            d=json.loads((folder/"final_system.json").read_text());n=d["nv"]+d["np"]
            free=np.flatnonzero(np.array(d["constrained"])==0);K=np.array(d["matrix"]).reshape(n,n)[np.ix_(free,free)]
            U,s,Vh=svd(K);rank=int(np.sum(s>1e-11*s[0]));assert rank==len(free)-1
            basis=dict(free_indices=free.tolist(),singular_values=s.tolist(),left=U[:,-1].tolist(),right=Vh[-1].tolist(),rank=rank,
                       left_residual=float(np.linalg.norm(K.T@U[:,-1])),right_residual=float(np.linalg.norm(K@Vh[-1])))
            (target/"nullspaces.json").write_text(json.dumps(basis,separators=(",",":"))+"\n")
            key=c["name"].split("-",1)[1]
            if build=="debug":cross[key]=K
            else:
                error=float(np.linalg.norm(K-cross[key])/max(1,np.linalg.norm(K)));assert error<1e-12
                comparisons.append(dict(case=key,matrix_error=error))
    def compress(pair):
        source,target=pair
        with source.open("rb") as inp,target.open("wb") as raw:
            with gzip.GzipFile(filename="",fileobj=raw,mode="wb",compresslevel=6,mtime=0) as out:shutil.copyfileobj(inp,out)
        return str(target.relative_to(dest)),dict(source_sha256=sha(source),gzip_sha256=sha(target))
    with ThreadPoolExecutor(max_workers=4) as executor:
        for name,value in executor.map(compress,jobs):manifest[name]=value
    rejects=json.loads((args.runtime/"rejections.json").read_text());shutil.copy2(args.runtime/"rejections.json",dest/"rejections.json")
    for row in rejects:
        folder=args.runtime/("reject-"+row["case"]);target=dest/"rejections"/row["case"];target.mkdir(parents=True,exist_ok=True)
        for name in ("input.prm","run.log"):shutil.copy2(folder/name,target/name)
    # Default-vs-explicit normalized and historical default/prototype comparisons.
    checks={}
    d=summaries["release"]
    original=next(c for c in d["cases"] if c["mode"]=="normalized" and c["tolerance"]==1e-4)
    explicit=next(c for c in d["cases"] if c.get("explicit_normalized"))
    a=json.loads((args.runtime/original["name"]/"final_system.json").read_text());b=json.loads((args.runtime/explicit["name"]/"final_system.json").read_text())
    assert a["matrix"]==b["matrix"] and a["rhs"]==b["rhs"]
    checks["default_equals_explicit_normalized_exactly"]=True
    old=HERE.parent/"m2a_compatibility/validation"
    for mode in ("normalized","conservative"):
        case=next(c for c in d["cases"] if c["mode"]==mode and c["dim"]==2 and c["refinement"]==1 and c["load"]==.1 and c["scaling"]==2.3 and c["ranks"]==1)
        current=json.loads((args.runtime/case["name"]/"final_system.json").read_text());previous=json.loads((old/f"release-{mode}-final_system.json").read_text())
        error=float(np.linalg.norm(np.array(current["matrix"])-previous["matrix"])/max(1,np.linalg.norm(previous["matrix"])))
        assert error<1e-14 and np.array_equal(current["rhs"],previous["rhs"])
        checks[mode+"_historical_matrix_error"]=error
    prior=json.loads((HERE.parent/"m1b/validation/metadata.json").read_text())["code_sha256"]
    unchanged=[]
    for name,value in prior.items():
        if name.startswith("unit_tests/"):
            assert sha(ROOT/name)==value,name
            unchanged.append(name)
    files=[ROOT/p for p in ("include/aspect/parameters.h","source/simulator/parameters.cc","include/aspect/simulator/assemblers/stokes.h","source/simulator/assemblers/stokes.cc","source/simulator/assembly.cc","include/aspect/adjoint/operators/stokes_coefficient_vjp.h","source/adjoint/operators/stokes_coefficient_vjp.cc","source/adjoint/operators/stokes_residual_derivative.cc","include/aspect/adjoint/operators/stokes_gauged_diagnostic.h","source/adjoint/operators/stokes_gauged_diagnostic.cc","source/adjoint/operators/stokes_adjoint_solver.cc","unit_tests/adjoint_stokes_conservative.cc")]
    files.extend(p for p in HERE.iterdir() if p.is_file())
    metadata=dict(date="2026-12-03",head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},metrics=metrics,comparisons=checks,cross_build=comparisons,
                  unchanged_prior_test_sources=unchanged,compressed_snapshot_manifest=manifest,
                  build_jobs=6,distributed_M2b_enabled=False,production_M3a_enabled=False)
    (dest/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metrics,indent=2));print(checks)

if __name__=="__main__":main()
