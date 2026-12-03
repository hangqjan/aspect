#!/usr/bin/env python3
"""Preserve actual M2b matrix/seed/output evidence and source provenance."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUNTIME=Path('/tmp/aspect-conservative-m2b')
DEST=HERE/'validation'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    DEST.mkdir(parents=True,exist_ok=True)
    metrics={};manifest={}
    for build in ('debug','release'):
        data=json.loads((RUNTIME/f'summary-{build}.json').read_text())
        assert data['checks_passed'] and len(data['cases'])>=50
        shutil.copy2(RUNTIME/f'summary-{build}.json',DEST/f'summary-{build}.json')
        for row in data['cases']:
            folder=RUNTIME/row['name'];target=DEST/'cases'/row['name'];target.mkdir(parents=True,exist_ok=True)
            for name in ('input.prm','run.log','m2b.json','solver_controls.json'):
                shutil.copy2(folder/name,target/name)
            for name in ('final_system.json',):
                source=folder/name;output=target/(name+'.gz')
                with output.open('wb') as raw:
                    with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as out:out.write(source.read_bytes())
                manifest[str(output.relative_to(DEST))]=dict(source_sha256=sha(source),gzip_sha256=sha(output))
        metrics[build]=dict(cases=len(data['cases']),max_iterations=max(r['iterations'] for r in data['cases']),
            max_reference_error=max(r['reference_error'] for r in data['cases']),
            max_true_tolerance_ratio=max(r['true_residual']/r['tolerance'] for r in data['cases']),
            max_independent_residual=max(r['independent_residual'] for r in data['cases']))
        for pattern in ('*'+build+'*.log',):
            for p in RUNTIME.glob(pattern):shutil.copy2(p,DEST/p.name)
    files=[ROOT/p for p in ('include/aspect/adjoint/operators/stokes_adjoint_solver.h',
                           'source/adjoint/operators/stokes_adjoint_distributed.cc','source/adjoint/operators/stokes_assembly_access.cc')]
    files += [p for p in HERE.iterdir() if p.is_file()]
    (DEST/'metadata.json').write_text(json.dumps(dict(date='2026-12-03',head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},metrics=metrics,compressed_snapshot_manifest=manifest,
        build_jobs=6,production_M3a_enabled=False),indent=2)+'\n')
    print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
