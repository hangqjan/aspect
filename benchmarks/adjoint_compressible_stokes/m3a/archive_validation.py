#!/usr/bin/env python3
"""Archive complete M3a reduced-gradient evidence without replacing older stages."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUNTIME=Path('/tmp/aspect-conservative-m3a')
DEST=HERE/'validation'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 DEST.mkdir(parents=True,exist_ok=True);metrics={};cross={};pairs=[];manifest={}
 for build in ('debug','release'):
  data=json.loads((RUNTIME/f'summary-{build}.json').read_text());assert data['checks_passed'] and len(data['cases'])==157
  assert len(data['derivative_checks'])==39
  shutil.copy2(RUNTIME/f'summary-{build}.json',DEST/f'summary-{build}.json')
  ratios=[];bounds=[];rates=[];finest_errors=[];relative_errors=[]
  for check in data['derivative_checks']:
   sample=check['samples'][-1];finest_errors.append(sample['error']);relative_errors.append(sample['error']/max(1e-12,abs(sample['adjoint'])))
   rates+=check['taylor_rates']
  for row in data['cases']:
   source=RUNTIME/row['name'];target=DEST/'cases'/row['name'];target.mkdir(parents=True,exist_ok=True)
   paths=[source/p for p in ('input.prm','run.log','m3a.json')]+list(source.glob('controls-rank*.csv'))
   for p in paths:
    shutil.copy2(p,target/p.name);manifest[str((target/p.name).relative_to(DEST))]=sha(target/p.name)
   text=(source/'run.log').read_text(errors='replace')
   match=re.search(r'primal certificate: estimated=(\S+) true=(\S+) tolerance=(\S+)',text);assert match
   estimate,actual,tolerance=map(float,match.groups());assert actual<=1.05*tolerance
   ratios.append(actual/tolerance);bounds.append(dict(case=row['name'],estimated=estimate,true=actual,tolerance=tolerance))
   key=row['name'].split('-',1)[1]
   if build=='debug':cross[key]=row
   else:
    error=max(abs(row[k]-cross[key][k]) for k in ('objective','eta','log eta','rho'));assert error<1e-10
    pairs.append(dict(case=key,max_absolute_output_difference=error))
  (DEST/f'primal-certificates-{build}.json').write_text(json.dumps(bounds,indent=2)+'\n')
  metrics[build]=dict(cases=len(data['cases']),derivative_checks=len(data['derivative_checks']),taylor_rate_count=len(rates),
    min_taylor_rate=min(rates),max_taylor_rate=max(rates),max_finest_fd_absolute_error=max(finest_errors),max_finest_fd_relative_error=max(relative_errors),
    max_primal_true_tolerance_ratio=max(ratios),max_transpose_true_tolerance_ratio=max(r['transpose_true_residual']/r['transpose_tolerance'] for r in data['cases']),
    max_riesz_error=max(r['riesz_error'] for r in data['cases']),max_repository_error=max(r['repository_error'] for r in data['cases']))
  rejections=json.loads((RUNTIME/f'rejections-{build}.json').read_text());assert len(rejections)==7
  shutil.copy2(RUNTIME/f'rejections-{build}.json',DEST/f'rejections-{build}.json')
  for row in rejections:
   folder=RUNTIME/f'reject-{build}-{row["name"]}';target=DEST/'rejections'/f'{build}-{row["name"]}';target.mkdir(parents=True,exist_ok=True)
   for name in ('input.prm','run.log'):shutil.copy2(folder/name,target/name)
  for p in RUNTIME.glob('*'+build+'*.log'):shutil.copy2(p,DEST/p.name)
 old=json.loads((HERE.parent/'m1b/validation/metadata.json').read_text())['code_sha256']
 unchanged=[]
 for name,value in old.items():
  if name.startswith('unit_tests/'):
   assert sha(ROOT/name)==value,name
   unchanged.append(name)
 files=[ROOT/p for p in ('source/adjoint/core/instantaneous_stokes_workflow.cc','source/adjoint/core/kernel_calculator.cc','source/simulator/assembly.cc',
 'include/aspect/adjoint/objective/velocity_misfit.h','source/adjoint/objective/velocity_misfit.cc',
 'include/aspect/adjoint/operators/conservative_stokes_controls.h','source/adjoint/operators/conservative_stokes_controls.cc',
 'source/adjoint/operators/stokes_adjoint_distributed.cc','source/adjoint/operators/stokes_assembly_access.cc')]
 # Preserve old stage manifests as historical epochs, while recording current
 # hashes of all prior implementation sources used by this final stage.
 for stage in ('m1a','m1b','m2a','m2a_compatibility','conservative_acceptance','m2b'):
  old_path=HERE.parent/stage/'validation/metadata.json'
  if old_path.exists():
   old_data=json.loads(old_path.read_text())
   for name in list(old_data.get('code_sha256',{}))+list(old_data.get('source_sha256',{})):
    path=ROOT/name
    if path.is_file() and path.suffix in ('.h','.cc'):files.append(path)
 files += [p for p in HERE.iterdir() if p.is_file()]
 files=sorted(set(files))
 (DEST/'metadata.json').write_text(json.dumps(dict(date='2026-12-03',head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
  source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},metrics=metrics,cross_build=pairs,case_manifest_sha256=manifest,unchanged_prior_test_sources=unchanged,
  complete_M3a_acceptance=True,build_jobs=6,scope='independent physical P0 controls, frozen fixed-mesh closed impermeable instantaneous Q2/Q1 boxes; velocity only'),indent=2)+'\n')
 print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
