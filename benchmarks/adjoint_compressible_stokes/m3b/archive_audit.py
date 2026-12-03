#!/usr/bin/env python3
"""Archive smooth CBF audit passes and P0 trace gate failures distinctly."""
import hashlib,json,shutil,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUNTIME=Path('/tmp/aspect-conservative-m3b')
DEST=HERE/'validation'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 DEST.mkdir(parents=True,exist_ok=True);metrics={};manifest={};cross={};pairs=[]
 for build in ('debug','release'):
  data=json.loads((RUNTIME/f'summary-{build}.json').read_text());assert len(data['cases'])==81 and data['fixed_state_smooth_checks_passed'] and not data['P0_density_trace_gate_passed'] and not data['production_CBF_enabled']
  shutil.copy2(RUNTIME/f'summary-{build}.json',DEST/f'summary-{build}.json')
  smooth=[r for r in data['cases'] if r['mode']!='cell rho'];p0=[r for r in data['cases'] if r['mode']=='cell rho']
  assert all(r['trace_range']>0 and r['ambiguous_trace_nodes']>0 for r in p0)
  metrics[build]=dict(cases=81,smooth_passed=len(smooth),P0_trace_gate_failures=len(p0),
   max_smooth_fd_error=max(abs(r['fd'][-1]-r['paired_vjp']) for r in smooth),
   max_dot_error=max(abs(r['paired_jvp']-r['paired_vjp']) for r in data['cases']),
   max_pressure_seed_sum=max(abs(r['pressure_seed_sum']) for r in data['cases']),
   min_active_mass=min(r['min_active_mass'] for r in data['cases']),
   max_P0_native_assumed_trace_error=max(abs(r['fd'][-1]-r['paired_vjp']) for r in p0))
  for row in data['cases']:
   folder=RUNTIME/row['name'];target=DEST/'cases'/row['name'];target.mkdir(parents=True,exist_ok=True)
   for source in [folder/p for p in ('input.prm','run.log','cbf_audit.json')]+list(folder.glob('trace-candidates-rank*.csv')):
    shutil.copy2(source,target/source.name);manifest[str((target/source.name).relative_to(DEST))]=sha(target/source.name)
   if row['mode']=='cell rho':assert list(target.glob('trace-candidates-rank*.csv'))
   key=row['name'].split('-',1)[1]
   if build=='debug':cross[key]=row
   else:
    error=max(abs(row[k]-cross[key][k]) for k in ('objective','paired_jvp','paired_vjp'));assert error<1e-10
    pairs.append(dict(case=key,max_absolute_difference=error))
  for name in (f'build-{build}.log',f'configure-{build}.log',f'full-{build}.log'):shutil.copy2(RUNTIME/name,DEST/name)
 old=json.loads((HERE.parent/'m3a/validation/metadata.json').read_text())['source_sha256']
 for name,value in old.items():assert sha(ROOT/name)==value,name
 files=[p for p in HERE.iterdir() if p.is_file()]
 files += [ROOT/p for p in ('source/postprocess/dynamic_topography.cc','source/postprocess/boundary_pressures.cc','source/adjoint/operators/dynamic_topography_boundary_operator.cc','source/adjoint/objective/dynamic_topography_objective.cc')]
 (DEST/'metadata.json').write_text(json.dumps(dict(date='2026-12-03',head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
  source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},metrics=metrics,case_manifest_sha256=manifest,cross_build=pairs,
  M3a_source_hashes_verified_unchanged=len(old),production_CBF_enabled=False,P0_density_trace_gate_passed=False,
  next_step_requires_control_space_choice=True),indent=2)+'\n')
 print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
