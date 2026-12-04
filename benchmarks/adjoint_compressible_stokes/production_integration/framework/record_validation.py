#!/usr/bin/env python3
"""Archive parameter-driven framework evidence with explicit frozen comparisons."""
import argparse,csv,gzip,hashlib,io,json,math,subprocess,sys,tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
BASE=HERE.parents[1]
PARENT="f59ca9a2a"
def read(path):return json.loads(path.read_text())
def sha(data):return hashlib.sha256(data).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--runtime',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=a.runtime
 rows=read(r/'e2e-final/taylor-summary.json');assert len(rows)==18 and all(x['passed'] for x in rows)
 old=read(HERE.parent/'workflow/validation_2026-12-04/taylor-summary.json')
 bykey={(x['objective'],x['control']):x for x in old};comparisons=[]
 for x in rows:
  ref=bykey[x['objective'],x['control']]
  gradient_difference=x['gradient']-ref['gradient'];value_difference=x['base']['objective']-ref['base']['objective']
  g_bound=512*sys.float_info.epsilon*max(abs(x['gradient']),abs(ref['gradient']),1e-30)
  j_bound=512*sys.float_info.epsilon*max(abs(x['base']['objective']),abs(ref['base']['objective']),1e-30)
  assert abs(gradient_difference)<=g_bound and abs(value_difference)<=j_bound
  comparisons.append(dict(objective=x['objective'],control=x['control'],gradient_difference=gradient_difference,value_difference=value_difference,gradient_comparison_bound=g_bound,value_comparison_bound=j_bound,fd_difference=x['richardson_difference']-ref['richardson_difference'],order_difference=max(abs(u-v) for u,v in zip(x['orders'],ref['orders'])),diagnostic_differences={k:x['base'][k]-ref['base'][k] for k in ('primal_pre_true','primal_post_true','primal_estimated','transpose_augmented_true','transpose_raw_true','rhs_compatibility','gauge_multiplier')}))
 frozen=read(BASE/'learning_package_v1/validation/consolidated_validation.json');history=read(r/'e2e-final/inversion-history.json');assert len(history)==11
 for x,y in zip(history,frozen['inversion_evaluations']):assert x['parameters']==[y['m1'],y['m2']] and x['objective']==y['loss'] and x['gradient']==[y['g1'],y['g2']]
 inversion=read(r/'e2e-final/inversion-summary.json');assert inversion['success'] and inversion['recovered']==frozen['inversion']['recovered']
 extras=read(r/'e2e-final/extra-summary.json');assert len(extras['rows'])==4 and all(x['passed'] for x in extras['rows']) and extras['multiple_objectives_match']
 rejected=read(r/'rejections-complete/summary.json');assert len(rejected)==12 and all(x['returncode']!=0 for x in rejected)
 exports=read(r/'export-cases/summary.json');assert len(exports)==2 and all(x['checks_passed'] for x in exports)
 assert read(r/'cartesian/summary-release-quick.json')['checks_passed'] and read(r/'legacy-cbf/summary-reduced-release-quick.json')['checks_passed']
 mpi=read(r/'cartesian-mpi2/m3a.json');assert mpi['riesz_error']<1e-10 and mpi['repository_error']<1e-10 and mpi['transpose_true_residual']<=1.05*mpi['transpose_tolerance']
 assert 'All tests passed (1009 assertions in 16 test cases)' in (r/'regressions.log').read_text()
 frames=[read(p) for p in (r/'e2e-final').glob('*/capture.json')];assert len(frames)==170 and all(x['accepted_snapshots']==1 and x['normalization_replay_error']==0 for x in frames)
 guards={k:read(r/k/'summary.json') for k in ('build-guard','build-final-guard','build-export-guard','e2e-final-guard','rejections-complete-guard','cartesian-guard','cartesian-mpi-guard','legacy-cbf-guard','export-guard','export-cases-guard')}
 assert all(x['returncode']==0 and x['stop_reason'] is None for x in guards.values())
 a.output.mkdir(parents=True,exist_ok=False)
 for name in ('taylor-summary','sensitivity-summary','nonzero-density-summary','inversion-summary','inversion-history','extra-summary'):(a.output/f'{name}.json').write_bytes((r/'e2e-final'/f'{name}.json').read_bytes())
 for name,data in [('baseline_comparison',comparisons),('rejections',rejected),('exports',exports),('legacy-velocity',read(r/'cartesian/summary-release-quick.json')),('legacy-cbf',read(r/'legacy-cbf/summary-reduced-release-quick.json')),('legacy-mpi2',mpi)]:
  (a.output/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
 with (a.output/'gradient_table.csv').open('w',newline='') as stream:
  fields=['objective','control','geometry','cells','velocity_pressure_fe','adjoint_directional_derivative','fd_directional_derivative','absolute_error','relative_error','minimum_taylor_order','primal_estimated','primal_pre_true','primal_post_true','transpose_augmented_true','transpose_raw_true']
  writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n");writer.writeheader()
  for x in rows:
   data=dict(objective=x['objective'],control=x['control'],geometry='3D spherical shell; r=0.5..1',cells=96,velocity_pressure_fe='Q2/Q1',adjoint_directional_derivative=x['gradient'],fd_directional_derivative=x['richardson_difference'],absolute_error=x['error'],relative_error=x['error']/max(abs(x['gradient']),abs(x['richardson_difference']),1e-30),minimum_taylor_order=min(x['orders']))
   data.update({k:x['base'][k] for k in ('primal_estimated','primal_pre_true','primal_post_true','transpose_augmented_true','transpose_raw_true')});writer.writerow(data)
 with (a.output/'inversion_table.csv').open('w',newline='') as stream:
  writer=csv.writer(stream,lineterminator="\n");writer.writerow(['evaluation','m1','m2','loss','g1','g2','gradient_norm'])
  for i,x in enumerate(history):writer.writerow([i,*x['parameters'],x['objective'],*x['gradient'],math.hypot(*x['gradient'])])
 manifest={};archive=a.output/'experiments.tar.gz'
 with tarfile.open(archive,'w:gz') as t:
  for path in sorted(r.rglob('*')):
   if not path.is_file() or path.name in ('parameters.json','parameters.prm','original.prm'):continue
   if path.suffix not in ('.json','.prm','.log','.csv','.txt','.py'):continue
   rel=path.relative_to(r)
   if any(x.startswith(('fixture-release','plugin-release','__pycache__')) for x in rel.parts):continue
   name='experiments/'+str(rel);data=path.read_bytes()
   if path.suffix in ('.prm','.log','.csv','.txt'):name+='.gz';data=gzip.compress(data,mtime=0)
   info=tarfile.TarInfo(name);info.size=len(data);t.addfile(info,io.BytesIO(data));manifest[name]=sha(data)
 with tarfile.open(archive) as t:assert {m.name:sha(t.extractfile(m).read()) for m in t if m.isfile()}==manifest
 sources=subprocess.check_output(['git','diff',PARENT,'--name-only','--','include','source'],cwd=ROOT,text=True).splitlines()
 sources += [str(p.relative_to(ROOT)) for p in HERE.iterdir() if p.suffix in ('.cc','.py','.prm') or p.name=='CMakeLists.txt']
 metadata=dict(parent_commit=subprocess.check_output(['git','rev-parse',PARENT],cwd=ROOT,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),source_sha256={s:sha((ROOT/s).read_bytes()) for s in sources},summary_sha256={p.name:sha(p.read_bytes()) for p in a.output.iterdir() if p.suffix in ('.json','.csv')},files_sha256=manifest,raw_archive_sha256=sha(archive.read_bytes()),guards=guards,framework_cases=170,gradient_groups=18,rejections=12,inversion_history_bitwise_equal=True,native_capture_frames=170,
  scope='Parameter-selected existing Objective Manager and InstantaneousStokesWorkflow, serial 3D closed no-slip Q2/Q1, independent Function reference profile, frozen pressure/strain-independent material laws, fixed pressure scaling, P0 viscosity and continuous Q1 body density.',
  comparison='Scalar targets now use ParameterHandler parsed functions; value/gradient comparisons meet recorded floating bounds, FD/Taylor thresholds unchanged. Report actual order/FD/solver differences; do not claim all quantities bitwise equal.',
  retained_failures='First all-suite core tests passed, then coarse central FD in new extra checks exceeded threshold; final uses unchanged thresholds and half-step Richardson. First rejection drivers expected workflow messages for BFBT/EOS but existing forward baseline rejected earlier; final verifies those actual messages. Incompatible trial native Simple (incompressible) input was rejected before solve; native error symbolization triggered a 2 GiB test-tree guard. Valid example instead uses the compatible synthetic material provider and built-in adjoint-kernels exporter.',
  remaining='Synthetic material/control directions, truth generation and independent SciPy loop remain fixtures. No adjoint solve/VJP/loss implementation in fixture. Generic material-parameter optimizer, MPI native shells, nonlinear/time-dependent/self-gravitating adjoints and generalized representative pullback remain unsupported/deferred.')
 (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
 print(json.dumps(dict(passed=True,cases=170,gradient_groups=18,rejections=12,records=len(manifest),max_gradient_difference=max(abs(x['gradient_difference']) for x in comparisons),min_taylor_order=min(min(x['orders']) for x in rows)),indent=2))
if __name__=='__main__':main()
