#!/usr/bin/env python3
"""M3a real forward re-solves, independent physical controls and reduced Taylor tests."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CONTROLS=('eta','log eta','rho')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',choices=['debug','release'],required=True);p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,default=Path('/tmp/aspect-conservative-m3a'));args=p.parse_args()
 binary=ROOT/('build-no-unity' if args.build=='debug' else 'build-adjoint-release')/'aspect';plugin=args.output/f'plugin-{args.build}'/f'libconservative_m3a.{args.build}.so'
 results=[];checks=[]
 def run(dim=2,ref=2,ranks=1,scale='2.3',gauge='surface',beta=.8,functional='squared misfit',direction='random',control='eta',epsilon=0):
  context=f'{dim}d-r{ref}-np{ranks}-s{scale}-{gauge}-b{beta}-{functional}-{direction}';name=f'{args.build}-{context}-{control}-e{epsilon:g}';folder=args.output/name;folder.mkdir(parents=True,exist_ok=True)
  prm=f'set Dimension = {dim}\nset Additional shared libraries = {plugin}\nset Output directory = {folder}/\n'+(HERE/'base.prm').read_text()
  prm=prm.replace('set Initial global refinement = 2',f'set Initial global refinement = {ref}').replace('set Pressure normalization = surface',f'set Pressure normalization = {gauge}').replace('exp(0.8*depth)',f'exp({beta}*depth)').replace('set Functional = squared misfit',f'set Functional = {functional}')
  if dim==3:prm=prm.replace('left, right, bottom, top','left, right, bottom, top, front, back').replace('0.02*sin(pi*x)*sin(pi*y)+0.003;0.01*cos(pi*x)*sin(pi*y)','0.02*sin(pi*x)*sin(pi*z)+0.003;0.01*cos(pi*x)*sin(pi*y);0.01*cos(pi*y)*sin(pi*z)')
  (folder/'input.prm').write_text(prm)
  env=dict(os.environ,M3A_N=str(2**ref),M3A_DIRECTION=direction,M3A_CONTROL=control,M3A_EPSILON=str(epsilon),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
  if scale!='natural':env['M3A_SCALING']=scale
  else:env.pop('M3A_SCALING',None)
  command=[str(binary),str(folder/'input.prm')]
  if ranks>1:command=['mpirun','-np',str(ranks)]+command
  with (folder/'run.log').open('w') as log:
   proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:code=proc.wait(timeout=180)
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=10);raise
  if code:raise RuntimeError(f'M3a solve failed: {folder}')
  data=json.loads((folder/'m3a.json').read_text());assert data['riesz_error']<1e-14 and data['transpose_true_residual']<=1.05*data['transpose_tolerance']
  row=dict(name=name,context=context,dim=dim,refinement=ref,ranks=ranks,scale=scale,gauge=gauge,beta=beta,functional=functional,direction=direction,control=control,epsilon=epsilon,**data);results.append(row)
  print(name,'J',data['objective'],flush=True);return row
 def verify(options,steps):
  base=run(**options);hvalues=[]
  for control in CONTROLS:
   errors=[];derivatives=[]
   for h in steps:
    plus=run(**options,control=control,epsilon=h);minus=run(**options,control=control,epsilon=-h)
    fd=(plus['objective']-minus['objective'])/(2*h);g=base[control];error=abs(fd-g)
    assert error<3e-11+.003*abs(g),(options,control,h,g,fd,error)
    errors.append(abs(plus['objective']-base['objective']-h*g));derivatives.append(dict(h=h,adjoint=g,fd=fd,error=error,taylor=errors[-1]))
   rates=[math.log(errors[i]/errors[i+1])/math.log(steps[i]/steps[i+1]) for i in range(len(steps)-1) if errors[i+1]>2e-14]
   if len(steps)>1 and max(errors)>2e-13:assert all(1.7<r<2.3 for r in rates),(options,control,errors,rates)
   checks.append(dict(context=base['context'],control=control,samples=derivatives,taylor_rates=rates))
  return base
 if args.quick:verify(dict(ref=1),[.005])
 else:
  for direction in ('boundary','interior','mixed','random'):verify(dict(direction=direction),[.02,.01,.005])
  baselines=[]
  for scale in ('0.1','2.3','10','natural'):baselines.append(verify(dict(ref=1,ranks=2,scale=scale),[.005]))
  for other in baselines[1:]:
   for key in ('objective',)+CONTROLS:assert abs(other[key]-baselines[0][key])<2e-10,(key,other[key],baselines[0][key])
  verify(dict(ref=1,ranks=2,gauge='volume'),[.005])
  verify(dict(dim=3,ref=1,scale='natural'),[.01,.005])
  verify(dict(dim=3,ref=1,ranks=2,gauge='volume'),[.005])
  verify(dict(ref=1,beta=0),[.005])
  verify(dict(functional='linear',scale='natural'),[.02,.01,.005])
 (args.output/f'summary-{args.build}{"-quick" if args.quick else ""}.json').write_text(json.dumps(dict(build=args.build,cases=results,derivative_checks=checks,checks_passed=True),indent=2)+'\n')
if __name__=='__main__':main()
