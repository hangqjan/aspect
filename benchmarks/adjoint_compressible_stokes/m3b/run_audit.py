#!/usr/bin/env python3
"""Actual forward CBF fixed-state audit and production smooth-trace pullback."""
import argparse,json,os,signal,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',choices=['debug','release'],required=True);p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,default=Path('/tmp/aspect-conservative-m3b'));a=p.parse_args();runtime=a.output
 binary=ROOT/('build-no-unity' if a.build=='debug' else 'build-adjoint-release')/'aspect';plugin=runtime/f'plugin-{a.build}'/f'libconservative_cbf_audit.{a.build}.so'
 base=(HERE.parent/'m3a/base.prm').read_text().split('subsection Adjoint')[0].replace('no Advection, adjoint Stokes','no Advection, single Stokes').replace('conservative P0 controls','conservative CBF frozen')
 rows=[]
 contexts=[(2,1,1,0,2.3,False)] if a.quick else [(2,1,1,0,.1,False),(2,2,1,0,2.3,False),(2,2,1,1,10,False),(2,2,2,0,2.3,False),(2,2,2,1,2.3,False),(3,1,1,0,2.3,False),(3,1,2,1,2.3,False),(2,2,1,0,2.3,True),(2,2,2,1,2.3,True)]
 for dim,ref,ranks,bottom,scale,up in contexts:
  for mode in ('velocity','pressure','pressure shift','eta','rho','rho support','rho volume','exterior','cell rho'):
   name=f'{a.build}-{dim}d-r{ref}-np{ranks}-bottom{bottom}-s{scale}-up{int(up)}-{mode}';folder=runtime/name;folder.mkdir(parents=True,exist_ok=True)
   prm=f'set Dimension = {dim}\nset Additional shared libraries = {plugin}\nset Output directory = {folder}/\n'+base
   prm=prm.replace('set Initial global refinement = 2',f'set Initial global refinement = {ref}')
   if dim==3:prm=prm.replace('left, right, bottom, top','left, right, bottom, top, front, back')
   prm+='\nsubsection Postprocess\nset List of postprocessors = dynamic topography, conservative CBF audit\nsubsection Dynamic topography\nset Density above = 1\nset Density below = 3\nset Output surface = false\nset Output bottom = false\nend\nend\n'
   if up:prm+='\nsubsection Gravity model\nset Model name = function\nsubsection Function\nset Function expression = 0;1\nend\nend\n'
   (folder/'input.prm').write_text(prm);command=[str(binary),str(folder/'input.prm')]
   if ranks>1:command=['mpirun','-np',str(ranks)]+command
   env=dict(os.environ,CBF_PERTURBATION=mode,CBF_BOTTOM=str(bottom),CBF_SCALE=str(scale),OMP_NUM_THREADS='1')
   with (folder/'run.log').open('w') as log:
    proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:code=proc.wait(timeout=120)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=10);raise
   if code:raise RuntimeError(f'CBF audit failed: {folder}')
   data=json.loads((folder/'cbf_audit.json').read_text())
   assert abs(data['paired_jvp']-data['paired_vjp'])<1e-10*(1+abs(data['paired_jvp']))
   if mode!='cell rho':assert abs(data['fd'][-1]-data['paired_jvp'])<2e-8*(1+abs(data['paired_jvp'])),(name,data)
   else:assert data['trace_range']>0 and data['ambiguous_trace_nodes']>0
   if mode!='cell rho':assert abs(data['production_vjp']-data['fd'][-1])<2e-8*(1+abs(data['fd'][-1])),(name,data)
   if mode in ('velocity','eta'):assert abs(data['omit_compressible_prediction']-data['fd'][-1])>1e-6,(name,'compressible correction mutation survived')
   if mode=='pressure shift':assert abs(data['fd'][-1])<2e-8 and abs(data['pressure_seed_sum'])<1e-10
   row=dict(name=name,dim=dim,refinement=ref,ranks=ranks,bottom=bottom,scale=scale,up=up,mode=mode,**data);rows.append(row)
   print(name,'FD',data['fd'][-1],'legacy',data['legacy_negative_seed_prediction'],flush=True)
 (runtime/f'summary-{a.build}{"-quick" if a.quick else ""}.json').write_text(json.dumps(dict(build=a.build,cases=rows,fixed_state_smooth_checks_passed=True,P0_density_trace_gate_passed=False,production_smooth_trace_pullback_checked=True),indent=2)+'\n')
if __name__=='__main__':main()
