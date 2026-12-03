#!/usr/bin/env python3
"""Conservative CBF CG1 admission and actual-total-density trace refusals."""
import argparse,json,os,signal,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',choices=['debug','release'],required=True);a=p.parse_args();runtime=Path('/tmp/aspect-conservative-m3b-q1/reduced')
 source=runtime/f'{a.build}-reduced-2d-r1-np1-s2.3-surface-w1-0-random-slip0-up0-rho-e0'
 if not (source/'input.prm').exists():
  source=next(folder for folder in runtime.iterdir() if folder.name.startswith(a.build+'-reduced-2d-') and (folder/'input.prm').exists())
 base=(source/'input.prm').read_text();binary=ROOT/('build-no-unity' if a.build=='debug' else 'build-adjoint-release')/'aspect'
 cases=[('P0-density',base.replace('set Density control space = continuous Q1','set Density control space = P0'),{},'P0/DG density with the CBF denominator is unsupported'),
 ('DG-density',base.replace('set Density control space = continuous Q1','set Density control space = DG'),{},'P0/DG density with the CBF denominator is unsupported'),
 ('discontinuous-total-rho',base,{'CBF_Q1_BAD_BACKGROUND':'1'},'total material density has inconsistent shared-node traces'),
 ('normalized',base.replace('set Reference density discretization = conservative weak form','set Reference density discretization = normalized'),{},'conservative CBF objective requires conservative reference-density'),
 ('temperature-Q1',base+'\nsubsection Discretization\nset Temperature polynomial degree = 1\nend\n',{},'Q2 velocity/temperature envelope'),
 ('no-gauge',base.replace('set Pressure normalization = surface','set Pressure normalization = no'),{},'requires a validated surface or volume gauge'),
 ('single-cell',base.replace('set Initial global refinement = 1','set Initial global refinement = 0').replace('set Initial global refinement = 2','set Initial global refinement = 0'),{},'requires at least one uniform refinement')]
 rows=[]
 for name,prm,extra,message in cases:
  for ranks in ((1,2) if name=='discontinuous-total-rho' else (1,)):
   folder=runtime/f'reject-{a.build}-{name}-np{ranks}';folder.mkdir(exist_ok=True)
   prm=prm.replace(str(source)+'/',str(folder)+'/');(folder/'input.prm').write_text(prm)
   env=dict(os.environ,CBF_Q1_N='2',CBF_Q1_DIRECTION='random',CBF_Q1_CONTROL='rho',CBF_Q1_EPSILON='0',CBF_Q1_SCALE='2.3',OMP_NUM_THREADS='1',**extra)
   command=[str(binary),str(folder/'input.prm')]
   if ranks>1:command=['mpirun','-np',str(ranks)]+command
   with (folder/'run.log').open('w') as log:
    proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:code=proc.wait(timeout=120)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=10);raise
   output=(folder/'run.log').read_text(errors='replace');assert code!=0 and message in output,(name,ranks,code,output[-4000:])
   rows.append(dict(name=name,ranks=ranks,returncode=code,message=message));print(a.build,name,ranks,'rejected as intended',flush=True)
 (runtime/f'rejections-{a.build}.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
