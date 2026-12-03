#!/usr/bin/env python3
"""Check explicit M3a admission failures, without repairing operators or loads."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',choices=['debug','release'],required=True);p.add_argument('--output',type=Path,default=Path('/tmp/aspect-conservative-m3a'));a=p.parse_args()
 binary=ROOT/('build-no-unity' if a.build=='debug' else 'build-adjoint-release')/'aspect'
 plugin=a.output/f'plugin-{a.build}'/f'libconservative_m3a.{a.build}.so'
 base=(HERE/'base.prm').read_text()
 cases=[('single-cell',base.replace('set Initial global refinement = 2','set Initial global refinement = 0'),'requires at least one uniform refinement'),
        ('normalized',base.replace('set Reference density discretization = conservative weak form','set Reference density discretization = normalized'),'positive-seed velocity objective currently requires'),
        ('unsupported-objective',base.replace('set List of objectives = velocity misfit','set List of objectives = temperature field'),'admits only the native velocity misfit'),
        ('reference-chain',base.replace('set Model name = function\n  subsection Function\n    set Function expression = 0;0;exp(0.8*depth)','set Model name = compute profile\n  subsection Function\n    set Function expression = 0;0;exp(0.8*depth)'),'independent function reference profile'),
        ('no-gauge',base.replace('set Pressure normalization = surface','set Pressure normalization = no'),'requires a validated surface or volume gauge'),
        ('higher-order',base+'\nsubsection Discretization\nset Stokes velocity polynomial degree = 3\nend\n','restricted to nonperiodic Q2/Q1 boxes'),
        ('large-pressure',base.replace('set Surface pressure = 1.7','set Surface pressure = 1e8'),'rejected the post-normalization forward state')]
 rows=[]
 for name,prm,message in cases:
  folder=a.output/f'reject-{a.build}-{name}';folder.mkdir(parents=True,exist_ok=True)
  text=f'set Dimension = 2\nset Additional shared libraries = {plugin}\nset Output directory = {folder}/\n'+prm
  (folder/'input.prm').write_text(text)
  env=dict(os.environ,M3A_N='4',M3A_SCALING='2.3',M3A_EPSILON='0',OMP_NUM_THREADS='1')
  with (folder/'run.log').open('w') as log:
   proc=subprocess.Popen([str(binary),str(folder/'input.prm')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:code=proc.wait(timeout=60)
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=10);raise
  output=(folder/'run.log').read_text(errors='replace');assert code!=0 and message in output,(name,code,output[-4000:])
  rows.append(dict(name=name,returncode=code,expected_message=message));print(a.build,name,'rejected as intended',flush=True)
 (a.output/f'rejections-{a.build}.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
