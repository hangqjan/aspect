#!/usr/bin/env python3
import argparse,csv,json,os,signal,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
def main():
 p=argparse.ArgumentParser();p.add_argument('--build',choices=['debug','release'],required=True);a=p.parse_args();runtime=Path('/tmp/aspect-conservative-m3b-q1')
 binary=ROOT/('build-no-unity' if a.build=='debug' else 'build-adjoint-release')/'aspect';plugin=runtime/f'plugin-{a.build}'/f'libcbf_q1_checks.{a.build}.so'
 frozen=Path('/tmp/aspect-conservative-m3b')/f'plugin-{a.build}'/f'libconservative_cbf_audit.{a.build}.so'
 base=(HERE.parents[1]/'m3a/base.prm').read_text().split('subsection Adjoint')[0].replace('no Advection, adjoint Stokes','no Advection, single Stokes').replace('conservative P0 controls','conservative CBF frozen')
 results=[];serial={}
 for dim,ref in ((2,1),(2,2),(3,1)):
  for ranks in (1,2,3):
   name=f'{a.build}-{dim}d-r{ref}-np{ranks}';folder=runtime/name;folder.mkdir(parents=True,exist_ok=True)
   prm=f'set Dimension = {dim}\nset Additional shared libraries = {frozen}, {plugin}\nset Output directory = {folder}/\n'+base
   prm=prm.replace('set Initial global refinement = 2',f'set Initial global refinement = {ref}')
   if dim==3:prm=prm.replace('left, right, bottom, top','left, right, bottom, top, front, back')
   prm+='\nsubsection Boundary temperature model\nset Model name = box\nset Fixed temperature boundary indicators = bottom, top\nend\nsubsection Postprocess\nset List of postprocessors = Q1 density control checks\nend\n'
   (folder/'input.prm').write_text(prm);command=[str(binary),str(folder/'input.prm')]
   if ranks>1:command=['mpirun','-np',str(ranks)]+command
   with (folder/'run.log').open('w') as log:
    proc=subprocess.Popen(command,env=dict(os.environ,OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:code=proc.wait(timeout=120)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=10);raise
   if code:raise RuntimeError(f'Q1 density control check failed: {folder}')
   coordinates={}
   for path in folder.glob('q1-rank*.csv'):
    for row in csv.DictReader(path.open()):
     key=tuple(round(float(row[c]),12) for c in ('x','y','z'));assert key not in coordinates
     coordinates[key]=[float(row[c]) for c in ('control','dual','riesz')]
   if ranks==1:serial[dim,ref]=coordinates
   else:
    assert coordinates.keys()==serial[dim,ref].keys()
    assert max(abs(x-y) for key in coordinates for x,y in zip(coordinates[key],serial[dim,ref][key]))<1e-9
   data=json.loads((folder/'q1_checks.json').read_text());results.append(dict(name=name,ranks=ranks,**data));print(name,data,flush=True)
 (runtime/f'summary-{a.build}.json').write_text(json.dumps(dict(cases=results,checks_passed=True),indent=2)+'\n')
if __name__=='__main__':main()
