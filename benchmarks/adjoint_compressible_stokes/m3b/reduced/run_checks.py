#!/usr/bin/env python3
"""CG1-density/P0-viscosity fixed-state and reduced native CBF acceptance."""
import argparse,csv,json,math,os,signal,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
CONTROLS=('eta','log eta','rho')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',choices=['debug','release'],required=True);p.add_argument('--phase',choices=['fixed','reduced'],required=True);p.add_argument('--quick',action='store_true');p.add_argument('--partition3d',action='store_true');a=p.parse_args();runtime=Path('/tmp/aspect-conservative-m3b-q1/reduced');runtime.mkdir(exist_ok=True)
 binary=ROOT/('build-no-unity' if a.build=='debug' else 'build-adjoint-release')/'aspect';plugin=runtime/f'plugin-{a.build}'/f'libcbf_q1_reduced.{a.build}.so'
 base=(HERE.parents[1]/'m3a/base.prm').read_text().split('subsection Adjoint')[0].replace('conservative P0 controls','conservative CBF Q1 controls')
 rows=[];checks=[]
 def run(dim=2,ref=2,ranks=1,scale='2.3',gauge='surface',surface=1,bottom=0,direction='random',control='rho',epsilon=0,slip=False,up=False):
  context=f'{dim}d-r{ref}-np{ranks}-s{scale}-{gauge}-w{surface}-{bottom}-{direction}-slip{int(slip)}-up{int(up)}';name=f'{a.build}-{a.phase}{"-partition3d" if a.partition3d else ""}-{context}-{control}-e{epsilon:g}';folder=runtime/name;folder.mkdir(parents=True,exist_ok=True)
  prm=f'set Dimension = {dim}\nset Additional shared libraries = {plugin}\nset Output directory = {folder}/\n'+base
  if a.phase=='fixed':prm=prm.replace('no Advection, adjoint Stokes','no Advection, single Stokes')
  prm=prm.replace('set Initial global refinement = 2',f'set Initial global refinement = {ref}').replace('set Pressure normalization = surface',f'set Pressure normalization = {gauge}')
  if dim==3:prm=prm.replace('left, right, bottom, top','left, right, bottom, top, front, back')
  if slip:
   prm=prm.replace('set Zero velocity boundary indicators = left, right, bottom, top','set Zero velocity boundary indicators = left, right\nset Tangential velocity boundary indicators = bottom, top')
  if up:prm+='\nsubsection Gravity model\nset Model name = function\nsubsection Function\nset Function expression = 0;1\nend\nend\n'
  postprocess='conservative CBF Q1 fixed-state checks' if a.phase=='fixed' else 'conservative CBF reduced checks'
  prm+=f'''\nsubsection Boundary temperature model
set Model name = box
set Fixed temperature boundary indicators = bottom, top
end
subsection Adjoint
set List of objectives = conservative CBF misfit
subsection Conservative CBF misfit
set Density control space = continuous Q1
set Surface weight = {surface}
set CMB weight = {bottom}
subsection Surface target
set Function expression = 0.05+0.1*sin(2*pi*x)
end
subsection CMB target
set Function expression = -0.03+0.07*cos(2*pi*x)
end
end
end
subsection Postprocess
set List of postprocessors = dynamic topography, {postprocess}
subsection Dynamic topography
set Density above = 1
set Density below = 3
set Output surface = false
set Output bottom = false
end
end
'''
  (folder/'input.prm').write_text(prm)
  env=dict(os.environ,CBF_Q1_N=str(2**ref),CBF_Q1_DIRECTION=direction,CBF_Q1_CONTROL=control,CBF_Q1_EPSILON=str(epsilon),CBF_Q1_BOUNDARY_Z='0' if bottom>0 and surface==0 else '1',OMP_NUM_THREADS='1')
  if scale!='natural':env['CBF_Q1_SCALE']=scale
  else:env.pop('CBF_Q1_SCALE',None)
  command=[str(binary),str(folder/'input.prm')]
  if ranks>1:command=['mpirun','-np',str(ranks)]+command
  with (folder/'run.log').open('w') as log:
   proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:code=proc.wait(timeout=180)
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=10);raise
  if code:raise RuntimeError(f'CG1 CBF {a.phase} failed: {folder}')
  data=json.loads((folder/('fixed_q1.json' if a.phase=='fixed' else 'reduced.json')).read_text());row=dict(name=name,context=context,dim=dim,refinement=ref,ranks=ranks,scale=scale,gauge=gauge,surface=surface,bottom=bottom,direction=direction,control=control,epsilon=epsilon,slip=slip,up=up,**data);rows.append(row);print(name,data,flush=True);return row
 def verify(options,steps):
  baseline=run(**options)
  for control in CONTROLS:
   errors=[];samples=[]
   for h in steps:
    plus=run(**options,control=control,epsilon=h);minus=run(**options,control=control,epsilon=-h)
    g=baseline[control];fd=(plus['objective']-minus['objective'])/(2*h);error=abs(fd-g)
    # Coarse central differences carry O(h^2) truncation, especially when
    # direct and implicit paths nearly cancel. Accuracy is tested at h_min;
    # all h retain the independent Taylor convergence requirement.
    remainder=abs(plus['objective']-baseline['objective']-h*g);errors.append(remainder);samples.append(dict(h=h,prediction=g,fd=fd,error=error,taylor=remainder))
   assert samples[-1]['error']<3e-9+.004*abs(baseline[control]),(options,control,samples)
   rates=[math.log(errors[i]/errors[i+1])/math.log(steps[i]/steps[i+1]) for i in range(len(steps)-1) if errors[i+1]>3e-13]
   if len(steps)>1 and max(errors)>3e-12:assert all(1.7<r<2.3 for r in rates),(options,control,errors,rates)
   checks.append(dict(context=baseline['context'],control=control,samples=samples,rates=rates))
  return baseline
 if a.partition3d:
  assert a.phase=='reduced'
  for ranks,scale,gauge in [(1,'2.3','surface'),(2,'2.3','surface'),(3,'2.3','surface'),(2,'natural','volume'),(2,'0.1','surface'),(2,'10','volume')]:run(dim=3,ref=1,ranks=ranks,scale=scale,gauge=gauge,surface=.7,bottom=1.2)
 elif a.phase=='fixed':
  contexts=[dict(ref=1)] if a.quick else [dict(ref=2,surface=s,bottom=b,ranks=r,direction=d) for s,b in ((1,0),(0,1),(.7,1.2)) for r in (1,2,3) for d in ('random','boundary','interior')]+[dict(dim=3,ref=1,ranks=2,surface=.7,bottom=1.2),dict(ref=2,slip=True),dict(ref=2,up=True,surface=0,bottom=1)]
  for context in contexts:run(**context)
 else:
  if a.quick:verify(dict(ref=1),[.005])
  else:
   for surface,bottom in ((1,0),(0,1),(.7,1.2)):
    for direction in ('boundary','interior','random'):verify(dict(surface=surface,bottom=bottom,direction=direction),[.02,.01,.005])
   run(ref=1,ranks=1,surface=.7,bottom=1.2)
   for ranks in (2,3):verify(dict(ref=2,ranks=ranks,surface=.7,bottom=1.2),[.005])
   for scale in ('0.1','10','natural'):verify(dict(ref=1,ranks=2,scale=scale,surface=.7,bottom=1.2),[.005])
   verify(dict(ref=1,ranks=3,gauge='volume',surface=.7,bottom=1.2),[.005])
   verify(dict(dim=3,ref=1,ranks=2,surface=.7,bottom=1.2),[.01,.005])
   verify(dict(ref=2,slip=True,surface=.7,bottom=1.2),[.005])
   verify(dict(ref=2,up=True,surface=0,bottom=1),[.005])
 if a.phase=='reduced' and not a.quick:
  groups={}
  for row in rows:
   if row['epsilon']==0:
    key=(row['dim'],row['refinement'],row['surface'],row['bottom'],row['direction'],row['slip'])
    groups.setdefault(key,[]).append(row)
  for values in groups.values():
   if len(values)<2:continue
   for row in values[1:]:
    for key in ('objective',)+CONTROLS:assert abs(row[key]-values[0][key])<1e-9,(key,row,values[0])
    for prefix,columns,coordinates in [('q1-gradient',('dual','riesz'),('x','y','z')),('p0-gradient',('volume','eta_dual','log_eta_dual'),('cell_id',))]:
     fields=[]
     for source in (values[0],row):
      field={}
      for file in (runtime/source['name']).glob(prefix+'-rank*.csv'):
       for item in csv.DictReader(file.open()):
        index=tuple(item[k] if k=='cell_id' else round(float(item[k]),12) for k in coordinates);assert index not in field;field[index]=[float(item[k]) for k in columns]
      fields.append(field)
     assert fields[0].keys()==fields[1].keys()
     assert max(abs(x-y) for key in fields[0] for x,y in zip(fields[0][key],fields[1][key]))<1e-8
 (runtime/f'summary-{a.phase}-{a.build}{"-quick" if a.quick else ""}{"-partition3d" if a.partition3d else ""}.json').write_text(json.dumps(dict(cases=rows,derivative_checks=checks,checks_passed=True),indent=2)+'\n')
if __name__=='__main__':main()
