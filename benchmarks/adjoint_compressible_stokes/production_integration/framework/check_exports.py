#!/usr/bin/env python3
import argparse,csv,importlib.util,json,math,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('framework_runs',HERE/'run.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def main():
 p=argparse.ArgumentParser();p.add_argument('--aspect',type=Path,required=True);p.add_argument('--plugin',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True)
 runs=module.FrameworkRuns(a);rows=[]
 extra='\nsubsection Postprocess\nset List of postprocessors = adjoint kernels, native framework report, dynamic topography, boundary densities, geoid\nend\n'
 for label,obj,multi in [('cbf','mixed topography',False),('multiple','full geoid',True)]:
  result=runs.run('export-'+label,objective=obj,multi=multi,extra=extra);folder=Path(result['folder'])
  densities=list(folder.glob('adjoint_native_*_q1_density_rank_00000.csv'));viscosities=list(folder.glob('adjoint_native_*_p0_viscosity_rank_00000.csv'));diagnostics=list(folder.glob('adjoint_native_*_diagnostics.txt'))
  assert len(densities)==len(viscosities)==len(diagnostics)==(2 if multi else 1)
  for path in densities:
   data=list(csv.DictReader(path.open()));assert len(data)==150
   assert all(math.isfinite(float(r['coordinate_dual'])) and math.isfinite(float(r['l2_riesz'])) for r in data)
   if ('geoid' in path.name)==(obj=='full geoid'):
    for key,k in [('rho',0),('rho2',1)]:
     terms=[]
     for r in data:
      x,y,z=[float(r[f'x{i}']) for i in range(3)]
      basis=math.sin(2.3*x)*math.cos(3*z)+.2*x*y if k==0 else math.cos(2.1*y)*math.sin(2.7*z)+.1*x*z
      terms.append(float(r['coordinate_dual'])*basis)
     assert abs(sum(terms)-result[key])<128*sys.float_info.epsilon*(sum(map(abs,terms))+1e-30)
  for path in viscosities:
   data=list(csv.DictReader(path.open()));assert len(data)==96
   assert all(float(r['volume'])>0 and all(math.isfinite(float(r[k])) for k in ('additive_coordinate_dual','additive_l2_riesz','log_coordinate_dual','log_l2_riesz')) for r in data)
  rows.append(dict(case=label,objectives=len(diagnostics),q1_rows=150,p0_rows=96,checks_passed=True))
 (a.output/'summary.json').write_text(json.dumps(rows,indent=2)+'\n');print(rows)
if __name__=='__main__':main()
