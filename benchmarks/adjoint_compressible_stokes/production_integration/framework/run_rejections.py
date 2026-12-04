#!/usr/bin/env python3
import argparse,json,os,subprocess
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--aspect',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--quiet-plugin',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 base=a.base.read_text();line=next(x for x in base.splitlines() if x.startswith('set Additional shared libraries = '));base=base.replace(line,line.replace(' = ',' = '+str(a.quiet_plugin)+', ',1))
 cases=[('frozen-ack',base.replace('Frozen material state dependencies = true','Frozen material state dependencies = false'),'requires explicit Frozen',1),
 ('legacy-default',base.replace('Backend = serial native conservative','Backend = existing'),'admits only the native velocity',1),
 ('normalized-forward',base.replace('Reference density discretization = conservative weak form','Reference density discretization = normalized'),'Serial native conservative admits',1),
 ('free-slip',base.replace('Zero velocity boundary indicators = bottom, top','Zero velocity boundary indicators = bottom\nset Tangential velocity boundary indicators = top'),'closed impermeable no-slip',1),
 ('unsupported-objective',base.replace('set List of objectives = geoid','set List of objectives = velocity misfit'),'lacks native conservative physical-seed capability',1),
 ('pressure-scale',base.replace('set Pressure scaling = 2.3','set Pressure scaling = 0'),'positive and finite',1),
 ('residual-scale',base.replace('set Coefficient residual scale = 6.6742999999999994e-11','set Coefficient residual scale = 0'),'residual scale must be positive',1),
 ('bfbt',base+'\nsubsection Solver parameters\n subsection Stokes solver parameters\n set Use weighted BFBT for Schur complement = true\n end\nend\n','melt and BFBT are unsupported',1),
 ('size',base.replace('Initial global refinement = 0','Initial global refinement = 1'),'3500 free-DoF memory guard',1),
 ('mpi2',base,'Serial native conservative admits',2)]
 cases.extend([
 ('state-dependent-eos',base.replace('set Model name = instantaneous compressible controls','set Model name = simple compressible')+'\nsubsection Material model\nsubsection Simple compressible model\nset Reference density = 2\nset Reference compressibility = 4e-12\nset Thermal expansion coefficient = 0\nset Viscosity = 1\nend\nend\n','requires frozen pressure/strain-independent viscosity and density',1),
 ('p0-density',base.replace('set List of objectives = geoid','set List of objectives = conservative CBF misfit')+'\nsubsection Adjoint\nsubsection Conservative CBF misfit\nset Density control space = P0\nend\nend\n','P0/DG density with the CBF denominator is unsupported',1)])
 # Avoid relying on one repr spelling of the physical constant.
 import re
 cases=[(name,re.sub(r'set Coefficient residual scale = [^\n]+','set Coefficient residual scale = 0',text) if name=='residual-scale' else text,message,ranks) for name,text,message,ranks in cases]
 rows=[]
 for name,text,message,ranks in cases:
  folder=a.output/name;folder.mkdir();text='\n'.join('set Output directory = '+str(folder)+'/' if x.startswith('set Output directory =') else x for x in text.splitlines())+'\n';(folder/'run.prm').write_text(text)
  command=[str(a.aspect),str(folder/'run.prm')]
  if ranks>1:command=['mpirun','-np',str(ranks)]+command
  with (folder/'run.log').open('w') as log:
   result=subprocess.run(command,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT,timeout=120)
  output=' '.join((folder/'run.log').read_text(errors='replace').split())
  assert result.returncode!=0 and message in output,(name,result.returncode,output[-1200:])
  rows.append(dict(name=name,ranks=ranks,returncode=result.returncode,expected_message=message));print(rows[-1],flush=True)
 (a.output/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
