#!/usr/bin/env python3
"""Reject invalid material-optimizer configurations through real PRM entry."""
import argparse
import json
import os
import re
from pathlib import Path
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--aspect',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--quiet-plugin',type=Path,required=True);p.add_argument('--legacy-plugin',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    base=a.base.read_text();line=next(x for x in base.splitlines() if x.startswith('set Additional shared libraries'))
    base=base.replace(line,line.replace(' = ',' = '+str(a.quiet_plugin)+', ',1))
    cases=[
        ('legacy-backend',base.replace('Backend = serial native conservative','Backend = existing'),'requires serial native conservative'),
        ('two-objectives',re.sub(r'set List of objectives = [^\n]+','set List of objectives = geoid, conservative CBF misfit',base),'requires a scalar objective or the closed VP CBF and geoid pair'),
        ('parameter-dimension',base.replace('set Initial parameters = 0, 0, 0','set Initial parameters = 0, 0'),'names or dimension are invalid'),
        ('initial-outside-bounds',base.replace('set Initial parameters = 0, 0, 0','set Initial parameters = 0.4, 0, 0'),'violate finite bounds'),
        ('bound-dimension',base+'\nsubsection Adjoint\nsubsection Material optimization\nset Lower bounds = -0.3,-0.3\nend\nend\n','bound dimension mismatch'),
        ('inverted-bounds',base+'\nsubsection Adjoint\nsubsection Material optimization\nset Lower bounds = 0.2\nset Upper bounds = -0.2\nend\nend\n','violate finite bounds'),
        ('nonfinite',base.replace('set Initial parameters = 0, 0, 0','set Initial parameters = nan, 0, 0'),'lists must be finite numbers'),
        ('zero-tolerance',base.replace('set Gradient tolerance = 1e-14','set Gradient tolerance = 0'),'gradient tolerance must be positive'),
        ('temperature-optimizer',base+'\nsubsection Adjoint\nset Solve mode = optimize\nend\n','cannot use the initial-temperature optimizer'),
    ]
    legacy=base.replace('parameterized compressible controls','instantaneous compressible controls')
    legacy=re.sub(r'\nsubsection Material model\n subsection Parameterized controls\n set Controls = mixed\n end\nend\n','\n',legacy)
    first=next(x for x in legacy.splitlines() if x.startswith('set Additional shared libraries'))
    legacy=legacy.replace(first,'set Additional shared libraries = '+str(a.quiet_plugin)+', '+str(a.legacy_plugin))
    cases.append(('missing-capability',legacy,'lacks MaterialParameterControl capability'))
    rows=[]
    for name,text,message in cases:
        folder=a.output/name;folder.mkdir()
        text='\n'.join('set Output directory = '+str(folder)+'/' if line.startswith('set Output directory =') else line for line in text.splitlines())+'\n'
        (folder/'run.prm').write_text(text)
        with (folder/'run.log').open('w') as stream:
            result=subprocess.run([str(a.aspect),str(folder/'run.prm')],env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=stream,stderr=subprocess.STDOUT,timeout=60)
        output=' '.join((folder/'run.log').read_text(errors='replace').split())
        assert result.returncode!=0 and message in output,(name,result.returncode,output[-1500:])
        rows.append(dict(name=name,returncode=result.returncode,expected_message=message));print(name,'rejected',flush=True)
    (a.output/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
