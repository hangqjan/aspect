#!/usr/bin/env python3
"""Exercise real assembled serial backend validation and pre-allocation cap."""
import argparse,json,os,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aspect',type=Path,required=True)
    p.add_argument('--material-plugin',type=Path,required=True)
    p.add_argument('--audit-plugin',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();rows=[]
    base=(HERE.parents[1]/'instantaneous_prototype/base.prm').read_text()
    base=base.replace('set List of postprocessors = instantaneous compressible prototype','set List of postprocessors = serial transpose integration audit')
    for refinement in (0,1):
        folder=a.output/f'refinement-{refinement}';folder.mkdir(parents=True,exist_ok=False)
        prm=f'set Dimension = 3\nset Additional shared libraries = {a.material_plugin}, {a.audit_plugin}\nset Output directory = {folder}/\n'+base.replace('set Initial global refinement = 0',f'set Initial global refinement = {refinement}')
        (folder/'run.prm').write_text(prm)
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        env.pop('BACKEND_EXPECT_SIZE_GUARD',None)
        if refinement:env['BACKEND_EXPECT_SIZE_GUARD']='1'
        (folder/'environment.json').write_text(json.dumps({k:env[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','BACKEND_EXPECT_SIZE_GUARD') if k in env},indent=2)+'\n')
        with (folder/'run.log').open('w') as log:
            subprocess.run([str(a.aspect),str(folder/'run.prm')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
        result=json.loads((folder/'backend-api.json').read_text());assert result['checks_passed']
        assert result['size_guard_case']==bool(refinement) and result['rejections']==(1 if refinement else 5)
        rows.append(dict(refinement=refinement,**result));print(rows[-1],flush=True)
    (a.output/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
