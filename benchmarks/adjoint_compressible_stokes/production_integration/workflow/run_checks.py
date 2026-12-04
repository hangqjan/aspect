#!/usr/bin/env python3
import argparse,json,os,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description='Native prepared-stage and separately injected capture-lifecycle tests.')
    p.add_argument('--aspect',type=Path,required=True);p.add_argument('--material-plugin',type=Path,required=True);p.add_argument('--audit-plugin',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);results={}
    for native in (False,True):
        name='native' if native else 'lifecycle';folder=a.output/name;folder.mkdir()
        base=(HERE.parents[1]/'instantaneous_prototype/base.prm').read_text()
        if not native:base=base.replace('set List of postprocessors = instantaneous compressible prototype','set List of postprocessors = prepared workflow integration audit')
        plugins=str(a.material_plugin)+((', '+str(a.audit_plugin)) if not native else '')
        prm=f'set Dimension = 3\nset Additional shared libraries = {plugins}\nset Output directory = {folder}/\n'+base
        (folder/'run.prm').write_text(prm)
        settings=dict(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PROTOTYPE_PHASE='capture audit' if native else 'reduced',PROTOTYPE_EPSILON='0',PROTOTYPE_M1='0',PROTOTYPE_M2='0',PROTOTYPE_INITIAL_PRESSURE='0',PROTOTYPE_PRESSURE_SCALE='2.3',PROTOTYPE_REPRESENTATIVE='weighted mass')
        env=dict(os.environ);env.pop('PROTOTYPE_P0_DIRECTION_FILE',None);env.update(settings)
        (folder/'environment.json').write_text(json.dumps(settings,indent=2)+'\n')
        with (folder/'run.log').open('w') as log:
            subprocess.run([str(a.aspect),str(folder/'run.prm')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
        result=json.loads((folder/('capture-native.json' if native else 'capture-api.json')).read_text())
        assert result['checks_passed'] and result['rejections']==(2 if native else 12)
        results[name]=result;print(name,result,flush=True)
    (a.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
