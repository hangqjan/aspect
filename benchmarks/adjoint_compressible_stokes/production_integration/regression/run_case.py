#!/usr/bin/env python3
"""Portable CTest adapter around the unchanged phase-7/8 acceptance drivers."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
INTEGRATION=HERE.parent
BENCHMARK=INTEGRATION.parent
GUARD=BENCHMARK/'m3b/memory/guarded_run.py'
CASES=('contracts','smoke','transactions','exports','rejections','parameter_taylor','inversions','extras','taylor')


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def save(path,data):
    path.write_text(json.dumps(data,indent=2)+'\n')


def load_module(path):
    spec=importlib.util.spec_from_file_location('material_acceptance',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def worker(a,folder):
    # Do not let a previous ad-hoc benchmark environment select another field.
    for key in list(os.environ):
        if key.startswith(('PROTOTYPE_','FRAMEWORK_','CBF_Q1_','M3A_')):del os.environ[key]
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    data=folder/'cases'
    if a.case=='contracts':
        log=folder/'unit-tests.log'
        with log.open('w') as stream:
            subprocess.run([str(a.aspect),'--test','[stokes-coefficient-vjp],[stokes-inventory],[stokes-conservative],Spherical-harmonic*,Conventional topography*,initial-temperature optimizer scalar*'],stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=90)
        assert 'All tests passed' in log.read_text()
        return dict(passed=True,case=a.case)
    if a.case=='exports':
        subprocess.run([sys.executable,str(INTEGRATION/'framework/check_exports.py'),'--aspect',str(a.aspect),'--plugin',str(a.native_plugin),'--output',str(data)],check=True)
        return dict(passed=True,case=a.case,checks=json.loads((data/'summary.json').read_text()))
    module=load_module(INTEGRATION/'material_optimization/run.py')
    plugin=str(a.material_plugin)
    if a.case=='transactions':plugin+=', '+str(a.audit_plugin)
    runs=module.Runs(argparse.Namespace(aspect=a.aspect,plugin=plugin,output=data,objective=None))
    if a.case=='smoke':
        result=runs.run('smoke')
        reference=next(x['base'] for x in json.loads((INTEGRATION/'material_optimization/validation_2026-12-05/taylor-summary.json').read_text()) if x['objective']=='full geoid')
        for key in ('objective','eta','rho','rho2','mixed'):
            assert abs(result[key]-reference[key])<=1e-10+1e-7*abs(reference[key]),(key,result[key],reference[key])
        return dict(passed=True,case=a.case,result=result,tolerance='smoke only: 1e-10 + 1e-7*abs(reference); full Taylor thresholds unchanged')
    if a.case=='transactions':
        result=runs.launch('transactions',extra='\nsubsection Postprocess\nset List of postprocessors = material transaction audit, adjoint kernels, dynamic topography, boundary densities, geoid\nend\n')
        audit=json.loads((Path(result['folder'])/'material_transaction_audit.json').read_text())
        assert audit['passed'] and audit['aba_bitwise_equal'] and audit['state_restore_exact'] and audit['invalid_inputs']==3
        return dict(passed=True,case=a.case,audit=audit)
    if a.case=='rejections':
        result=runs.launch('valid-geoid-base')
        subprocess.run([sys.executable,str(INTEGRATION/'material_optimization/run_rejections.py'),'--aspect',str(a.aspect),'--base',str(Path(result['folder'])/'run.prm'),'--quiet-plugin',str(a.quiet_plugin),'--legacy-plugin',str(a.native_plugin),'--output',str(folder/'rejected')],check=True)
        rows=json.loads((folder/'rejected/summary.json').read_text());assert len(rows)==10
        return dict(passed=True,case=a.case,rejections=len(rows))
    if a.case=='taylor':runs.taylor()
    elif a.case=='parameter_taylor':runs.parameter_taylor()
    elif a.case=='inversions':runs.inversions()
    elif a.case=='extras':runs.extras()
    return dict(passed=True,case=a.case,ASPECT_processes=runs.count)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=CASES,required=True)
    for name in ('aspect','material-plugin','audit-plugin','native-plugin','quiet-plugin'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--memory-mib',type=float,default=2048);p.add_argument('--timeout',type=int,default=600);p.add_argument('--worker',action='store_true');a=p.parse_args()
    for name in ('aspect','material_plugin','audit_plugin','native_plugin','quiet_plugin'):
        path=getattr(a,name).resolve();assert path.is_file(),f'Missing {name}: {path}; build compressible_adjoint_fixtures first.';setattr(a,name,path)
    if a.worker:
        result=worker(a,a.output);save(a.output/'checks.json',result);print(json.dumps(result,indent=2));return
    a.output.mkdir(parents=True,exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix=a.case+'-',dir=a.output)).resolve()
    manifest=dict(case=a.case,status='running',started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),binary=str(a.aspect),binary_sha256=digest(a.aspect),plugins_sha256={str(getattr(a,name)):digest(getattr(a,name)) for name in ('material_plugin','audit_plugin','native_plugin','quiet_plugin')},resource_limit_mib=a.memory_mib,timeout=a.timeout)
    save(folder/'run.json',manifest)
    command=[sys.executable,str(GUARD),'--output',str(folder/'guard'),'--test-limit-mib',str(a.memory_mib),'--timeout',str(a.timeout),'--',sys.executable,str(HERE/'run_case.py'),'--case',a.case,'--output',str(folder),'--worker']
    for name in ('aspect','material_plugin','audit_plugin','native_plugin','quiet_plugin'):command+=['--'+name.replace('_','-'),str(getattr(a,name))]
    process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    def interrupted(signum,frame):
        process.send_signal(signum)
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,interrupted)
    try:
        output,_=process.communicate()
        (folder/'launcher.log').write_text(output)
        manifest['returncode']=process.returncode
        manifest['status']='passed' if process.returncode==0 and (folder/'checks.json').is_file() else 'failed'
    except KeyboardInterrupt:
        for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,signal.SIG_IGN)
        process.send_signal(signal.SIGTERM)
        try:output,_=process.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill();output,_=process.communicate()
        (folder/'launcher.log').write_text(output);manifest.update(status='interrupted',returncode=process.returncode)
    finally:
        save(folder/'run.json',manifest)
        temporary=folder/'latest-index.tmp';save(temporary,dict(folder=str(folder),status=manifest['status']))
        temporary.replace(a.output/(a.case+'-latest.json'))
    print(f"{a.case}: {manifest['status']}; evidence: {folder}")
    if manifest['status']!='passed':
        print((folder/'guard/command.log').read_text(errors='replace')[-6000:] if (folder/'guard/command.log').is_file() else 'Guard did not start.',file=sys.stderr)
        raise SystemExit(1)


if __name__=='__main__':main()
