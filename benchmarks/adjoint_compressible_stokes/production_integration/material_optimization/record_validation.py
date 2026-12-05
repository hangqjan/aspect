#!/usr/bin/env python3
"""Consolidate/verify the material-parameter milestone; no PDE solves."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
PARENT='f417eb9d6'


def read(path):
    return json.loads(path.read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path,data):
    path.write_text(json.dumps(data,indent=2)+'\n')


def verify(folder):
    metadata=read(folder/'metadata.json')
    assert file_sha(folder/'experiments.tar.gz')==metadata['archive_sha256']
    with tarfile.open(folder/'experiments.tar.gz') as stream:
        actual={member.name:sha(stream.extractfile(member).read()) for member in stream if member.isfile()}
    assert actual==metadata['archive_members_sha256']
    for name,digest in metadata['summary_sha256'].items():
        assert file_sha(folder/name)==digest,name
    for name,digest in metadata['source_sha256'].items():
        assert file_sha(ROOT/name)==digest,name
    old=read(HERE.parent/'framework/validation_2026-12-04/metadata.json')
    for name,digest in old['source_sha256'].items():
        source=subprocess.check_output(['git','show','instantaneous-compressible-framework-v1:'+name],cwd=ROOT)
        assert sha(source)==digest,name
    assert subprocess.check_output(['git','rev-parse','instantaneous-compressible-framework-v1^{}'],cwd=ROOT,text=True).strip()==metadata['parent_commit']
    print(json.dumps(dict(passed=True,sources=len(metadata['source_sha256']),archive_members=len(actual),PDE_tests_executed=False),indent=2))


def record(runtime,output):
    rows=read(runtime/'e2e/taylor-summary.json')
    assert len(rows)==18 and all(x['passed'] and min(x['orders'])>1.8 for x in rows)
    previous=read(HERE.parent/'framework/validation_2026-12-04/taylor-summary.json')
    comparisons=[]
    for x,y in zip(rows,previous):
        assert (x['objective'],x['control'])==(y['objective'],y['control'])
        assert x['gradient']==y['gradient'] and x['base']['objective']==y['base']['objective']
        comparisons.append(dict(objective=x['objective'],control=x['control'],value_bitwise_equal=True,gradient_bitwise_equal=True,fd_difference=x['richardson_difference']-y['richardson_difference'],order_difference=max(abs(a-b) for a,b in zip(x['orders'],y['orders']))))
    inversions=read(runtime/'e2e/inversion-summary.json')
    assert len(inversions)==3 and all(x['passed'] and x['max_parameter_error']<1e-5 and x['result']['loss']<1e-16 and x['result']['rol_status']==0 for x in inversions)
    for case in inversions:
        result=case['result'];assert result['fresh_value_difference']==result['fresh_gradient_difference']==0
        assert len(case['evaluations'])==result['callback_evaluations']
        assert len(case['accepted'])==result['iterations']+1
    extra=read(runtime/'extra/extra-summary.json')
    assert len(extra)==2 and all(x['checks_passed'] for x in extra)
    assert extra[0]['result']['parameter_0']==.05 and extra[0]['result']['gradient_0']<0
    assert abs(extra[0]['result']['gradient_1'])<1e-12
    assert len(extra[1]['evaluations'])-len(extra[1]['accepted'])==26
    param=read(runtime/'parameter-taylor/parameter-taylor-summary.json')
    assert len(param)==2 and all(x['passed'] and min(x['orders'])>1.8 for x in param)
    rejected=read(runtime/'rejections-valid-base/summary.json')
    assert len(rejected)==10 and all(x['returncode']!=0 for x in rejected)
    transaction=read(runtime/'transactions/material_transaction_audit.json')
    assert transaction==dict(passed=True,invalid_inputs=3,aba_bitwise_equal=True,state_restore_exact=True)
    assert 'All tests passed (1015 assertions in 17 test cases)' in (runtime/'regressions.log').read_text()
    cartesian=read(runtime/'cartesian/summary-release-quick.json')
    cbf=read(runtime/'legacy-cbf/summary-reduced-release-quick.json')
    assert cartesian['checks_passed'] and cbf['checks_passed']
    mpi=read(runtime/'cartesian-mpi2/m3a.json')
    assert mpi['riesz_error']<1e-14 and mpi['repository_error']<1e-14 and mpi['transpose_true_residual']<=1.05*mpi['transpose_tolerance']
    exports=read(runtime/'native-exports/summary.json');assert len(exports)==2 and all(x['checks_passed'] for x in exports)
    guards={name:read(runtime/name/'summary.json') for name in ('build-guard','build-final-guard','e2e-guard','extra-guard','parameter-taylor-guard','rejections-valid-base-guard','transaction-guard','cartesian-valid-guard','legacy-cbf-guard','cartesian-mpi-guard','native-exports-guard')}
    assert all(x['returncode']==0 and x['stop_reason'] is None for x in guards.values())
    count=sum(1 for name in ('e2e','extra','parameter-taylor') for _ in (runtime/name).glob('*/material_optimization.csv'))
    assert count==137
    output.mkdir(parents=True,exist_ok=False)
    for name,data in [('taylor-summary',rows),('baseline-comparison',comparisons),('inversion-summary',inversions),('extra-summary',extra),('parameter-taylor-summary',param),('rejections',rejected),('transaction-audit',transaction),('legacy-velocity',cartesian),('legacy-cbf',cbf),('legacy-mpi2-natural-scaling',mpi),('native-exports',exports)]:
        dump(output/(name+'.json'),data)
    with (output/'gradient_table.csv').open('w',newline='') as stream:
        fields=['objective','control','geometry','cells','velocity_pressure_fe','adjoint_derivative','fd_derivative','absolute_error','relative_error','minimum_taylor_order','primal_estimated','primal_pre_true','primal_post_true','transpose_augmented_true','transpose_raw_true']
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for x in rows:
            entry=dict(objective=x['objective'],control=x['control'],geometry='3D spherical shell; r=0.5..1',cells=96,velocity_pressure_fe='Q2/Q1',adjoint_derivative=x['gradient'],fd_derivative=x['richardson_difference'],absolute_error=x['error'],relative_error=x['error']/max(abs(x['gradient']),abs(x['richardson_difference']),1e-30),minimum_taylor_order=min(x['orders']))
            entry.update({key:x['base'][key] for key in fields if key in x['base'] and key.startswith(('primal','transpose'))});writer.writerow(entry)
    with (output/'inversion_iterations.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['controls','iteration','event','loss','euclidean_gradient_norm','parameters','gradient'])
        for case in inversions:
            size=len(case['truth'])
            for x in case['accepted']:
                writer.writerow([case['controls'],x['iteration'],x['event'],x['loss'],x['euclidean_gradient_norm'],json.dumps([float(x['parameter_'+str(i)]) for i in range(size)]),json.dumps([float(x['gradient_'+str(i)]) for i in range(size)])])
    archive=output/'experiments.tar.gz';members={}
    skipped={'fixture-release','audit-release','legacy-fixture-release','plugin-release','__pycache__'}
    with tarfile.open(archive,'w:gz') as stream:
        for path in sorted(runtime.rglob('*')):
            if not path.is_file() or path.name in ('parameters.json','parameters.prm','original.prm'):continue
            rel=path.relative_to(runtime)
            if set(rel.parts)&skipped or path.suffix not in ('.json','.csv','.log','.txt','.prm','.py'):continue
            name='experiments/'+str(rel);data=path.read_bytes()
            if path.suffix in ('.csv','.log','.txt','.prm'):name+='.gz';data=gzip.compress(data,mtime=0)
            info=tarfile.TarInfo(name);info.size=len(data);stream.addfile(info,io.BytesIO(data));members[name]=sha(data)
    sources=subprocess.check_output(['git','diff',PARENT,'--name-only','--','include','source'],cwd=ROOT,text=True).splitlines()
    sources.extend(str(p.relative_to(ROOT)) for base in (ROOT/'include/aspect/adjoint/optimization',ROOT/'source/adjoint/optimization') for p in base.glob('material_parameter*'))
    sources.extend(str(p.relative_to(ROOT)) for p in HERE.iterdir() if p.suffix in ('.cc','.py','.prm') or p.name=='CMakeLists.txt')
    metadata=dict(parent_commit=subprocess.check_output(['git','rev-parse',PARENT],cwd=ROOT,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),source_sha256={name:file_sha(ROOT/name) for name in sorted(set(sources))},summary_sha256={p.name:file_sha(p) for p in output.iterdir() if p.suffix in ('.csv','.json')},archive_sha256=file_sha(archive),archive_members_sha256=members,guards=guards,ASPECT_processes_in_numerical_suites=count,gradient_groups=18,additional_parameter_taylor_directions=2,scalar_objective_and_adjoint_derivative_bitwise_equal_to_phase7=True,
        binaries_sha256={str(path):file_sha(path) for path in (ROOT/'build-adjoint-release/aspect',runtime/'fixture-release/libmaterial_parameter_fixture.release.so',runtime/'audit-release/libmaterial_transaction_audit.release.so')},
        scope='Serial frozen instantaneous native conservative baseline; fixed no-slip Q2/Q1 shell and fixed reference profile; explicit finite Euclidean material parameter capability. Three benchmark controls: density (2), additive viscosity (1), mixed (3). No generic full-FE or MPI material optimizer.',
        failures_retained='Initial smoke PDE succeeded but Python Path/string concatenation in the result reader failed. Early rejection driver used a CBF template: first replacement was a no-op, then geoid observations were absent; corrected valid-geoid template rejects all 10 combinations. First Cartesian launch omitted building its plugin; native missing-library stack symbolization hit the test-tree guard. Correct plugin build and both legacy suites then passed. No mathematical acceptance tolerances were changed.',
        remaining='Actual production material parameter providers, high-dimensional FE metrics/regularization, distributed shell optimization and CI consolidation remain. Existing forward numerical research and generalized representative pullback stay deferred.')
    dump(output/'metadata.json',metadata)
    verify(output)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--runtime',type=Path);parser.add_argument('--output',type=Path,default=HERE/'validation_2026-12-05');parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    if args.verify:verify(args.output)
    else:
        if args.runtime is None:parser.error('--runtime is required for recording')
        record(args.runtime,args.output)
if __name__=='__main__':main()
