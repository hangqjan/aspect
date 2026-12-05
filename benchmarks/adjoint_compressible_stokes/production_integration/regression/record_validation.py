#!/usr/bin/env python3
"""Archive CTest acceptance and verify evidence without rerunning numerical tests."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
NAMES=('contracts','smoke','transactions','exports','rejections','parameter_taylor','inversions','extras','taylor')
SOURCE_FILES=['CMakeLists.txt','.github/workflows/compressible-adjoint.yml','benchmarks/adjoint_compressible_stokes/m3b/memory/guarded_run.py']


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def read(path):return json.loads(path.read_text())
def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def verify(folder):
    metadata=read(folder/'metadata.json')
    for name,value in {**metadata['source_sha256'],**metadata['framework_source_sha256']}.items():assert digest(ROOT/name)==value,name
    for name,value in metadata['summary_sha256'].items():assert digest(folder/name)==value,name
    assert digest(folder/'experiments.tar.gz')==metadata['archive_sha256']
    with tarfile.open(folder/'experiments.tar.gz') as stream:
        actual={member.name:hashlib.sha256(stream.extractfile(member).read()).hexdigest() for member in stream if member.isfile()}
    assert actual==metadata['archive_members_sha256']
    assert len(metadata['cases'])==9 and all(row['status']=='passed' for row in metadata['cases'])
    print(json.dumps(dict(passed=True,CTest_cases=9,archive_members=len(actual),PDE_tests_executed=False),indent=2))


def record(build,runtime,output):
    assert not subprocess.check_output(['git','diff','013f03e60','--name-only','--','include','source'],cwd=ROOT,text=True).strip()
    results=build/'compressible_adjoint/results';rows=[];cases=[]
    for name in NAMES:
        latest=read(results/(name+'-latest.json'));folder=Path(latest['folder'])
        run=read(folder/'run.json');guard=read(folder/'guard/summary.json');checks=read(folder/'checks.json')
        assert latest['status']==run['status']=='passed' and checks['passed']
        assert guard['returncode']==0 and guard['stop_reason'] is None
        rows.append(dict(name=name,status='passed',seconds=guard['elapsed_seconds'],peak_test_tree_rss_mib=guard['peak_test_tree_rss_mib'],run=run,checks=checks));cases.append(folder)
    assert len({row['run']['binary_sha256'] for row in rows})==1
    junit=ET.parse(runtime/'ctest-all.xml').getroot();tests=list(junit.iter('testcase'))
    assert len(tests)==9 and not list(junit.iter('failure')) and not list(junit.iter('error')) and not list(junit.iter('skipped'))
    assert 'Ran 3 tests' in (runtime/'guard-interruption.log').read_text() and (runtime/'guard-interruption.log').read_text().rstrip().endswith('OK')
    assert 'Total Tests: 0' in (runtime/'default-inventory.log').read_text()
    assert 'ASPECT_TEST_COMPRESSIBLE_ADJOINT:BOOL=OFF' in (runtime/'default-config/CMakeCache.txt').read_text()
    registration=read(runtime/'registration.json');assert len(registration['tests'])==9
    for test in registration['tests']:
        props={item['name']:item['value'] for item in test['properties']}
        assert props['RESOURCE_LOCK']==['aspect_compressible_serial'] and 'compressible' in props['LABELS']
    standalone=list((runtime/'ctest/results').glob('smoke-*/run.json'))
    assert len(standalone)>=2 and all(read(p)['status']=='passed' for p in standalone)
    assert read(runtime/'phase8-freeze-check.json')['passed'] and read(runtime/'learning-package-check.json')['passed']
    taylor=read(cases[-1]/'cases/taylor-summary.json');assert len(taylor)==18 and all(x['passed'] for x in taylor)
    inv=read(cases[NAMES.index('inversions')]/'cases/inversion-summary.json');assert len(inv)==3 and all(x['passed'] for x in inv)
    extra=read(cases[NAMES.index('extras')]/'cases/extra-summary.json');assert len(extra)==2 and all(x['checks_passed'] for x in extra)
    output.mkdir(exist_ok=False,parents=True)
    save(output/'cases.json',rows);save(output/'taylor-summary.json',taylor);save(output/'inversion-summary.json',inv);save(output/'extra-summary.json',extra)
    archive=output/'experiments.tar.gz';members={}
    with tarfile.open(archive,'w:gz') as stream:
        candidates=[]
        for folder in cases:
            candidates.extend((p,'root-results/'+str(p.relative_to(results))) for p in folder.rglob('*') if p.is_file())
        # Runtime logs/configuration checks and independent-directory results.
        for path in runtime.rglob('*'):
            if not path.is_file() or any(part in ('default-config','CMakeFiles','framework','material','__pycache__') for part in path.relative_to(runtime).parts):continue
            candidates.append((path,'runtime/'+str(path.relative_to(runtime))))
        for path,name in sorted(candidates,key=lambda item:item[1]):
            if path.name in ('parameters.json','parameters.prm','original.prm') or path.suffix not in ('.json','.log','.csv','.txt','.prm','.xml'):continue
            data=path.read_bytes()
            if path.suffix!='.json':name+='.gz';data=gzip.compress(data,mtime=0)
            info=tarfile.TarInfo(name);info.size=len(data);stream.addfile(info,io.BytesIO(data));members[name]=hashlib.sha256(data).hexdigest()
    sources=SOURCE_FILES+[str(path.relative_to(ROOT)) for path in HERE.iterdir() if path.suffix=='.py' or path.name=='CMakeLists.txt']
    meta=dict(parent_commit=subprocess.check_output(['git','rev-parse','013f03e60'],cwd=ROOT,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),source_sha256={name:digest(ROOT/name) for name in sources},framework_source_sha256=read(HERE.parent/'material_optimization/validation_2026-12-05/metadata.json')['source_sha256'],summary_sha256={p.name:digest(p) for p in output.iterdir() if p.suffix=='.json'},archive_sha256=digest(archive),archive_members_sha256=members,cases=[{key:row[key] for key in ('name','status','seconds','peak_test_tree_rss_mib')} for row in rows],scope='Opt-in Release serial/Epetra CTest/CI execution infrastructure only. No mathematical operator or acceptance thresholds changed.',cloud='Workflow syntax checked locally; no Linux/GitHub job executed.',setup_notes='Initial external fixture subdirectories produced CMP0177 install-path warnings; direct reuse of fixture source files removed them. CTest JSON inventory carries existing post-test text, so registration capture used JSON raw_decode. No numerical test failure was hidden.',remaining='Production material providers, high-dimensional control metrics/regularization and distributed shell backend remain separate work.')
    save(output/'metadata.json',meta);verify(output)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',type=Path);p.add_argument('--runtime',type=Path);p.add_argument('--output',type=Path,default=HERE/'validation_2026-12-05');p.add_argument('--verify',action='store_true');a=p.parse_args()
    if a.verify:verify(a.output)
    else:
        if a.build is None or a.runtime is None:p.error('--build and --runtime are required')
        record(a.build.resolve(),a.runtime.resolve(),a.output)
if __name__=='__main__':main()
