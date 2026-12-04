#!/usr/bin/env python3
"""Compare accepted-state capture and prepared workflow stage with frozen evidence and save compact raw records."""
import argparse
import gzip
import hashlib
import io
import json
import math
import sys
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = HERE.parents[1]

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read(path):
    return json.loads(path.read_text())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    frozen = read(BASE/'learning_package_v1/validation/consolidated_validation.json')
    previous=read(HERE.parent/'representative/validation_2026-12-04/taylor-summary.json')
    by_key={(x['objective'],x['control']):x for x in previous}
    rows=read(a.runtime/'e2e/taylor-summary.json')
    assert len(rows)==18 and all(x['passed'] for x in rows)
    def without_folders(x):
        if isinstance(x,dict):return {k:without_folders(v) for k,v in x.items() if k!='folder'}
        if isinstance(x,list):return [without_folders(v) for v in x]
        return x
    comparisons=[]
    for row in rows:
        prior=by_key[row['objective'],row['control']]
        assert without_folders(row)==without_folders(prior),(row['objective'],row['control'])
        comparisons.append(dict(objective=row['objective'],control=row['control'],bitwise_equal_to_batch5=True))
    fixed = read(a.runtime/'e2e/fixed-summary.json')
    prior_fixed = read(HERE.parent/'normalization/validation_2026-12-04/fixed-summary.json')
    assert len(fixed) == 6
    for current, prior in zip(fixed, prior_fixed):
        assert current['objective'] == prior['objective']
        assert {k:v for k,v in current['result'].items() if k != 'folder'} == {k:v for k,v in prior['result'].items() if k != 'folder'}
    history = read(a.runtime/'e2e/inversion-history.json')
    assert len(history) == len(frozen['inversion_evaluations']) == 11
    for x,y in zip(history, frozen['inversion_evaluations']):
        assert x['objective'] == y['loss'] and x['parameters'] == [y['m1'], y['m2']] and x['gradient'] == [y['g1'], y['g2']]
    inversion = read(a.runtime/'e2e/inversion-summary.json')
    assert inversion['success'] and inversion['recovered'] == frozen['inversion']['recovered']
    reduced=read(a.runtime/'reduced/summary.json')
    prior_reduced=read(HERE.parent/'representative/validation_2026-12-04/multi-coordinate-summary.json')
    assert len(reduced)==24 and reduced==prior_reduced
    api=read(a.runtime/'api-checks-v2/summary.json')
    assert api['lifecycle']['checks_passed'] and api['lifecycle']['rejections']==12
    assert api['native']['checks_passed'] and api['native']['rejections']==2
    assert api['native']['normalization_replay_error']==0 and api['native']['accepted_snapshots']==1
    frames=[read(p) for suite in ('e2e','reduced') for p in (a.runtime/suite).glob('*/capture.json')]
    assert len(frames)==291 and all(x['accepted_snapshots']==1 and x['normalization_replay_error']==0 for x in frames)
    assert 'All tests passed (1009 assertions in 16 test cases)' in (a.runtime/'regressions.log').read_text()
    sensitivity=read(a.runtime/'e2e/sensitivity-summary.json');nonzero=read(a.runtime/'e2e/nonzero-density-summary.json')
    with tarfile.open(HERE.parent/'representative/validation_2026-12-04/experiments.tar.gz') as prior_archive:
        for name,value in (('sensitivity-summary',sensitivity),('nonzero-density-summary',nonzero)):
            old=json.load(prior_archive.extractfile(f'experiments/e2e-final/{name}.json'))
            assert without_folders(value)==without_folders(old),name
    guards={k:read(a.runtime/k/'summary.json') for k in ('build-initial-guard','build-final-guard','build-epoch-guard','e2e-guard','reduced-guard','api-final-guard')}
    assert all(x['returncode']==0 and x['stop_reason'] is None for x in guards.values())
    a.output.mkdir(parents=True, exist_ok=False)
    for name in ('fixed-summary','taylor-summary','inversion-summary','inversion-history','sensitivity-summary','nonzero-density-summary'):
        (a.output/f'{name}.json').write_bytes((a.runtime/'e2e'/f'{name}.json').read_bytes())
    (a.output/'capture-api-summary.json').write_text(json.dumps(api,indent=2)+'\n')
    (a.output/'multi-coordinate-summary.json').write_text(json.dumps(reduced,indent=2)+'\n')
    (a.output/'baseline_comparison.json').write_text(json.dumps(comparisons, indent=2)+'\n')
    manifest = {}
    archive = a.output/'experiments.tar.gz'
    with tarfile.open(archive, 'w:gz') as t:
        for path in sorted(a.runtime.rglob('*')):
            if not path.is_file() or path.name in ('parameters.json','parameters.prm','original.prm'):
                continue
            if path.suffix not in ('.json','.prm','.log','.csv','.txt'):
                continue
            if any(part.startswith(('prototype-', 'plugin-')) for part in path.relative_to(a.runtime).parts):
                continue
            rel = 'experiments/'+str(path.relative_to(a.runtime))
            data = path.read_bytes()
            if path.suffix in ('.log','.prm','.csv'):
                rel += '.gz'
                data = gzip.compress(data, mtime=0)
            info = tarfile.TarInfo(rel); info.size = len(data)
            t.addfile(info, io.BytesIO(data)); manifest[rel] = sha(data)
    with tarfile.open(archive) as t:
        checked = {m.name:sha(t.extractfile(m).read()) for m in t if m.isfile()}
    assert checked == manifest
    sources = ['include/aspect/adjoint/core/simulator_state.h',
               'source/adjoint/core/simulator_state.cc',
               'include/aspect/adjoint/core/instantaneous_stokes_workflow.h',
               'source/adjoint/core/instantaneous_stokes_workflow.cc',
               'benchmarks/adjoint_compressible_stokes/instantaneous_prototype/prototype.cc',
               'benchmarks/adjoint_compressible_stokes/instantaneous_prototype/run.py',
               'benchmarks/adjoint_compressible_stokes/production_integration/representative/run_checks.py',
               str((HERE/'run_checks.py').relative_to(ROOT)),str((HERE/'check.cc').relative_to(ROOT)),
               str((HERE/'CMakeLists.txt').relative_to(ROOT)),str(Path(__file__).resolve().relative_to(ROOT))]
    metadata = dict(branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
                    inherited_environment={'PROTOTYPE_REPRESENTATIVE':'weighted mass'},
                    parent_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    source_sha256={s:sha((ROOT/s).read_bytes()) for s in sources},
                    raw_archive_sha256=sha(archive.read_bytes()), files_sha256=manifest,
                    guards=guards, scope='Release; prepared reverse stage for accepted serial native shell states; native default run/Manager admission unchanged.',
                    comparison='All 18 Taylor rows including forward samples and solver diagnostics, all 24 multi-coordinate rows and all 11 density-inversion evaluations exactly equal to batch5.',
                    captures=dict(native_frames=len(frames),accepted_count=1,max_normalization_replay_error=max(x['normalization_replay_error'] for x in frames)),
                    api='Synthetic signal metadata: failure invalidation, one-shot, re-arm/disarm and RAII slot cleanup. Separately real native signal and zero-seed prepared stage, stale state/invalid seed rejection and primal state/RHS/matrix-action preservation.',
                    corrected_epochs='Initial API lifecycle succeeded but real native snapshot was rejected because epoch counters were recorded at arm/initialization. Fixed by binding epoch metadata at accepted signal; vectors and solve formulas unchanged. Test-fixture compilation also replaced a nonexistent RHS accessor with assembled_linearization().right_hand_side.',
                    known_gap='Caller provides actual initial-denormalized state and current cache lifetime. Parameter/Objective Manager physical-seed capability handoff remains pending; no generalized representative pullback or new forward discretization.')
    (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(dict(passed=True,gradient_groups=len(rows),fixed_objectives=len(fixed),inversion_evaluations=len(history),capture_frames=len(frames),multi_coordinate_cases=len(reduced),archived_records=len(manifest)),indent=2))
if __name__ == '__main__':
    main()
