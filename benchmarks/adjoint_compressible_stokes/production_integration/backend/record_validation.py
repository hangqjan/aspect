#!/usr/bin/env python3
"""Compare migrated bounded serial transpose backend with frozen evidence and save compact raw records."""
import argparse
import gzip
import hashlib
import io
import json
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
    previous = {(x['objective'], x['control']): x for x in frozen['gradient_groups']}
    rows = read(a.runtime/'e2e/taylor-summary.json')
    assert len(rows) == 18 and all(x['passed'] for x in rows)
    prior_backend = {(x['objective'],x['control']):x['base'] for x in read(HERE.parent/'geoid/validation_2026-12-04/taylor-summary.json')}
    comparisons = []
    for row in rows:
        ref = previous[row['objective'], row['control']]
        diffs = dict(gradient=row['gradient']-ref['adjoint_directional_derivative'],
                     fd=row['richardson_difference']-ref['fd_richardson'],
                     orders=max(abs(row['orders'][i]-ref[f'order_{i+1}']) for i in range(2)),
                     raw_residual=row['base']['transpose_raw_true']-ref['adjoint_raw_true'],
                     augmented_residual=row['base']['transpose_augmented_true']-ref['adjoint_augmented_true'])
        for field in ('gauge_multiplier','rhs_compatibility','primal_pre_true','primal_post_true','primal_estimated'):
            diffs[field]=row['base'][field]-prior_backend[row['objective'],row['control']][field]
        assert all(x == 0 for x in diffs.values()), (row['objective'], diffs)
        comparisons.append(dict(objective=row['objective'], control=row['control'], differences=diffs))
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
    api = read(a.runtime/'api-checks-v2/summary.json')
    assert len(api)==2 and all(x['checks_passed'] for x in api)
    assert api[0]['free_dofs']==1896 and api[1]['free_dofs']==17140
    assert api[0]['rejections']==5 and api[1]['rejections']==1
    assert 'All tests passed (1009 assertions in 16 test cases)' in (a.runtime/'regressions.log').read_text()
    sensitivity = read(a.runtime/'e2e/sensitivity-summary.json')
    nonzero = read(a.runtime/'e2e/nonzero-density-summary.json')
    assert len(sensitivity) == 10 and all(x['passed'] for x in nonzero['rows'])
    def without_folders(x):
        if isinstance(x, dict): return {k:without_folders(v) for k,v in x.items() if k != 'folder'}
        if isinstance(x, list): return [without_folders(v) for v in x]
        return x
    # Batch1 raw results are included in its immutable evidence archive.
    with tarfile.open(HERE.parent/'normalization/validation_2026-12-04/experiments.tar.gz') as prior_archive:
        for name, value in (('sensitivity-summary', sensitivity), ('nonzero-density-summary', nonzero)):
            prior = json.load(prior_archive.extractfile(f'experiments/e2e/{name}.json'))
            assert without_folders(value) == without_folders(prior), name
    guards = {k: read(a.runtime/k/'summary.json') for k in ('build-guard','build-final-guard','e2e-guard','api-final-guard')}
    assert all(x['returncode'] == 0 and x['stop_reason'] is None for x in guards.values())
    a.output.mkdir(parents=True, exist_ok=False)
    for name in ('fixed-summary','taylor-summary','inversion-summary','inversion-history','sensitivity-summary','nonzero-density-summary'):
        (a.output/f'{name}.json').write_bytes((a.runtime/'e2e'/f'{name}.json').read_bytes())
    (a.output/'api-summary.json').write_text(json.dumps(api, indent=2)+'\n')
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
    sources = ['include/aspect/adjoint/operators/stokes_adjoint_solver.h',
               'source/adjoint/operators/stokes_adjoint_solver.cc',
               'benchmarks/adjoint_compressible_stokes/instantaneous_prototype/prototype.cc',
               'benchmarks/adjoint_compressible_stokes/instantaneous_prototype/run.py',
               str((HERE/'run_checks.py').relative_to(ROOT)),
               str((HERE/'check.cc').relative_to(ROOT)),
               str((HERE/'CMakeLists.txt').relative_to(ROOT)),
               str(Path(__file__).resolve().relative_to(ROOT))]
    metadata = dict(branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
                    inherited_environment={'PROTOTYPE_REPRESENTATIVE':'weighted mass'},
                    parent_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    source_sha256={s:sha((ROOT/s).read_bytes()) for s in sources},
                    raw_archive_sha256=sha(archive.read_bytes()), files_sha256=manifest,
                    guards=guards, scope='Release; bounded native 3D Q2/Q1 serial shell backend. No production default, distributed backend or workflow admission change.',
                    frozen_comparison='18 groups and all 11 inversion evaluations exactly equal; all six fixed-state predictions, finite differences and mutation gaps exactly equal to batch1.',
                    api_checks='Zero seed; wrong layout, mean, nonfinite/advected/constrained seeds; output preserved on rejection; primal state/RHS/matrix action unchanged; 17140-free-DoF fixture rejected before dense allocation.',
                    failed_fixture_epoch='api-checks/refinement-1 failed error-message substring matching because deal.II wraps exception text. api-checks-v2 normalizes whitespace; main backend and numerical thresholds unchanged.',
                    known_gap='Weighted representative viscosity correction remains a benchmark directional scalar; no generalized pullback or full high-dimensional viscosity covector is added.')
    (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(dict(passed=True,gradient_groups=len(rows),fixed_objectives=len(fixed),inversion_evaluations=len(history),api_cases=len(api),archived_records=len(manifest)),indent=2))
if __name__ == '__main__':
    main()
