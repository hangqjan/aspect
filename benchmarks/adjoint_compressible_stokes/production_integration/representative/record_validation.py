#!/usr/bin/env python3
"""Compare typed representative control covectors with frozen evidence and save compact raw records."""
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
    previous = {(x['objective'], x['control']): x for x in frozen['gradient_groups']}
    rows = read(a.runtime/'e2e-final/taylor-summary.json')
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
        eps=sys.float_info.epsilon
        gradient_floor=128*eps*max(abs(row['gradient']),abs(reference_gradient := ref['adjoint_directional_derivative']),1e-30)
        assert abs(diffs['gradient'])<=gradient_floor, (row['objective'],diffs)
        assert diffs['fd']==0 and diffs['raw_residual']==0 and diffs['augmented_residual']==0
        assert all(diffs[field]==0 for field in ('gauge_multiplier','rhs_compatibility','primal_pre_true','primal_post_true','primal_estimated'))
        prior_row=next(x for x in read(HERE.parent/'backend/validation_2026-12-04/taylor-summary.json') if x['objective']==row['objective'] and x['control']==row['control'])
        delta=abs(diffs['gradient']);order_floors=[]
        for i in range(2):
            uncertainty=sum((row['steps'][j]*delta+2*eps*abs(row['steps'][j]*reference_gradient))/prior_row['remainders'][j] for j in (i,i+1))
            floor=8*eps*(1+abs(prior_row['orders'][i]))+4*uncertainty/math.log(2)
            assert abs(row['orders'][i]-prior_row['orders'][i])<=floor
            order_floors.append(floor)
        diffs['gradient_roundoff_bound']=gradient_floor;diffs['order_roundoff_bounds']=order_floors
        comparisons.append(dict(objective=row['objective'], control=row['control'], differences=diffs))
    fixed = read(a.runtime/'e2e-final/fixed-summary.json')
    prior_fixed = read(HERE.parent/'normalization/validation_2026-12-04/fixed-summary.json')
    assert len(fixed) == 6
    for current, prior in zip(fixed, prior_fixed):
        assert current['objective'] == prior['objective']
        assert {k:v for k,v in current['result'].items() if k != 'folder'} == {k:v for k,v in prior['result'].items() if k != 'folder'}
    history = read(a.runtime/'e2e-final/inversion-history.json')
    assert len(history) == len(frozen['inversion_evaluations']) == 11
    for x,y in zip(history, frozen['inversion_evaluations']):
        assert x['objective'] == y['loss'] and x['parameters'] == [y['m1'], y['m2']] and x['gradient'] == [y['g1'], y['g2']]
    inversion = read(a.runtime/'e2e-final/inversion-summary.json')
    assert inversion['success'] and inversion['recovered'] == frozen['inversion']['recovered']
    fixed_mass=read(a.runtime/'fixed-final/summary.json');reduced=read(a.runtime/'reduced-final/summary.json')
    assert len(fixed_mass)==24 and len(reduced)==24 and all(x['passed'] for x in fixed_mass+reduced)
    assert sum(x['taylor_required'] for x in reduced)==12
    assert all(abs(x['gradient'])>100*(1e-9+1e-6*abs(x['gradient'])) for x in fixed_mass)
    assert 'All tests passed (1009 assertions in 16 test cases)' in (a.runtime/'regressions-final.log').read_text()
    sensitivity = read(a.runtime/'e2e-final/sensitivity-summary.json')
    nonzero = read(a.runtime/'e2e-final/nonzero-density-summary.json')
    assert len(sensitivity) == 10 and all(x['passed'] for x in nonzero['rows'])
    def compare_result(current,reference):
        for key in current:
            if key=='folder':continue
            if key in ('eta','log_eta','mixed'):
                floor=128*sys.float_info.epsilon*max(abs(current[key]),abs(reference[key]),1e-30)
                assert abs(current[key]-reference[key])<=floor,(key,current[key],reference[key])
            else:assert current[key]==reference[key],key
    with tarfile.open(HERE.parent/'normalization/validation_2026-12-04/experiments.tar.gz') as prior_archive:
        prior_sensitivity=json.load(prior_archive.extractfile('experiments/e2e/sensitivity-summary.json'))
        for current,reference in zip(sensitivity,prior_sensitivity):
            assert current['objective']==reference['objective'] and current['changes']==reference['changes']
            assert current['objective_difference']==reference['objective_difference']
            compare_result(current['base'],reference['base']);compare_result(current['result'],reference['result'])
            for key in ('eta','rho','mixed'):
                delta=abs(current['gradient_differences'][key]-reference['gradient_differences'][key])
                floor=128*sys.float_info.epsilon*sum(abs(x[key]) for x in (current['base'],reference['base'],current['result'],reference['result']))
                assert delta<=floor
        prior_nonzero=json.load(prior_archive.extractfile('experiments/e2e/nonzero-density-summary.json'))
        assert nonzero['point']==prior_nonzero['point'] and nonzero['rows']==prior_nonzero['rows']
        compare_result(nonzero['base'],prior_nonzero['base'])
    guards = {k: read(a.runtime/k/'summary.json') for k in ('build-guard','build-final-guard','build-admission-guard','e2e-final-guard','fixed-final-guard','reduced-final-guard')}
    assert all(x['returncode'] == 0 and x['stop_reason'] is None for x in guards.values())
    a.output.mkdir(parents=True, exist_ok=False)
    for name in ('fixed-summary','taylor-summary','inversion-summary','inversion-history','sensitivity-summary','nonzero-density-summary'):
        (a.output/f'{name}.json').write_bytes((a.runtime/'e2e-final'/f'{name}.json').read_bytes())
    (a.output/'fixed-mass-summary.json').write_text(json.dumps(fixed_mass,indent=2)+'\n')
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
    sources = ['include/aspect/adjoint/operators/conservative_cbf_controls.h',
               'source/adjoint/operators/conservative_cbf_controls.cc',
               'benchmarks/adjoint_compressible_stokes/instantaneous_prototype/prototype.cc',
               'benchmarks/adjoint_compressible_stokes/instantaneous_prototype/run.py',
               str((HERE/'run_checks.py').relative_to(ROOT)),
               str(Path(__file__).resolve().relative_to(ROOT))]
    metadata = dict(branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
                    inherited_environment={'PROTOTYPE_REPRESENTATIVE':'weighted mass'},
                    parent_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    source_sha256={s:sha((ROOT/s).read_bytes()) for s in sources},
                    raw_archive_sha256=sha(archive.read_bytes()), files_sha256=manifest,
                    guards=guards, scope='Release; serial native Q2/Q1 shell, standard non-BFBT pressure mass, frozen dependencies and fixed pressure scaling.',
                    frozen_comparison='18 groups pass original thresholds; FD, state/solver diagnostics and all 11 density-inversion evaluations exactly equal. Eta contractions may differ by the recorded floating reduction bounds; fixed-state paths unchanged.',
                    extra_validation='24 actual pressure-mass partial fixed-state FD checks across 4 P0 directions and 3 pressure scales; 24 reduced comparisons, including 12 dense-direction Taylor checks and 12 unit-cell FD checks. Both additive and log controls.',
                    initial_epoch='Three drivers were explicitly stopped before final completion to add non-BFBT/Q2Q1 admission. Initial outputs and source hashes retained; no numerical test failure prompted this stop.',
                    known_gap='Existing partial weighted representative correction only; no generalized Krylov or normalized-mean quotient pullback. Workflow, state capture and general optimizer interfaces remain pending.')
    (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(dict(passed=True,gradient_groups=len(rows),fixed_objectives=len(fixed),inversion_evaluations=len(history),fixed_mass_cases=len(fixed_mass),multi_coordinate_cases=len(reduced),archived_records=len(manifest)),indent=2))
if __name__ == '__main__':
    main()
