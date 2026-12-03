#!/usr/bin/env python3
"""Archive completed Q1 acceptance without changing historical audit packets."""
import gzip
import hashlib
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNTIME = Path('/tmp/aspect-conservative-m3b-q1')
DIAGNOSTICS = Path('/Users/hangqian/.codex/diagnostics/aspect-memory-2026-12-03')
DEST = HERE / 'q1_validation'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    DEST.mkdir(exist_ok=True)
    manifest = {}
    metrics = {}

    def save(source, relative):
        target = DEST / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == '.log':
            target = target.with_suffix(target.suffix + '.gz')
            with source.open('rb') as inp, gzip.open(target, 'wb') as out:
                shutil.copyfileobj(inp, out)
        else:
            shutil.copy2(source, target)
        manifest[str(target.relative_to(DEST))] = sha(target)

    def packet(source, category, expected):
        data = json.loads(source.read_text())
        assert len(data['cases']) == expected, source
        save(source, Path(category) / source.name)
        for case in data['cases']:
            folder = source.parent / case['name']
            for file in folder.iterdir():
                if file.suffix in ('.prm', '.log', '.json', '.csv'):
                    save(file, Path(category) / 'cases' / folder.name / file.name)
        return data

    for build in ('debug', 'release'):
        packet(RUNTIME / f'summary-{build}.json', 'space', 9)
        audit = packet(RUNTIME / 'fixed-state' / f'summary-{build}.json', 'fixed-state', 81)
        mutations = []
        for dim in (2, 3):
            for mode in ('velocity', 'eta'):
                cases = [c for c in audit['cases'] if c['dim'] == dim and c['mode'] == mode]
                gaps = [abs(c['omit_compressible_prediction'] - c['fd'][-1]) for c in cases]
                assert min(gaps) > 1e-6
                mutations.append(dict(dim=dim, path=mode, killed=len(gaps), minimum_gap=min(gaps)))
        for case in audit['cases']:
            if case['mode'] != 'cell rho':
                assert abs(case['production_vjp'] - case['fd'][-1]) < 2e-8 * (1 + abs(case['fd'][-1]))
        fixed = packet(RUNTIME / 'reduced' / f'summary-fixed-{build}.json', 'fixed-controls', 30)
        reduced = packet(RUNTIME / 'reduced' / f'summary-reduced-{build}.json', 'reduced', 241)
        assert reduced['checks_passed'] and len(reduced['derivative_checks']) == 54
        certificates = {'primal': [], 'transpose': []}
        for case in reduced['cases']:
            log = (RUNTIME / 'reduced' / case['name'] / 'run.log').read_text()
            for kind in certificates:
                match = re.search(kind + r' certificate: estimated=(\S+) true=(\S+) tolerance=(\S+)', log)
                assert match, (case['name'], kind)
                estimated, actual, tolerance = map(float, match.groups())
                assert actual <= 1.05 * tolerance, (case['name'], kind, actual, tolerance)
                certificates[kind].append(dict(case=case['name'], estimated=estimated, true=actual,
                                               tolerance=tolerance, true_over_tolerance=actual/tolerance))
        certificate_file = DEST / f'residual-certificates-{build}.json'
        certificate_file.write_text(json.dumps(certificates, indent=2) + '\n')
        manifest[certificate_file.name] = sha(certificate_file)
        packet(RUNTIME / 'reduced' / f'summary-reduced-{build}-partition3d.json', 'partition3d', 6)
        rejections = RUNTIME / 'reduced' / f'rejections-{build}.json'
        rejected = json.loads(rejections.read_text())
        assert len(rejected) == 8
        save(rejections, Path('rejections') / rejections.name)
        for row in rejected:
            folder = rejections.parent / f'reject-{build}-{row["name"]}-np{row["ranks"]}'
            for name in ('input.prm', 'run.log'):
                save(folder / name, Path('rejections') / folder.name / name)
        regression = packet(RUNTIME / 'm3a-regression' / f'summary-{build}.json', 'm3a-regression', 157)
        assert regression['checks_passed'] and len(regression['derivative_checks']) == 39
        old_refusals = RUNTIME / 'm3a-regression' / f'rejections-{build}.json'
        old_rejected = json.loads(old_refusals.read_text())
        assert len(old_rejected) == 7
        save(old_refusals, Path('m3a-regression') / old_refusals.name)
        for row in old_rejected:
            folder = old_refusals.parent / f'reject-{build}-{row["name"]}'
            for name in ('input.prm', 'run.log'):
                save(folder / name, Path('m3a-regression') / folder.name / name)
        export = DIAGNOSTICS / f'export-{build}'
        assert json.loads((export / 'validation.json').read_text())['checks_passed']
        for file in export.iterdir():
            if file.suffix in ('.prm', '.log', '.json', '.csv'):
                save(file, Path('export') / export.name / file.name)
        rates = [r for c in reduced['derivative_checks'] for r in c['rates']]
        metrics[build] = dict(reduced_solves=241, derivative_checks=54,
                              taylor_min=min(rates), taylor_max=max(rates),
                              denominator_mutations_killed=sum(c['denominator_mutation_killed'] for c in fixed['cases']),
                              compressible_correction_mutations=mutations,
                              primal_max_true_over_tolerance=max(c['true_over_tolerance'] for c in certificates['primal']),
                              transpose_max_true_over_tolerance=max(c['true_over_tolerance'] for c in certificates['transpose']),
                              m3a_regression_solves=157)

    for file in RUNTIME.glob('*.log'):
        if 'unit' in file.name or 'regression' in file.name:
            save(file, Path('unit') / file.name)
    # Keep numerical evidence locally; do not copy private desktop transcripts/logs.
    for pattern in ('guard-debug*/summary.json', 'guard-debug*/memory.csv',
                    'guard-debug*/command.log', 'stress-debug*/memory-stress.csv',
                    'm3a-*/summary.json', 'm3a-*/memory.csv',
                    'stream-*/summary.json', 'stream-*/memory.csv', 'client-footprint*.txt'):
        for file in DIAGNOSTICS.glob(pattern):
            save(file, Path('memory') / file.relative_to(DIAGNOSTICS))

    sources = []
    for folder in ('include/aspect/adjoint', 'source/adjoint'):
        sources.extend(p for p in (ROOT / folder).rglob('*') if p.suffix in ('.h', '.cc'))
    sources.extend([ROOT / 'source/postprocess/adjoint_kernels.cc'])
    sources.extend(p for p in HERE.rglob('*') if p.suffix in ('.py', '.cc', '.h') and 'q1_validation' not in p.parts)
    unchanged = {}
    historical = json.loads((HERE.parent / 'm3a/validation/metadata.json').read_text())
    for name, value in historical['source_sha256'].items():
        if (ROOT / name).suffix in ('.h', '.cc'):
            sources.append(ROOT / name)
        if name.startswith('benchmarks/adjoint_compressible_stokes/m3a/') and (ROOT / name).suffix in ('.py', '.cc', '.prm'):
            assert sha(ROOT / name) == value, name
            unchanged[name] = value
    historical = json.loads((HERE.parent / 'm1b/validation/metadata.json').read_text())
    for name, value in historical['code_sha256'].items():
        if name.startswith('unit_tests/'):
            assert sha(ROOT / name) == value, name
            unchanged[name] = value
    binary_hashes = {}
    for folder in ('build-no-unity', 'build-adjoint-release'):
        for path in (ROOT / folder).glob('*aspect*'):
            if path.is_file() and (path.name.startswith('aspect-') or path.suffix in ('.so', '.dylib')):
                binary_hashes[str(path.relative_to(ROOT))] = sha(path)
    for path in RUNTIME.rglob('*.so'):
        binary_hashes[str(path)] = sha(path)
    metadata = dict(status='passed within documented frozen uniform-mesh scope', metrics=metrics,
                    source_sha256={str(p.relative_to(ROOT)): sha(p) for p in sources},
                    binary_sha256=binary_hashes, file_sha256=manifest,
                    unchanged_regression_source_sha256=unchanged,
                    memory_scope='ASPECT bounded stress passed; historical desktop 80G cause unresolved')
    (DEST / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
