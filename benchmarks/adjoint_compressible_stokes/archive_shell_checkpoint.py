#!/usr/bin/env python3
"""Save partial shell evidence and current source state without replacing prior packets."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import argparse

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def sha(path):
    result=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',default='native_graph_validation_2026-12-03')
    args=parser.parse_args()
    DEST=HERE/args.destination
    DEST.mkdir(exist_ok=True)
    files={}
    previous=json.loads((HERE/'m3b/q1_validation/metadata.json').read_text())
    known_guard='benchmarks/adjoint_compressible_stokes/m3b/memory/guarded_run.py'
    deltas={}
    for name,value in previous['source_sha256'].items():
        current=sha(ROOT/name)
        if current!=value:
            assert name==known_guard,('Unexpected Cartesian source change',name)
            deltas[name]=dict(previous=value,current=current,reason='Clear stale summary at the beginning of a new guarded run; no physical operator change')

    def save(source,relative,compress=False):
        target=DEST/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if compress:
            target=target.with_suffix(target.suffix+'.gz')
            with source.open('rb') as inp,gzip.open(target,'wb') as out:shutil.copyfileobj(inp,out)
        else:shutil.copy2(source,target)
        files[str(target.relative_to(DEST))]=sha(target)

    for runtime in (Path('/tmp/aspect-conservative-m3c'),Path('/tmp/aspect-m2-shell')):
        for path in runtime.rglob('*'):
            if not path.is_file() or path.suffix not in ('.log','.json','.prm','.csv','.npz'):continue
            relative=path.relative_to(runtime)
            if any(part.startswith('plugin-') for part in relative.parts):continue
            save(path,Path('experiments')/runtime.name/relative,path.suffix in ('.log','.csv','.prm'))
    sources={ROOT/name for name in previous['source_sha256']}
    sources.update([ROOT/'include/aspect/adjoint/operators/density_geoid_operator.h',ROOT/'source/adjoint/operators/density_geoid_operator.cc',HERE/'SHELL_CHECKPOINT_2026-12-03.md',HERE/'ADJOINT_CONSISTENCY_2026-12-03.md',Path(__file__)])
    for directory in ('m2_shell','m3b_curved','m3c_volume','m3c_full','m3c','adjoint_consistency'):
        for path in (HERE/directory).rglob('*'):
            if 'density_validation' in path.parts:continue
            if path.is_file() and (path.suffix in ('.h','.cc','.py','.md','.prm') or path.name=='CMakeLists.txt'):sources.add(path)
    for path in sources:save(path,Path('source_snapshot')/path.relative_to(ROOT))
    binaries=[ROOT/'build-no-unity/aspect',ROOT/'build-adjoint-release/aspect']
    binaries+=list(Path('/tmp/aspect-conservative-m3c').glob('plugin-*/*.so'))
    metadata=dict(status='native graph investigation; forward-method repairs are separate; full workflow not accepted',
        milestones=dict(M2_shell='forward-method research separate from adjoint consistency',M3b_curved='new forward method on hold; full native VJP implementation pending',M3c_volume='primitive and observation-only loss verified; full workflow incomplete',M3c_full='closed pending actual native graph/adjoint validation'),
        new_curved_forward_enabled=False,production_native_graph_enabled=False,
        source_sha256={str(path.relative_to(ROOT)):sha(path) for path in sources},
        current_binary_sha256={str(path):sha(path) for path in binaries},
        historical_case_binary_epoch_note='Earlier records retain their historical execution epochs; current binary hashes do not claim every historical case ran this final binary.',
        known_monitor_delta=deltas,cartesian_physics_source_hashes_verified=True,
        files_sha256=files)
    (DEST/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (DEST/'working-tree.patch').write_bytes(subprocess.check_output(['git','diff','HEAD'],cwd=ROOT))
    print('Archived',len(files),'files; prior Cartesian physical sources verified; all shell gates remain closed.')

if __name__=='__main__':main()
