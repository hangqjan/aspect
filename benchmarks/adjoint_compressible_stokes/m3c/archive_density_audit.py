#!/usr/bin/env python3
"""Preserve partial M3c evidence, including explicit failed scientific gates."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUNTIME=Path('/tmp/aspect-conservative-m3c')
DEST=HERE/'density_validation'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    DEST.mkdir(exist_ok=True)
    manifests={}
    summaries={}
    for build in ('debug','release'):
        summary=json.loads((RUNTIME/f'density-summary-{build}.json').read_text())
        assert len(summary['cases'])==4 and summary['density_map_checks_passed']
        assert not summary['complete_M3c_acceptance']
        summaries[build]=summary
    previous=json.loads((HERE.parent/'m3b/q1_validation/metadata.json').read_text())
    for name,digest in previous['source_sha256'].items():assert sha(ROOT/name)==digest,name
    for file in RUNTIME.rglob('*'):
        if not file.is_file() or file.suffix not in ('.log','.json','.prm','.csv'):continue
        if any(part.startswith('plugin-') for part in file.relative_to(RUNTIME).parts):continue
        target=DEST/file.relative_to(RUNTIME);target.parent.mkdir(parents=True,exist_ok=True)
        if file.suffix=='.log':
            target=target.with_suffix('.log.gz')
            with file.open('rb') as inp,gzip.open(target,'wb') as out:shutil.copyfileobj(inp,out)
        else:shutil.copy2(file,target)
        manifests[str(target.relative_to(DEST))]=sha(target)
    metadata=dict(complete_M3c_acceptance=False,production_gate_opened=False,
                  summaries=summaries,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in HERE.iterdir() if p.is_file()},
                  plugin_sha256={str(p):sha(p) for p in RUNTIME.glob('plugin-*/*.so')},
                  previous_M3b_source_hashes_verified=True,files_sha256=manifests)
    (DEST/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('Archived partial M3c audit; production gate remains closed.')

if __name__=='__main__':main()
