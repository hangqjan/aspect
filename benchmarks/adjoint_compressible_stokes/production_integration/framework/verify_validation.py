#!/usr/bin/env python3
"""Verify archived phase-7 evidence and current source hashes without PDE runs."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=HERE / 'validation_2026-12-04')
    args = parser.parse_args()
    metadata = json.loads((args.evidence / 'metadata.json').read_text())
    archive = args.evidence / 'experiments.tar.gz'
    assert digest(archive.read_bytes()) == metadata['raw_archive_sha256']
    with tarfile.open(archive) as stream:
        members = {member.name: digest(stream.extractfile(member).read())
                   for member in stream if member.isfile()}
    assert members == metadata['files_sha256']
    for name, expected in metadata['source_sha256'].items():
        assert digest((ROOT / name).read_bytes()) == expected, name
    for name, expected in metadata['summary_sha256'].items():
        assert digest((args.evidence / name).read_bytes()) == expected, name
    rows = json.loads((args.evidence / 'taylor-summary.json').read_text())
    assert len(rows) == 18 and all(row['passed'] for row in rows)
    assert all(guard['returncode'] == 0 and guard['stop_reason'] is None
               for guard in metadata['guards'].values())
    print(json.dumps({'passed': True, 'archive_members': len(members),
                      'source_files': len(metadata['source_sha256']),
                      'gradient_groups': len(rows), 'PDE_tests_executed': False}, indent=2))


if __name__ == '__main__':
    main()
