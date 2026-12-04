#!/usr/bin/env python3
"""Remove only the exact expanded v1 evidence duplicate after full verification.

Default is a dry run. The two paths are intentionally fixed; this is not a
general benchmark deletion tool. All tracked archive parts remain intact.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = HERE.parent


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            result.update(data)
    return result.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply", action="store_true")
    args = p.parse_args()
    expanded = BASE / "instantaneous_prototype/validation_2026-12-03"
    milestone = BASE / "milestone_v1"
    archive = milestone / "validated-evidence.tar.gz"
    manifest_path = "benchmarks/adjoint_compressible_stokes/milestone_v1/evidence_manifest.json"
    frozen = subprocess.check_output([
        "git", "show", "instantaneous-compressible-prototype-v1:" + manifest_path], cwd=ROOT)
    assert frozen == (ROOT / manifest_path).read_bytes(), "The archive manifest differs from the frozen tag"
    manifest = json.loads(frozen)
    for part in manifest["parts"]:
        assert sha(milestone / part["name"]) == part["sha256"]
    assert sha(archive) == manifest["sha256"]
    tracked = subprocess.check_output(["git", "ls-files", str(expanded.relative_to(ROOT))], cwd=ROOT)
    assert not tracked, "Cleanup only admits this untracked duplicate; tracked evidence must not be removed"
    expected = {}
    with tarfile.open(archive, "r|gz") as t:
        for member in t:
            path = PurePosixPath(member.name)
            assert not path.is_absolute() and ".." not in path.parts
            assert path.parts[0] == expanded.name
            if member.isdir():
                continue
            assert member.isfile()
            digest = hashlib.sha256()
            stream = t.extractfile(member)
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
            expected[str(PurePosixPath(*path.parts[1:]))] = digest.hexdigest()
    actual = {str(x.relative_to(expanded)): x for x in expanded.rglob("*") if x.is_file()}
    assert set(actual) == set(expected), "Expanded evidence has missing or extra files; nothing removed"
    for name, path in actual.items():
        assert not path.is_symlink() and sha(path) == expected[name], path
    # Keep the original searchable index at its old path, byte for byte.
    metadata = (expanded / "metadata.json").read_bytes()
    expanded_bytes = sum(x.stat().st_size for x in actual.values())
    archive_bytes = archive.stat().st_size
    result = dict(applied=args.apply, archive_sha256=manifest["sha256"],
                  expanded_files_verified=len(actual), tracked_parts_verified=len(manifest["parts"]),
                  expanded_directory=str(expanded.relative_to(ROOT)),
                  redundant_assembled_archive=str(archive.relative_to(ROOT)),
                  retained_metadata_sha256=hashlib.sha256(metadata).hexdigest(),
                  logical_bytes_removable=expanded_bytes+archive_bytes-len(metadata),
                  note="Only the verified expanded duplicate and its assembled tar copy; immutable parts, reports, source, regressions and unrelated runs are retained.")
    if args.apply:
        assert expanded.resolve() == ROOT / "benchmarks/adjoint_compressible_stokes/instantaneous_prototype/validation_2026-12-03"
        shutil.rmtree(expanded)
        expanded.mkdir()
        (expanded / "metadata.json").write_bytes(metadata)
        (expanded / "README.md").write_text(
            "# Archived v1 evidence\n\nThe full expanded duplicate was removed after matching every file "
            "against the immutable tracked archive. The original metadata index is retained.\n\n"
            "Restore from the repository root:\n\n```sh\n"
            "cat benchmarks/adjoint_compressible_stokes/milestone_v1/validated-evidence.tar.gz.part0* "
            "> /tmp/aspect-v1-evidence.tar.gz\n"
            "shasum -a 256 /tmp/aspect-v1-evidence.tar.gz\n"
            "tar -xzf /tmp/aspect-v1-evidence.tar.gz -C benchmarks/adjoint_compressible_stokes/instantaneous_prototype\n"
            "```\n\nExpected SHA256: `"+manifest["sha256"]+"`. "
            "Compact reports and learning-package data remain directly available.\n")
        archive.unlink()
        (HERE / "CLEANUP_RESULT.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
