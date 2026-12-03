#!/usr/bin/env python3
"""Archive this prototype's numerical evidence and verify Cartesian source preservation."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", type=Path, default=Path("/tmp/aspect-instantaneous-prototype"))
    p.add_argument("--destination", type=Path, required=True)
    a = p.parse_args()
    previous = json.loads((HERE.parent / "native_graph_validation_2026-12-03/metadata.json").read_text())
    for name, value in previous["source_sha256"].items():
        # Numerical code must match the preserved accepted baseline. Current
        # priority reports are allowed to acquire an explicit supersession note.
        if name.endswith((".cc", ".h")):
            assert sha(ROOT / name) == value, ("Unexpected baseline source change", name)
    final = a.runtime / "final-release"
    rows = json.loads((final / "taylor-summary.json").read_text())
    assert len(rows) == 18 and all(r["passed"] for r in rows)
    inversion = a.runtime / "final-inversion/inversion-summary.json"
    assert json.loads(inversion.read_text())["success"]
    assert all(r["passed"] for r in json.loads((a.runtime / "final-confirm/taylor-summary.json").read_text()))
    assert all(r["passed"] for r in json.loads((a.runtime / "density-point-debug/nonzero-density-summary.json").read_text())["rows"])
    a.destination.mkdir(parents=True, exist_ok=False)
    files = {}

    def save(source, relative, compress=False):
        target = a.destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if compress:
            target = target.with_suffix(target.suffix + ".gz")
            with source.open("rb") as inp, gzip.open(target, "wb") as out:
                shutil.copyfileobj(inp, out)
        else:
            shutil.copy2(source, target)
        files[str(target.relative_to(a.destination))] = sha(target)

    for source in a.runtime.rglob("*"):
        if not source.is_file() or any(x.startswith("plugin-") for x in source.relative_to(a.runtime).parts):
            continue
        if source.suffix in (".json", ".prm", ".log", ".csv") or source.name == "coefficients.txt":
            save(source, Path("experiments") / source.relative_to(a.runtime), source.suffix in (".log", ".prm", ".csv"))
    sources = list(HERE.glob("*.cc")) + list(HERE.glob("*.h")) + list(HERE.glob("*.py")) + list(HERE.glob("*.md")) + list(HERE.glob("*.prm")) + [HERE / "CMakeLists.txt", HERE.parent / "adjoint_consistency/normalization_audit.h"]
    for source in sources:
        save(source, Path("source_snapshot") / source.relative_to(ROOT))
    for source in (HERE / "figures").glob("*"):
        if source.is_file():
            save(source, Path("figures") / source.name)
    for source in Path("/tmp").glob("instantaneous-*.log"):
        save(source, Path("build_logs") / source.name, True)
    binaries = list(a.runtime.glob("plugin-*/*.so")) + [ROOT / "build-adjoint-release/aspect", ROOT / "build-no-unity/aspect"]
    meta = dict(status="Validated serial fixed-mesh instantaneous compressible prototype; production defaults unchanged",
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                branch=subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
                cartesian_physics_source_hashes_verified=True,
                source_sha256={str(x.relative_to(ROOT)): sha(x) for x in sources},
                binary_sha256={str(x): sha(x) for x in binaries},
                epoch_note="Initial mean-border and later weighted-mass experiments are separate directories; source switch reproduces the former. The final change only adjusts the curved trace-roundoff guard and adds diagnostics/exact material-type restriction. Final native full-geoid Taylor, Debug nonzero-density and inversion runs use the current operators. Binary hashes identify current binaries only.",
                files_sha256=files)
    (a.destination / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (a.destination / "working-tree.patch").write_bytes(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT))
    for name, value in files.items():
        assert sha(a.destination / name) == value
    print(f"Archived and verified {len(files)} files; accepted Cartesian source hashes unchanged")


if __name__ == "__main__":
    main()
