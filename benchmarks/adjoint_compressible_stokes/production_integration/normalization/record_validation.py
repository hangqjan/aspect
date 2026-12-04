#!/usr/bin/env python3
"""Save compact migration evidence and compare actual results to frozen v1."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", type=Path, default=Path("/tmp/aspect-integration-p1"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = json.loads((a.runtime / "e2e/taylor-summary.json").read_text())
    old = json.loads((HERE.parents[1] / "learning_package_v1/validation/consolidated_validation.json").read_text())
    previous = {(x["objective"], x["control"]): x for x in old["gradient_groups"]}
    comparisons = []
    for row in rows:
        reference = previous[row["objective"], row["control"]]
        comparison = dict(objective=row["objective"], control=row["control"], passed=row["passed"],
                          gradient_difference=row["gradient"]-reference["adjoint_directional_derivative"],
                          fd_difference=row["richardson_difference"]-reference["fd_richardson"],
                          order_difference=max(abs(row["orders"][i]-reference[f"order_{i+1}"]) for i in range(2)),
                          augmented_residual_difference=row["base"]["transpose_augmented_true"]-reference["adjoint_augmented_true"],
                          raw_residual_difference=row["base"]["transpose_raw_true"]-reference["adjoint_raw_true"])
        assert comparison["passed"]
        comparisons.append(comparison)
    assert len(rows) == 18
    # The compact v1 worked case contains its actual objective, not just derivatives.
    worked = json.loads((HERE.parents[1] / "learning_package_v1/validation/full_geoid_mixed.json").read_text())
    current = next(r for r in rows if r["objective"] == "full geoid" and r["control"] == "mixed")
    assert current["base"]["objective"] == worked["base"]["objective"]
    inversion = json.loads((a.runtime / "e2e/inversion-summary.json").read_text())
    assert inversion["success"] and inversion["recovered"] == old["inversion"]["recovered"]
    history = json.loads((a.runtime / "e2e/inversion-history.json").read_text())
    assert len(history) == len(old["inversion_evaluations"])
    for current, reference in zip(history, old["inversion_evaluations"]):
        assert current["objective"] == reference["loss"]
        assert current["parameters"] == [reference["m1"], reference["m2"]]
        assert current["gradient"] == [reference["g1"], reference["g2"]]
    assert "All tests passed (1009 assertions in 16 test cases)" in (a.runtime / "regressions.log").read_text(errors="replace")
    operator = json.loads((a.runtime / "operator-checks-v6/summary.json").read_text())
    assert len(operator) == 8 and all(x["graph"]["checks_passed"] and x["api"]["checks_passed"] for x in operator)
    a.output.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for path in a.runtime.rglob("*"):
        if not path.is_file() or path.name in ("parameters.json", "original.prm"):
            continue
        rel = path.relative_to(a.runtime)
        if len(rel.parts) == 1 and path.name.startswith("archive"):
            continue
        if path.name == "parameters.prm" and str(rel) not in (
                "e2e/0007-taylor-base/parameters.prm",
                "operator-checks-v6/box-surface-np1/parameters.prm"):
            continue
        if any(s.startswith(("prototype-", "audit-")) for s in rel.parts):
            continue
        if path.suffix not in (".json", ".prm", ".log", ".csv", ".txt"):
            continue
        target = a.output / "experiments" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix in (".prm", ".log", ".csv"):
            target = target.with_suffix(target.suffix+".gz")
            with path.open("rb") as inp, target.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as out:
                shutil.copyfileobj(inp, out)
        else:
            shutil.copyfile(path, target)
        manifest[str(target.relative_to(a.output))] = sha(target)
    sources = [ROOT / "include/aspect/adjoint/operators/pressure_normalization.h",
               ROOT / "source/adjoint/operators/pressure_normalization.cc",
               HERE.parents[1] / "adjoint_consistency/normalization_audit.h",
               HERE.parents[1] / "instantaneous_prototype/prototype.cc",
               HERE / "check.cc", HERE / "run.py", HERE / "CMakeLists.txt", Path(__file__).resolve()]
    # Keep one verified evidence archive, not thousands of daily output files.
    archive = a.output / "experiments.tar.gz"
    with tarfile.open(archive, "w:gz") as t:
        t.add(a.output / "experiments", arcname="experiments")
    archived = {}
    with tarfile.open(archive, "r|gz") as t:
        for member in t:
            if member.isfile():
                h = hashlib.sha256()
                stream = t.extractfile(member)
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
                archived[member.name] = h.hexdigest()
    assert archived == manifest
    shutil.rmtree(a.output / "experiments")
    for name in ("taylor-summary.json", "fixed-summary.json", "inversion-summary.json", "inversion-history.json"):
        shutil.copyfile(a.runtime / "e2e" / name, a.output / name)
    shutil.copyfile(a.runtime / "operator-checks-v6/summary.json", a.output / "operator-summary.json")
    summary = dict(branch=subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
                   historical_base="ce99488d30cf99820acf0a1e8e6b8b62e4a3c1e8",
                   source_sha256={str(x.relative_to(ROOT)): sha(x) for x in sources},
                   files_sha256=manifest, comparisons=comparisons,
                   full_geoid_objective_bitwise_equal=True,
                   inversion_recovered_bitwise_equal=True,
                   inversion_evaluation_history_bitwise_equal=True,
                   raw_archive=archive.name, raw_archive_sha256=sha(archive),
                   operator_cases=8, e2e_gradient_groups=18,
                   regression="16 cases / 1009 assertions; Release",
                   scope="Normalization operator migration; sphere full workflow remains a serial experimental plugin",
                   failed_fixture_epochs="v1 natural relevance did not guarantee ghosts; v2 surface-only Controlled initialization; v3 incompressible material with compressible mass; v4/v5 owned-minus-ghost state comparison. These were harness errors, not relabelled successes.")
    (a.output / "metadata.json").write_text(json.dumps(summary, indent=2)+"\n")
    (a.output / "baseline_comparison.json").write_text(json.dumps(comparisons, indent=2)+"\n")
    print("Archived", len(manifest), "files; native operator and full reduced-objective migration checks passed")


if __name__ == "__main__":
    main()
