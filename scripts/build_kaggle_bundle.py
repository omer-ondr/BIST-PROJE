"""Build kaggle_v3_bundle.zip: code + runtime data + held-out test set + trained adapter (frozen, hashed).

    python scripts/build_kaggle_bundle.py --adapter artifacts/qwen-bist-v4 --extra-adapter artifacts/qwen-bist-v3

The first adapter is the one the live notebook uses; extra adapters ride along for side-by-side checks (notebook 07).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIRS = ["src/bist_harness", "configs", "data/market", "data/context", "data/tcmb_fx", "data/technical"]
INCLUDE_FILES = ["pyproject.toml", "data/sft/bist-v3/test.jsonl", "data/sft/bist-v3/manifest.json", "questions.txt"]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="artifacts/qwen-bist-v4")
    ap.add_argument("--extra-adapter", action="append", default=None)
    ap.add_argument("--output", default="kaggle_v3_bundle.zip")
    a = ap.parse_args()
    extra = ["artifacts/qwen-bist-v3"] if a.extra_adapter is None else a.extra_adapter
    reports = {}
    for name in [a.adapter, *extra]:
        report = json.loads((ROOT / name / "training.json").read_text(encoding="utf-8"))
        if sha256(ROOT / name / "adapter" / "adapter_model.safetensors") != report["adapter_sha256"]:
            raise SystemExit(f"{name}: adapter checksum differs from training.json")
        reports[name] = report
    report = reports[a.adapter]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    files = []
    for d in INCLUDE_DIRS:
        files += [p for p in (ROOT / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    files += [ROOT / f for f in INCLUDE_FILES]
    # Adapter, training report and reload check; checkpoints and the copied training data are not needed at run time.
    for name in reports:
        root = ROOT / name
        files += [p for p in root.rglob("*") if p.is_file() and not {"checkpoints", "data"} & set(p.relative_to(root).parts)]
    # earlier v3 NF4 results on the same held-out questions, for the v3/v4 comparison printout
    files += [ROOT / "reports/eval_v3/nf4_vs_fp16/nf4_finetuned.jsonl"]
    manifest = {"git_commit": commit, "adapter_dir": a.adapter, "adapter_sha256": report["adapter_sha256"],
                "extra_adapters": {n: reports[n]["adapter_sha256"] for n in extra},
                "base_model": report["model"], "base_revision": report["revision"], "file_count": len(files)}
    with zipfile.ZipFile(ROOT / a.output, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, p.relative_to(ROOT).as_posix())
        zf.writestr("bundle_manifest.json", json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), "\n->", a.output, sha256(ROOT / a.output))


if __name__ == "__main__":
    main()
