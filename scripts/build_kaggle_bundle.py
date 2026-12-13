"""Build kaggle_v3_bundle.zip: code + runtime data + held-out test set + trained adapter (frozen, hashed).

    python scripts/build_kaggle_bundle.py --adapter artifacts/qwen-bist-v3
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
    ap.add_argument("--adapter", default="artifacts/qwen-bist-v3")
    ap.add_argument("--output", default="kaggle_v3_bundle.zip")
    a = ap.parse_args()
    adapter_root = ROOT / a.adapter
    report = json.loads((adapter_root / "training.json").read_text(encoding="utf-8"))
    weights = adapter_root / "adapter" / "adapter_model.safetensors"
    if sha256(weights) != report["adapter_sha256"]:
        raise SystemExit("adapter checksum differs from training.json")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    files = []
    for d in INCLUDE_DIRS:
        files += [p for p in (ROOT / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    files += [ROOT / f for f in INCLUDE_FILES]
    # Adapter, training report and reload check; checkpoints and the copied training data are not needed at run time.
    files += [p for p in adapter_root.rglob("*") if p.is_file()
              and not {"checkpoints", "data"} & set(p.relative_to(adapter_root).parts)]
    manifest = {"git_commit": commit, "adapter_dir": a.adapter, "adapter_sha256": report["adapter_sha256"],
                "base_model": report["model"], "base_revision": report["revision"], "file_count": len(files)}
    with zipfile.ZipFile(ROOT / a.output, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, p.relative_to(ROOT).as_posix())
        zf.writestr("bundle_manifest.json", json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), "\n->", a.output, sha256(ROOT / a.output))


if __name__ == "__main__":
    main()
