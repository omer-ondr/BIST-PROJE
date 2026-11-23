"""Immutable Parquet snapshots with SHA-256 content verification."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd


def save_snapshot(root: Path, frame: pd.DataFrame, metadata: dict) -> Path:
    directory = Path(root) / uuid4().hex
    directory.mkdir(parents=True)
    payload = directory / "bars.parquet"
    frame.to_parquet(payload, index=True)
    manifest = {
        "schema_version": 1, "file": payload.name,
        "sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
        "rows": len(frame), "created_at": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata,
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    return path


def load_snapshot(path: Path) -> tuple[pd.DataFrame, dict]:
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    payload = (path.parent / manifest["file"]).resolve()
    if payload.parent != path.parent.resolve():
        raise ValueError("snapshot path escapes manifest directory")
    if hashlib.sha256(payload.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("snapshot hash mismatch")
    frame = pd.read_parquet(payload)
    if len(frame) != manifest["rows"]:
        raise ValueError("snapshot row count mismatch")
    return frame, manifest
