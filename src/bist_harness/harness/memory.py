"""Temporal, Episodic, and Procedural memory stores (PDF Section 24)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .permissions import TOOL_PERMISSIONS
from .states import WORKFLOW_STATES

DEFAULT_MEMORY_DB = Path("data/harness/memory.sqlite")


class TemporalMemory:
    """Tracks snapshot hashes and publication metadata used in an analysis run."""

    def __init__(self) -> None:
        self.snapshots: dict[str, dict[str, Any]] = {}

    def record(self, key: str, metadata: dict[str, Any]) -> None:
        self.snapshots[key] = dict(metadata)

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return dict(self.snapshots)


class ProceduralMemory:
    """Stores immutable workflow order, tool permissions, and validation rules."""

    def __init__(self, config_hash: str) -> None:
        self.config_hash = config_hash
        self.workflow_states = list(WORKFLOW_STATES)
        self.tool_permissions = {k: sorted(v) for k, v in TOOL_PERMISSIONS.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "workflow_states": self.workflow_states,
            "tool_permissions": self.tool_permissions,
        }


class EpisodicMemory:
    """SQLite-backed episodic decision log supporting isolated testing and replay."""

    def __init__(self, db_path: Path = DEFAULT_MEMORY_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS episodes (
                        analysis_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        as_of TEXT NOT NULL,
                        request_json TEXT NOT NULL,
                        tool_calls_json TEXT NOT NULL,
                        evidence_json TEXT NOT NULL,
                        backtest_json TEXT NOT NULL,
                        gate_json TEXT NOT NULL,
                        result_json TEXT NOT NULL,
                        temporal_json TEXT NOT NULL,
                        procedural_json TEXT NOT NULL,
                        review_json TEXT
                    )
                    """
                )

    def save_episode(
        self,
        *,
        analysis_id: str,
        as_of: str,
        request_json: str,
        tool_calls_json: str,
        evidence_json: str,
        backtest_json: str,
        gate_json: str,
        result_json: str,
        temporal_json: str,
        procedural_json: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO episodes (
                        analysis_id, created_at, as_of, request_json, tool_calls_json,
                        evidence_json, backtest_json, gate_json, result_json,
                        temporal_json, procedural_json, review_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                    """,
                    (
                        analysis_id,
                        now,
                        as_of,
                        request_json,
                        tool_calls_json,
                        evidence_json,
                        backtest_json,
                        gate_json,
                        result_json,
                        temporal_json,
                        procedural_json,
                    ),
                )

    def get_episode(self, analysis_id: str) -> dict[str, Any]:
        with closing(self._connect()) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM episodes WHERE analysis_id = ?", (analysis_id,)).fetchone()
        if row is None:
            raise KeyError(f"analysis_id not found in episodic memory: {analysis_id}")
        return dict(row)

    def reviewed_episodes_for(self, tickers: list[str], *, exclude: str | None = None, limit: int = 3) -> list[dict[str, Any]]:
        """Human-reviewed past episodes that share a ticker with the current request (most recent first)."""
        wanted = {t.upper().removesuffix(".IS") for t in tickers}
        if not wanted:
            return []
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT analysis_id, as_of, request_json, result_json, review_json FROM episodes "
                "WHERE review_json IS NOT NULL ORDER BY created_at DESC").fetchall()
        out = []
        for analysis_id, as_of, request_json, result_json, review_json in rows:
            if analysis_id == exclude:
                continue
            req_tickers = {t.upper().removesuffix(".IS") for t in json.loads(request_json).get("tickers", [])}
            if not req_tickers & wanted:
                continue
            review = json.loads(review_json)
            out.append({"analysis_id": analysis_id, "as_of": as_of, "tickers": sorted(req_tickers & wanted),
                        "model_action": json.loads(result_json).get("action"), "decision": review.get("decision"),
                        "reason": review.get("reason")})
            if len(out) >= limit:
                break
        return out

    def update_review(self, analysis_id: str, decision: str, reason: str) -> dict[str, Any]:
        episode = self.get_episode(analysis_id)
        review = {
            "decision": decision,
            "reason": reason,
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
            "original_action": json.loads(episode["result_json"])["action"],
        }
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "UPDATE episodes SET review_json = ? WHERE analysis_id = ?",
                    (json.dumps(review, ensure_ascii=False), analysis_id),
                )
        return review
