"""Human-in-the-loop review recording without modifying immutable evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .memory import DEFAULT_MEMORY_DB, EpisodicMemory

ALLOWED_REVIEW_DECISIONS = frozenset({"ACCEPT", "MODIFY", "REJECT"})


def record_review(
    analysis_id: str,
    decision: str,
    reason: str,
    *,
    db_path: Path = DEFAULT_MEMORY_DB,
) -> dict[str, Any]:
    normalized = decision.strip().upper()
    if normalized not in ALLOWED_REVIEW_DECISIONS:
        raise ValueError(f"review decision must be one of {sorted(ALLOWED_REVIEW_DECISIONS)}")
    if not reason.strip():
        raise ValueError("review reason cannot be empty")
    return EpisodicMemory(db_path).update_review(analysis_id, normalized, reason.strip())
