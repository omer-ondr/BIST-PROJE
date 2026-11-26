"""Deterministic replay from episodic memory or verified recomputation."""

from __future__ import annotations

import json
from pathlib import Path

from ..schemas import AnalysisRequest, AnalysisResult, EvidenceBundle
from .memory import DEFAULT_MEMORY_DB, EpisodicMemory


def replay_analysis(
    analysis_id: str,
    mode: str = "recorded",
    *,
    db_path: Path = DEFAULT_MEMORY_DB,
) -> AnalysisResult:
    if mode not in {"recorded", "recompute"}:
        raise ValueError("replay mode must be 'recorded' or 'recompute'")
    episode = EpisodicMemory(db_path).get_episode(analysis_id)
    recorded = AnalysisResult.model_validate_json(episode["result_json"])
    if mode == "recorded":
        return recorded
    from .orchestrator import run_analysis

    request = AnalysisRequest.model_validate_json(episode["request_json"])
    original_bundle = EvidenceBundle.model_validate_json(episode["evidence_json"])
    # Isolate recomputation to a fresh temporary episodic store or overwrite same id after check
    recomputed = run_analysis(request, db_path=db_path)
    if recomputed.action != recorded.action or recomputed.gate_status != recorded.gate_status:
        raise RuntimeError(
            f"recompute drift for {analysis_id}: "
            f"{recorded.action}/{recorded.gate_status} -> {recomputed.action}/{recomputed.gate_status}"
        )
    _ = original_bundle
    return recomputed
