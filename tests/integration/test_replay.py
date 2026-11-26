import json

import pytest

from bist_harness.harness import record_review, replay_analysis, run_analysis
from bist_harness.harness.memory import EpisodicMemory
from bist_harness.schemas import AnalysisRequest


def _req(analysis_id: str) -> AnalysisRequest:
    return AnalysisRequest(
        analysis_id=analysis_id,
        tickers=["BIMAS.IS", "MGROS.IS", "MAVI.IS"],
        as_of="2026-09-10T20:59:59Z",
        scenario="sector_laggard",
        config_hash="replay-cfg-v1",
    )


def test_replay_uses_original_versions_and_review_does_not_rewrite_evidence(tmp_path):
    db = tmp_path / "memory.sqlite"
    res = run_analysis(_req("case-replay-1"), db_path=db)
    ep_before = EpisodicMemory(db).get_episode("case-replay-1")

    review = record_review("case-replay-1", "REJECT", "Historical drawdown too high", db_path=db)
    assert review["decision"] == "REJECT"

    ep_after = EpisodicMemory(db).get_episode("case-replay-1")
    assert ep_after["evidence_json"] == ep_before["evidence_json"]
    assert ep_after["tool_calls_json"] == ep_before["tool_calls_json"]

    replayed = replay_analysis("case-replay-1", mode="recorded", db_path=db)
    assert replayed == res

    recomputed = replay_analysis("case-replay-1", mode="recompute", db_path=db)
    assert recomputed.action == res.action
    assert recomputed.gate_status == res.gate_status


def test_test_memory_isolated(tmp_path):
    db1 = tmp_path / "m1.sqlite"
    db2 = tmp_path / "m2.sqlite"
    run_analysis(_req("isolated-1"), db_path=db1)
    assert json.loads(EpisodicMemory(db1).get_episode("isolated-1")["request_json"])["analysis_id"] == "isolated-1"
    with pytest.raises(KeyError):
        EpisodicMemory(db2).get_episode("isolated-1")
