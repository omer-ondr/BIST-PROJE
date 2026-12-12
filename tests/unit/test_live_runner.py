import json

from bist_harness.harness.memory import EpisodicMemory
from bist_harness.harness.review import record_review
from bist_harness.llm.live_runner import answer_question_with_trace


def _fake_meta(resp: str) -> dict:
    return {
        "response": resp,
        "input_tokens": 420,
        "output_tokens": 90,
        "seconds": 0.5,
        "started_at": "2026-12-02T11:00:00+00:00",
        "completed_at": "2026-12-02T11:00:01+00:00",
        "temperature": 0.0,
        "seed": 42,
        "device": "cpu",
        "dtype": "bfloat16",
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "adapter_sha256": "93b155d1d0e4f5dda8d4c521de9507343aea8a27c7ff5ce278fd90082341c847",
    }


def test_live_question_uses_llm_tool_plan_17_states_and_episodic_memory(monkeypatch, tmp_path):
    import bist_harness.llm.live_runner as lr

    calls = {"n": 0}

    def fake_generate(messages, cfg, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            plan = {
                "supported": True,
                "unsupported_reason": None,
                "scenario": "technical_conditional",
                "is_refusal": False,
                "tickers": ["KRDMD.IS"],
                "start": "2024-01-01",
                "as_of": "2026-09-10",
                "tool_calls": [
                    {
                        "name": "detect_reversal_events",
                        "arguments": {
                            "ticker": "KRDMD.IS",
                            "start": "2024-01-01",
                            "as_of": "2026-09-10",
                            "event_type": "conditional_event",
                            "conditions": ["bollinger_lower_touch", {"kind": "rsi_lte", "threshold": 30}],
                            "horizons": [10, 20],
                            "cluster_consecutive": True,
                        },
                    }
                ],
            }
            return _fake_meta(json.dumps(plan, ensure_ascii=False))
        tool_payload = json.loads(messages[-1]["content"])
        eid = tool_payload["evidence"][0]["evidence_id"]
        return _fake_meta(
            f"KRDMD.IS için 3 kümelenmiş olay (4 ham gün) tespit edildi; 10 işlem gününde 2/3, 20 işlem gününde 1/3 yukarı dönüş görüldü. "
            f"İstatistiksel anlamlılık sağlanmadığı için durum: INVESTIGATE. [{eid}]"
        )

    monkeypatch.setattr(lr, "generate_response", fake_generate)
    db_path = tmp_path / "live_mem.sqlite"
    trace = answer_question_with_trace(
        "KRDMD'de 01.01.2024 – 10.09.2026 döneminde RSI(14) <= 30 ve alt Bollinger dokunuşu olaylarını 10 ve 20 işlem günü için incele.",
        question_id="live-krdmd-test",
        db_path=db_path,
    )
    assert len(trace["states_visited"]) == 17
    assert trace["states_visited"][0] == "START"
    assert trace["states_visited"][-1] == "LOG_AND_CLOSE"
    assert any(tc["tool_name"] == "detect_reversal_events" and tc["state"] == "RUN_PATTERN_AND_REVERSAL_ANALYSIS" for tc in trace["tool_calls"])
    assert trace["validation"]["numerical_passed"] is True
    assert trace["validation"]["citation_passed"] is True
    assert trace["validation"]["action_safety_passed"] is True
    assert trace["validation"]["chosen_action"] == "INVESTIGATE"
    assert trace["validation"]["lookahead_passed"] is True

    # Episode must exist in episodic memory and support human review
    ep = EpisodicMemory(db_path).get_episode(trace["analysis_id"])
    assert ep is not None
    rev = record_review(trace["analysis_id"], "ACCEPT", "Live trace verified", db_path=db_path)
    assert rev["decision"] == "ACCEPT"


def test_live_question_reports_unsupported_analysis(monkeypatch, tmp_path):
    import bist_harness.llm.live_runner as lr

    calls = {"n": 0}

    def fake_generate(messages, cfg, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return _fake_meta(json.dumps({
                "supported": False,
                "unsupported_reason": "Elliott dalga sayımı bu sistemdeki araçlarla desteklenmiyor.",
                "scenario": "unsupported",
                "is_refusal": False,
                "tickers": ["ASELS.IS"],
                "start": "2024-01-01",
                "as_of": "2026-09-10",
                "tool_calls": [],
            }, ensure_ascii=False))
        return _fake_meta("Bu analiz desteklenmiyor: Elliott dalga sayımı için tanımlı deterministik araç yoktur. Durum: INVESTIGATE.")

    monkeypatch.setattr(lr, "generate_response", fake_generate)
    trace = answer_question_with_trace(
        "ASELS için Elliott dalga sayımı yap.",
        question_id="live-unsup",
        db_path=tmp_path / "unsup.sqlite",
    )
    assert trace["supported"] is False
    assert len(trace["states_visited"]) == 17
    assert "desteklenmiyor" in trace["final_response"].lower()
    assert trace["validation"]["action_safety_passed"] is True
