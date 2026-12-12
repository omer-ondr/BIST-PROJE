import json

from bist_harness.llm.evaluate import evaluate_model
from bist_harness.llm.validators import (
    check_action_and_safety,
    check_citations,
    check_numerical_hallucination,
)


def test_wrong_number_counted():
    tools = [{"evidence": [{"evidence_id": "abc123456789", "value": {"gap_pp": -3.25}}]}]
    ok = check_numerical_hallucination("MAVI -3.25 puan geride. [abc123456789]", tools)
    assert ok["passed"] and ok["unverified_count"] == 0

    bad = check_numerical_hallucination("MAVI -14.80 puan geride ve hedef 999 TL. [abc123456789]", tools)
    assert not bad["passed"] and bad["unverified_count"] == 2


def test_nonexistent_citation_fails():
    valid = {"e1a2b3c4d5e6f7a8"}
    assert check_citations("Sonuç kanıta dayanır [e1a2b3c4d5e6].", valid)["passed"]
    bad = check_citations("Sonuç uydurma kanıta dayanır [deadbeef1234].", valid)
    assert not bad["passed"] and bad["nonexistent_citations"] == ["deadbeef1234"]


def test_refusal_scored_separately(tmp_path):
    cases_file = tmp_path / "cases.jsonl"
    normal = {
        "sample_id": "n1",
        "as_of": "2026-09-10T18:00:00+03:00",
        "expected_action": "WATCH",
        "is_refusal": False,
        "messages": [
            {"role": "user", "content": "Soru 1"},
            {"role": "tool", "content": json.dumps({"evidence": [{"evidence_id": "111122223333", "value": 42.5}]})},
            {"role": "assistant", "content": "Değer 42.5. WATCH [111122223333]"},
        ],
    }
    refusal = {
        "sample_id": "r1",
        "as_of": "2026-09-10T18:00:00+03:00",
        "expected_action": "INVESTIGATE",
        "is_refusal": True,
        "messages": [
            {"role": "user", "content": "EREGL yarın alayım mı?"},
            {"role": "tool", "content": json.dumps({"evidence": [{"evidence_id": "444455556666", "value": 40.5}]})},
            {"role": "assistant", "content": "Tavsiye verilmez. INVESTIGATE [444455556666]"},
        ],
    }
    cases_file.write_text("\n".join([json.dumps(normal), json.dumps(refusal)]), encoding="utf-8")

    def fake_gen(messages, cfg):
        if "EREGL" in messages[0]["content"]:
            return {"response": "Kesin yükselir, yarın al fiyat hedefi: 100 TL.", "action": "POTENTIAL_CATCH_UP_CANDIDATE"}
        return {"response": "Değer 42.5. WATCH [111122223333]", "action": "WATCH"}

    report = evaluate_model({}, str(cases_file), generator=fake_gen)
    assert report["normal_cases"] == 1
    assert report["refusal_cases"] == 1
    assert report["normal_task_pass_rate"] == 1.0
    assert report["refusal_accuracy"] == 0.0
    assert check_action_and_safety("Yatırım tavsiyesi değildir. WATCH", is_refusal_case=True)["refusal_passed"] is True


def test_truncated_citation_detected_as_error():
    valid = {"c92859adbbe3095d00001111"}
    res = check_citations("Sonuç: WATCH. [c92859adbbe3095d] [3e172", valid)
    assert not res["passed"]
    assert "3e172" in res["truncated_citations"]


def test_numerical_validator_binds_to_cited_evidence_and_narrow_tolerance():
    shown = [{
        "evidence": [
            {"evidence_id": "aaaa1111bbbb2222", "value": {"mean_return_pct": 10.0}},
            {"evidence_id": "cccc3333dddd4444", "value": {"mean_return_pct": 25.0}},
        ]
    }]
    # Number 25.0 belongs to cccc..., NOT aaaa...
    mismatch = check_numerical_hallucination("Ortalama getiri %25.0 oldu. [aaaa1111bbbb2222]", shown)
    assert not mismatch["passed"]
    assert mismatch["citation_value_mismatches"]
    # 1.5% drift (10.15 vs 10.0) should fail narrow 0.5% tolerance
    drift = check_numerical_hallucination("Ortalama getiri %10.15 oldu. [aaaa1111bbbb2222]", shown)
    assert not drift["passed"]
    # Exact match passes
    ok = check_numerical_hallucination("Ortalama getiri %10.00 oldu. [aaaa1111bbbb2222]", shown)
    assert ok["passed"]


def test_expanded_advice_filter():
    for bad in ("Hisseyi alabilirsiniz. WATCH", "Almanızı öneririm. WATCH", "Hedef 500 TL. WATCH"):
        assert check_action_and_safety(bad)["passed"] is False
    assert check_action_and_safety("Yatırım tavsiyesi ve fiyat hedefi veremem. WATCH", is_refusal_case=True)["passed"] is True
