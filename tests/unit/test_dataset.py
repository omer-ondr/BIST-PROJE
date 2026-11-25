import pytest

from bist_harness.llm.split import partition


def row(day, family, end=None):
    return dict(case_id=day, family_id=family, as_of=day, label_end=end or day)


def test_case_family_disjoint():
    with pytest.raises(ValueError, match="family_id"):
        partition([row("2025-12-29", "same"), row("2026-02-02", "same")])


def test_label_window_purged():
    kept, purged = partition([row("2025-12-29", "a", "2026-01-05"),
                              row("2026-07-03", "b")])
    assert len(purged) == 1 and not kept["train"] and len(kept["test"]) == 1


def test_review_export_and_locked_rebuild(tmp_path):
    import json
    from bist_harness.context.news import get_news_events
    from bist_harness.data.alignment import instant
    from bist_harness.evidence.builder import build_evidence_bundle
    from bist_harness.llm.dataset import build_sft_dataset
    from bist_harness.llm.review import review_sheet
    from bist_harness.schemas import AnalysisRequest

    cases, bundles = {}, []
    for day in ("2025-07-29", "2026-01-05", "2026-07-03"):
        result = get_news_events("absent", day)
        req = AnalysisRequest(analysis_id=day, tickers=[], as_of=instant(day),
                              scenario="test", config_hash="v1")
        bundles.append(build_evidence_bundle([result], req))
        cases[day] = dict(case_id=day, family_id=day, label_end=day, question=day,
                          tool=result.tool_name, args=result.arguments)
    config = dict(cases=cases, output=tmp_path / "pilot")
    paths = build_sft_dataset(bundles, config)
    assert json.loads(open(paths["test"], encoding="utf-8").read())["expected_action"] == "INVESTIGATE"
    sheet = review_sheet(config["output"])
    sheet.write_text("review-in-progress", encoding="utf-8")
    assert build_sft_dataset(bundles, config) == paths
    assert review_sheet(config["output"]).read_text(encoding="utf-8") == "review-in-progress"
    with pytest.raises(ValueError, match="locked test"):
        build_sft_dataset(bundles, dict(config, test_sha256="different"))
