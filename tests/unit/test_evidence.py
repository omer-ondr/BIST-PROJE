from bist_harness.evidence.builder import build_evidence_bundle
from bist_harness.evidence.quality import check_data_quality
from bist_harness.schemas import AnalysisRequest, ToolResult


def bundle(day="2025-07-28", warnings=()):
    request = AnalysisRequest(analysis_id="case", tickers=[], as_of="2025-07-29T20:59:59Z",
                              scenario="fx", config_hash="v1")
    row = dict(value=40, unit="TRY/USD", available_at=day, source_url="url")
    result = ToolResult(tool_name="get_fx_bulletin", arguments={}, payload=[row],
                        source_ids=["url"], warnings=list(warnings), status="SUCCESS")
    return build_evidence_bundle([result], request)


def test_committed_subset_observed():
    b = bundle()
    assert b.committed_ids == [b.observed[0].evidence_id]
    assert check_data_quality(b).status == "PASS"


def test_future_data_hard_block():
    b = bundle("2025-07-30")
    assert not b.committed_ids and check_data_quality(b).status == "HARD_BLOCK"


def test_missing_evidence_id_rejected():
    b = bundle()
    b.committed_ids.append("unknown")
    assert check_data_quality(b).status == "HARD_BLOCK"


def test_unsafe_and_soft_warning_distinguished():
    assert check_data_quality(bundle(warnings=["PILOT_COVERAGE"])).status == "PASS_WITH_WARNINGS"
    assert check_data_quality(bundle(warnings=["NOT_POINT_IN_TIME"])).status == "ANALYSIS_UNSAFE"
    assert check_data_quality(bundle(warnings=["LOOK_AHEAD"])).status == "HARD_BLOCK"
    assert check_data_quality(bundle(warnings=["NO_AVAILABLE_RECORD"])).status == "INVESTIGATE"
