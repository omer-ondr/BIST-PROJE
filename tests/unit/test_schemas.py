from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from bist_harness.schemas import AnalysisRequest, AnalysisResult, SourceRecord


def test_naive_timestamp_rejected():
    with pytest.raises(ValidationError, match="timezone"):
        AnalysisRequest(
            analysis_id="case-1", tickers=["ASELS.IS"],
            as_of="2026-01-01T12:00:00", scenario="sector", config_hash="abc",
        )


def test_aware_timestamp_normalized_to_utc():
    request = AnalysisRequest(
        analysis_id="case-1", tickers=["ASELS.IS"],
        as_of="2026-01-01T15:00:00+03:00", scenario="sector", config_hash="abc",
    )
    assert request.as_of == datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    assert request.as_of.utcoffset().total_seconds() == 0


@pytest.mark.parametrize("action", ["BUY", "SELL", "EXECUTE_ORDER", "invented"])
def test_invalid_action_rejected(action):
    with pytest.raises(ValidationError):
        AnalysisResult(action=action, summary="Example", evidence_ids=[],
                       limitations=[], gate_status="PASS")


def test_valid_result_json_round_trip():
    result = AnalysisResult(action="INVESTIGATE", summary="Missing evidence",
                            evidence_ids=[], limitations=["No data"],
                            gate_status="INVESTIGATE")
    assert AnalysisResult.model_validate_json(result.model_dump_json()) == result


def test_source_rejects_naive_publication_timestamp():
    with pytest.raises(ValidationError, match="timezone"):
        SourceRecord(source_id="s1", url="https://example.org/report",
                     retrieved_at="2026-01-02T00:00:00Z",
                     published_at="2026-01-01T12:00:00",
                     available_at="2026-01-01T12:00:00Z",
                     content_hash="abc", license_note="Fixture")


def test_unknown_field_rejected():
    with pytest.raises(ValidationError, match="extra"):
        AnalysisResult(action="WATCH", summary="Example", evidence_ids=[],
                       limitations=[], gate_status="PASS", place_order=True)
