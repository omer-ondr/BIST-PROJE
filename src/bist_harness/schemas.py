"""Shared JSON contracts. Domain quality gates are implemented separately."""

from datetime import datetime, timezone
from typing import Annotated, Literal

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, JsonValue


def _as_utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc)


UTCTimestamp = Annotated[AwareDatetime, AfterValidator(_as_utc)]
Action = Literal[
    "HOLD", "WATCH", "INVESTIGATE", "POTENTIAL_CATCH_UP_CANDIDATE",
    "TECHNICAL_REVERSAL_CANDIDATE", "FUNDAMENTAL_IMPROVEMENT_CANDIDATE",
    "REJECT_SIGNAL", "ANALYSIS_UNSAFE",
]
GateStatus = Literal[
    "PASS", "PASS_WITH_WARNINGS", "INVESTIGATE", "ANALYSIS_UNSAFE", "HARD_BLOCK",
]


class Contract(BaseModel):
    """Reject misspelled/unrecognized fields and validate subsequent assignment."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, allow_inf_nan=False)


class SourceRecord(Contract):
    source_id: str
    url: str
    retrieved_at: UTCTimestamp
    published_at: UTCTimestamp
    available_at: UTCTimestamp
    content_hash: str
    license_note: str


class AnalysisRequest(Contract):
    analysis_id: str
    tickers: list[str]
    as_of: UTCTimestamp
    scenario: str
    config_hash: str


class EvidenceItem(Contract):
    evidence_id: str
    kind: str
    value: JsonValue
    unit: str
    as_of: UTCTimestamp
    source_ids: list[str]
    tool_run_id: str
    quality_flags: list[str]


class EvidenceBundle(Contract):
    analysis_id: str
    as_of: UTCTimestamp | None = None
    observed: list[EvidenceItem]
    committed_ids: list[str]
    data_version: str


class ToolResult(Contract):
    tool_name: str
    arguments: dict[str, JsonValue]
    payload: JsonValue
    source_ids: list[str]
    warnings: list[str]
    status: Literal["SUCCESS", "ERROR"]


class GateResult(Contract):
    status: GateStatus
    hard_blocks: list[str]
    warnings: list[str]


class BacktestResult(Contract):
    metrics: dict[str, float | None]
    events: list[dict[str, JsonValue]]
    positions: list[dict[str, JsonValue]]
    cost_config: dict[str, JsonValue]
    period: tuple[UTCTimestamp, UTCTimestamp]
    benchmark_ids: list[str]


class AnalysisResult(Contract):
    action: Action
    summary: str
    evidence_ids: list[str]
    limitations: list[str]
    gate_status: GateStatus
