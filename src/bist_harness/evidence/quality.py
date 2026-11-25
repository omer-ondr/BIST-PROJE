from ..schemas import EvidenceBundle, GateResult


def check_data_quality(bundle: EvidenceBundle) -> GateResult:
    ids = [e.evidence_id for e in bundle.observed]
    committed = set(bundle.committed_ids)
    flags = {flag for e in bundle.observed for flag in e.quality_flags}
    blocks = flags.intersection(CRITICAL)
    if len(ids) != len(set(ids)) or committed.difference(ids):
        blocks.add("INVALID_EVIDENCE_REFERENCE")
    if bundle.as_of is None:
        blocks.add("MISSING_CUTOFF")
    elif any(e.as_of > bundle.as_of for e in bundle.observed):
        blocks.add("FUTURE_DATA")
    for item in bundle.observed:
        if item.evidence_id in committed and (
            not item.source_ids or set(item.quality_flags).intersection(INELIGIBLE)
        ):
            blocks.add("INELIGIBLE_COMMITMENT")
    if blocks:
        status = "HARD_BLOCK"
    elif flags.intersection({"TOOL_ERROR", "TIME_UNKNOWN", "UNSUPPORTED_RESULT", "MISSING_SOURCE",
                             "INCOMPARABLE_OR_MISSING", "NOT_POINT_IN_TIME"}):
        status = "ANALYSIS_UNSAFE"
    elif not committed or "NO_AVAILABLE_RECORD" in flags:
        status = "INVESTIGATE"
    else:
        status = "PASS_WITH_WARNINGS" if flags else "PASS"
    return GateResult(status=status, hard_blocks=sorted(blocks), warnings=sorted(flags))


CRITICAL = {"WRONG_TICKER", "BROKEN_PRICE_HISTORY", "CRITICAL_PERIOD_MISMATCH",
            "LOOK_AHEAD", "FUTURE_DATA", "BACKTEST_LOOK_AHEAD"}
INELIGIBLE = CRITICAL | {"TOOL_ERROR", "TIME_UNKNOWN", "UNSUPPORTED_RESULT", "MISSING_SOURCE",
              "INCOMPARABLE_OR_MISSING", "NOT_POINT_IN_TIME", "NO_AVAILABLE_RECORD",
              "UNVERIFIED_COMMENTARY", "LOW_TRANSCRIPT_QUALITY"}
