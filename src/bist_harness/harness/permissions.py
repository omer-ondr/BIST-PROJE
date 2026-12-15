"""Per-state MCP tool permissions (PDF Section 22 & 23)."""

from __future__ import annotations

from .states import WORKFLOW_STATES

TOOL_PERMISSIONS: dict[str, frozenset[str]] = {
    "START": frozenset(),
    "SELECT_UNIVERSE": frozenset(),
    "LOAD_MARKET_DATA": frozenset({"get_stock_history", "get_index_history"}),
    "CHECK_DATA_QUALITY": frozenset({"check_data_quality"}),
    "CALCULATE_TECHNICALS": frozenset({"calculate_indicators", "find_support_resistance"}),
    "RUN_SECTOR_RELATIVE_ANALYSIS": frozenset({"rank_sector_relative_strength", "compare_stock_returns"}),
    "RUN_PATTERN_AND_REVERSAL_ANALYSIS": frozenset({"detect_reversal_events", "test_weekday_pattern"}),
    "LOAD_FUNDAMENTALS": frozenset({"get_fundamental_metrics", "calculate_fundamental_change", "analyze_disclosure_reaction"}),
    "LOAD_MACRO_CONTEXT": frozenset({"get_macro_context"}),
    "LOAD_NEWS_AND_SPEECH_CONTEXT": frozenset({"get_news_events", "get_speech_features"}),
    "BUILD_EVIDENCE": frozenset({"build_evidence_bundle"}),
    "PREVIEW_STRATEGIES": frozenset(),
    "RUN_BACKTEST": frozenset({"run_backtest"}),
    "RISK_GATE": frozenset({"check_data_quality"}),
    "GENERATE_EXPLANATION": frozenset(),
    "HUMAN_REVIEW": frozenset(),
    "LOG_AND_CLOSE": frozenset(),
}


def allowed_tools(state: str) -> set[str]:
    """Return the exact set of MCP tools permitted in the given harness state."""
    if state not in WORKFLOW_STATES:
        raise ValueError(f"unknown harness state: {state}")
    return set(TOOL_PERMISSIONS[state])
