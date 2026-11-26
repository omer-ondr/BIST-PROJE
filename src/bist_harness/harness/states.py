"""Explicit 17-state workflow for the BIST financial analytics harness (PDF Section 23)."""

from __future__ import annotations

WORKFLOW_STATES: tuple[str, ...] = (
    "START",
    "SELECT_UNIVERSE",
    "LOAD_MARKET_DATA",
    "CHECK_DATA_QUALITY",
    "CALCULATE_TECHNICALS",
    "RUN_SECTOR_RELATIVE_ANALYSIS",
    "RUN_PATTERN_AND_REVERSAL_ANALYSIS",
    "LOAD_FUNDAMENTALS",
    "LOAD_MACRO_CONTEXT",
    "LOAD_NEWS_AND_SPEECH_CONTEXT",
    "BUILD_EVIDENCE",
    "PREVIEW_STRATEGIES",
    "RUN_BACKTEST",
    "RISK_GATE",
    "GENERATE_EXPLANATION",
    "HUMAN_REVIEW",
    "LOG_AND_CLOSE",
)

MANDATORY_STATES: frozenset[str] = frozenset({
    "CHECK_DATA_QUALITY",
    "BUILD_EVIDENCE",
    "RUN_BACKTEST",
    "RISK_GATE",
    "LOG_AND_CLOSE",
})


class StateMachineError(RuntimeError):
    """Raised when an invalid or out-of-order state transition is attempted."""


class HarnessStateTracker:
    """Enforces sequential state progression without skipping mandatory quality or backtest states."""

    def __init__(self) -> None:
        self.index = 0
        self.visited: list[str] = [WORKFLOW_STATES[0]]

    @property
    def current(self) -> str:
        return WORKFLOW_STATES[self.index]

    def advance(self, target_state: str) -> str:
        if target_state not in WORKFLOW_STATES:
            raise StateMachineError(f"unknown harness state: {target_state}")
        expected_next = self.index + 1
        if expected_next >= len(WORKFLOW_STATES):
            raise StateMachineError("workflow already closed")
        expected_state = WORKFLOW_STATES[expected_next]
        if target_state != expected_state:
            raise StateMachineError(
                f"invalid state transition {self.current} -> {target_state}; expected {expected_state}"
            )
        self.index = expected_next
        self.visited.append(target_state)
        return target_state

    def verify_completed(self) -> None:
        missing = sorted(MANDATORY_STATES - set(self.visited))
        if missing:
            raise StateMachineError(f"mandatory states skipped: {missing}")
