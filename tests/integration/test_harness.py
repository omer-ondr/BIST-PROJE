import time

import pytest

from bist_harness.data.alignment import instant
from bist_harness.harness import allowed_tools, run_analysis
from bist_harness.harness.states import StateMachineError
from bist_harness.mcp import MCPClient, StdioMCPTransport, call_tool, list_tools
from bist_harness.schemas import AnalysisRequest, ToolResult


def _req(analysis_id: str = "harness-test-1", ticker: str = "ASELS.IS", as_of: str = "2026-09-10T20:59:59Z", scenario: str = "technical_reversal") -> AnalysisRequest:
    return AnalysisRequest(
        analysis_id=analysis_id,
        tickers=[ticker],
        as_of=as_of,
        scenario=scenario,
        config_hash="test-cfg-v1",
    )


def test_17_mcp_tools_registered():
    names = {t["name"] for t in list_tools()}
    expected = {
        "get_stock_history", "get_index_history", "calculate_indicators",
        "detect_reversal_events", "find_support_resistance", "rank_sector_relative_strength",
        "test_weekday_pattern", "get_fundamental_metrics", "calculate_fundamental_change",
        "get_macro_context", "get_news_events", "get_speech_features",
        "run_backtest", "check_data_quality", "build_evidence_bundle",
        "compare_stock_returns", "analyze_disclosure_reaction",
    }
    assert names == expected


def test_forbidden_tool_denied():
    client = MCPClient()
    with pytest.raises(PermissionError, match="not permitted"):
        client.call("run_backtest", {}, allowed=allowed_tools("LOAD_MACRO_CONTEXT"))


def test_backtest_cannot_skip(tmp_path):
    with pytest.raises(StateMachineError, match="expected RUN_BACKTEST"):
        run_analysis(_req(), db_path=tmp_path / "mem.sqlite", skip_backtest=True)


def test_hard_block_prevents_candidate(tmp_path):
    class PoisonedTransport:
        def list_tools(self):
            return list_tools()

        def call_tool(self, name, arguments, timeout=60.0):
            if name == "get_macro_context":
                # Inject a future-dated observation after request.as_of -> triggers HARD_BLOCK
                return ToolResult(
                    tool_name=name,
                    arguments=arguments,
                    payload=[{"entity": "MACRO", "metric": "USD_TRY_BUY", "value": 99.0, "unit": "TRY/USD",
                              "published_at": "2026-12-01T15:30:00+03:00",
                              "available_at": "2026-12-01T15:30:00+03:00",
                              "source_url": "https://www.tcmb.gov.tr/kurlar/future.xml"}],
                    source_ids=["https://www.tcmb.gov.tr/kurlar/future.xml"],
                    warnings=[],
                    status="SUCCESS",
                )
            return call_tool(name, arguments)

        def close(self):
            return None

    res = run_analysis(_req(analysis_id="hard-block-case"), client=MCPClient(PoisonedTransport()), db_path=tmp_path / "mem.sqlite")
    assert res.gate_status == "HARD_BLOCK"
    assert res.action == "ANALYSIS_UNSAFE"


def test_invalid_tool_args_rejected():
    res = call_tool("rank_sector_relative_strength", {"invalid_arg": 123})
    assert res.status == "ERROR"
    assert "INVALID_TOOL_CALL_OR_EXECUTION_ERROR" in res.warnings


def test_timeout_bounded():
    class SlowTransport:
        def list_tools(self):
            return []

        def call_tool(self, name, arguments, timeout=60.0):
            if timeout <= 0.1:
                raise TimeoutError(f"exceeded {timeout}s")
            time.sleep(0.2)
            return call_tool(name, arguments)

        def close(self):
            return None

    client = MCPClient(SlowTransport(), timeout_seconds=0.05, max_retries=0)
    with pytest.raises(TimeoutError):
        client.call("get_macro_context", {"series_ids": ["USD_TRY_BUY"], "start": "2025-07-01", "end": "2025-07-31", "as_of": "2025-07-31"})


def test_stdio_mcp_smoke():
    transport = StdioMCPTransport()
    try:
        tools = transport.list_tools()
        assert len(tools) == 17
        res = transport.call_tool(
            "get_macro_context",
            {"series_ids": ["CBRT_POLICY_RATE"], "start": "2025-07-24", "end": "2025-07-29", "as_of": "2025-07-29"},
            timeout=15.0,
        )
        assert res.status == "SUCCESS"
        assert any(r["value"] == 43 for r in res.payload)
    finally:
        transport.close()
