"""Financial Orchestrator Agent executing the 17-state harness over MCP tools."""

from __future__ import annotations

import csv
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from ..data.alignment import IST
from ..mcp.client import MCPClient
from ..schemas import AnalysisRequest, AnalysisResult, EvidenceBundle, GateResult, ToolResult
from .agents import choose_analytical_action, format_grounded_explanation
from .memory import DEFAULT_MEMORY_DB, EpisodicMemory, ProceduralMemory, TemporalMemory
from .permissions import allowed_tools
from .states import HarnessStateTracker

ExplainerFn = Callable[[AnalysisRequest, str, GateResult, EvidenceBundle, dict[str, ToolResult]], str]


def _default_universe() -> list[str]:
    path = Path("configs/universe.csv")
    if not path.is_file():
        return ["ASELS.IS", "TUPRS.IS", "BIMAS.IS"]
    with path.open(encoding="utf-8") as stream:
        return [r["yahoo_symbol"] for r in csv.DictReader(stream) if r.get("yahoo_symbol")]


def _normalize(ticker: str) -> str:
    clean = ticker.strip().upper()
    return clean if clean.endswith(".IS") else f"{clean}.IS"


def _sector_for(ticker: str) -> tuple[str, list[str]]:
    path = Path("configs/universe.csv")
    sym = _normalize(ticker)
    if not path.is_file():
        return "retail", [sym]
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    sector_map = {r["yahoo_symbol"]: r["sector"] for r in rows}
    sec = sector_map.get(sym, "")
    peers = [r["yahoo_symbol"] for r in rows if r["sector"] == sec] if sec else [sym]
    return sec or "custom", peers or [sym]


def run_analysis(
    request: AnalysisRequest,
    *,
    client: MCPClient | None = None,
    db_path: Path = DEFAULT_MEMORY_DB,
    explainer: ExplainerFn | None = None,
    start_date: str = "2024-01-01",
    skip_backtest: bool = False,
) -> AnalysisResult:
    """Execute the full 17-state workflow with tool permission and quality-gate enforcement."""
    owns_client = client is None
    mcp = client or MCPClient()
    tracker = HarnessStateTracker()
    temporal = TemporalMemory()
    procedural = ProceduralMemory(request.config_hash)
    tool_calls: list[dict[str, Any]] = []
    collected: list[ToolResult] = []
    by_tool: dict[str, ToolResult] = {}

    as_of_day = request.as_of.astimezone(IST).date().isoformat()
    end_excl = (date.fromisoformat(as_of_day) + timedelta(days=1)).isoformat()
    tickers = [_normalize(t) for t in request.tickers] or _default_universe()[:3]
    primary = tickers[0]

    def invoke(name: str, arguments: dict[str, Any]) -> ToolResult:
        res = mcp.call(name, arguments, allowed=allowed_tools(tracker.current))
        tool_calls.append({"state": tracker.current, "tool": name, "arguments": arguments, "status": res.status})
        collected.append(res)
        by_tool[name] = res
        temporal.record(f"{tracker.current}:{name}", {"source_ids": res.source_ids, "warnings": res.warnings})
        return res

    try:
        # 1 -> 2: SELECT_UNIVERSE
        tracker.advance("SELECT_UNIVERSE")
        sector_name, sector_peers = _sector_for(primary)
        sector_members = tickers if len(tickers) >= 2 else sector_peers

        # 3: LOAD_MARKET_DATA
        tracker.advance("LOAD_MARKET_DATA")
        for sym in sector_members[:5]:
            invoke("get_stock_history", {"ticker": sym, "start": start_date, "end": end_excl})
        invoke("get_index_history", {"index": "XU100.IS", "start": start_date, "end": end_excl})

        # 4: CHECK_DATA_QUALITY (pre-check bundle of raw market loads)
        tracker.advance("CHECK_DATA_QUALITY")
        from ..evidence.builder import build_evidence_bundle as _local_bundle

        pre_bundle = _local_bundle(collected, request)
        invoke("check_data_quality", {"analysis_bundle": pre_bundle.model_dump(mode="json")})

        # 5: CALCULATE_TECHNICALS
        tracker.advance("CALCULATE_TECHNICALS")
        invoke("calculate_indicators", {"ticker": primary, "start": start_date, "as_of": as_of_day})
        invoke("find_support_resistance", {"ticker": primary, "start": start_date, "as_of": as_of_day})

        # 6: RUN_SECTOR_RELATIVE_ANALYSIS
        tracker.advance("RUN_SECTOR_RELATIVE_ANALYSIS")
        if len(sector_members) >= 2:
            invoke(
                "rank_sector_relative_strength",
                {
                    "sector": sector_name,
                    "as_of": as_of_day,
                    "horizon": 20,
                    "members": sector_members,
                    "median_basis": "inclusive",
                    "start": start_date,
                },
            )

        # 7: RUN_PATTERN_AND_REVERSAL_ANALYSIS
        tracker.advance("RUN_PATTERN_AND_REVERSAL_ANALYSIS")
        invoke("detect_reversal_events", {"ticker": primary, "start": start_date, "as_of": as_of_day})
        if "calendar" in request.scenario.lower() or "weekday" in request.scenario.lower():
            invoke(
                "test_weekday_pattern",
                {"ticker": primary, "pattern": "mon_tue_wed_down_thu_fri_up", "start": start_date, "as_of": as_of_day},
            )

        # 8: LOAD_FUNDAMENTALS
        tracker.advance("LOAD_FUNDAMENTALS")
        fund_res = invoke("get_fundamental_metrics", {"ticker": primary, "start": start_date, "end": as_of_day, "as_of": as_of_day})
        if isinstance(fund_res.payload, list) and len({r.get("period") for r in fund_res.payload if isinstance(r, dict)}) >= 2:
            periods = sorted({r["period"] for r in fund_res.payload if isinstance(r, dict)})[-2:]
            invoke("calculate_fundamental_change", {"ticker": primary, "periods": periods, "as_of": as_of_day, "start": start_date})

        # 9: LOAD_MACRO_CONTEXT
        tracker.advance("LOAD_MACRO_CONTEXT")
        invoke(
            "get_macro_context",
            {
                "series_ids": ["USD_TRY_BUY", "CBRT_POLICY_RATE", "TR_CPI_YOY"],
                "start": start_date,
                "end": as_of_day,
                "as_of": as_of_day,
                "ticker": primary,
            },
        )

        # 10: LOAD_NEWS_AND_SPEECH_CONTEXT
        tracker.advance("LOAD_NEWS_AND_SPEECH_CONTEXT")
        invoke("get_news_events", {"topic": primary, "as_of": as_of_day})

        # 11: BUILD_EVIDENCE
        tracker.advance("BUILD_EVIDENCE")
        bundle_res = invoke(
            "build_evidence_bundle",
            {
                "analysis_id": request.analysis_id,
                "results": [r.model_dump(mode="json") for r in collected],
                "request": request.model_dump(mode="json"),
            },
        )
        bundle = EvidenceBundle.model_validate(bundle_res.payload)

        # 12: PREVIEW_STRATEGIES
        tracker.advance("PREVIEW_STRATEGIES")
        variant = "S-B" if len(sector_members) >= 2 else "S-A"

        # 13: RUN_BACKTEST
        if skip_backtest:
            tracker.advance("RISK_GATE")  # intentionally raises StateMachineError
        tracker.advance("RUN_BACKTEST")
        bt_res = invoke(
            "run_backtest",
            {"strategy_spec": {"variant": variant, "cost_bps": 10}, "universe": sector_members, "start": start_date, "end": as_of_day},
        )

        # 14: RISK_GATE
        tracker.advance("RISK_GATE")
        gate_res = invoke("check_data_quality", {"analysis_bundle": bundle.model_dump(mode="json")})
        gate = GateResult.model_validate(gate_res.payload)

        # 15: GENERATE_EXPLANATION
        tracker.advance("GENERATE_EXPLANATION")
        action = choose_analytical_action(request, gate, bundle, by_tool)
        if gate.status == "HARD_BLOCK":
            action = "ANALYSIS_UNSAFE"
        summary, limitations = format_grounded_explanation(request, action, gate, bundle, by_tool)
        if explainer is not None and gate.status != "HARD_BLOCK":
            summary = explainer(request, action, gate, bundle, by_tool)

        result = AnalysisResult(
            action=action,
            summary=summary,
            evidence_ids=list(bundle.committed_ids),
            limitations=limitations,
            gate_status=gate.status,
        )

        # 16: HUMAN_REVIEW (ready for optional human decision)
        tracker.advance("HUMAN_REVIEW")

        # 17: LOG_AND_CLOSE
        tracker.advance("LOG_AND_CLOSE")
        tracker.verify_completed()
        EpisodicMemory(db_path).save_episode(
            analysis_id=request.analysis_id,
            as_of=request.as_of.isoformat(),
            request_json=request.model_dump_json(),
            tool_calls_json=json.dumps(tool_calls, ensure_ascii=False),
            evidence_json=bundle.model_dump_json(),
            backtest_json=bt_res.model_dump_json(),
            gate_json=gate.model_dump_json(),
            result_json=result.model_dump_json(),
            temporal_json=json.dumps(temporal.to_dict(), ensure_ascii=False),
            procedural_json=json.dumps(procedural.to_dict(), ensure_ascii=False),
        )
        return result
    finally:
        if owns_client:
            mcp.close()


def run_orchestrated_tool_plan(
    request: AnalysisRequest,
    planned_tool_calls: list[dict[str, Any]],
    *,
    client: MCPClient | None = None,
    db_path: Path = DEFAULT_MEMORY_DB,
    explainer: ExplainerFn | None = None,
    start_date: str = "2024-01-01",
    unsupported_reason: str | None = None,
) -> dict[str, Any]:
    """Execute a model-planned list of tool calls strictly through the 17-state harness, permissions, and episodic memory."""
    owns_client = client is None
    mcp = client or MCPClient()
    tracker = HarnessStateTracker()
    temporal = TemporalMemory()
    procedural = ProceduralMemory(request.config_hash)

    tool_calls_log: list[dict[str, Any]] = []
    tool_outputs_log: list[dict[str, Any]] = []
    rejected_tool_calls: list[dict[str, Any]] = []
    market_results: list[ToolResult] = []
    analytical_results: list[ToolResult] = []
    by_tool: dict[str, ToolResult] = {}
    bt_res: ToolResult | None = None

    as_of_day = request.as_of.astimezone(IST).date().isoformat()
    end_excl = (date.fromisoformat(as_of_day) + timedelta(days=1)).isoformat()
    tickers = [_normalize(t) for t in request.tickers] if request.tickers else []

    def invoke(name: str, arguments: dict[str, Any], *, record_analytical: bool = True) -> ToolResult:
        t0 = datetime.now(timezone.utc).isoformat()
        res = mcp.call(name, arguments, allowed=allowed_tools(tracker.current))
        t1 = datetime.now(timezone.utc).isoformat()
        dr = {
            "start": str(arguments.get("start", start_date)),
            "end": str(arguments.get("end", as_of_day)),
            "as_of": str(arguments.get("as_of", as_of_day)),
        }
        tool_calls_log.append({
            "state": tracker.current,
            "tool_name": name,
            "parameters": res.arguments,
            "date_range": dr,
            "called_at": t0,
            "completed_at": t1,
            "status": res.status,
        })
        tool_outputs_log.append({
            "state": tracker.current,
            "tool_name": name,
            "status": res.status,
            "source_ids": res.source_ids,
            "warnings": res.warnings,
            "as_of": as_of_day,
            "output": res.payload,
        })
        by_tool[name] = res
        temporal.record(f"{tracker.current}:{name}", {"source_ids": res.source_ids, "warnings": res.warnings})
        if record_analytical:
            analytical_results.append(res)
        return res

    # Normalize and partition planned calls by which state permits them
    remaining_plan: list[dict[str, Any]] = [
        {"name": str(tc.get("name", "")).strip(), "arguments": dict(tc.get("arguments") or {})}
        for tc in planned_tool_calls
        if isinstance(tc, dict) and tc.get("name")
    ]
    dispatched_indices: set[int] = set()

    def dispatch_for_current_state(*, record_analytical: bool = True) -> list[ToolResult]:
        permitted = allowed_tools(tracker.current)
        ran: list[ToolResult] = []
        for idx, tc in enumerate(remaining_plan):
            if idx in dispatched_indices:
                continue
            if tc["name"] in permitted:
                dispatched_indices.add(idx)
                ran.append(invoke(tc["name"], tc["arguments"], record_analytical=record_analytical))
        return ran

    try:
        # 2: SELECT_UNIVERSE
        tracker.advance("SELECT_UNIVERSE")

        # 3: LOAD_MARKET_DATA
        tracker.advance("LOAD_MARKET_DATA")
        ran_market = dispatch_for_current_state(record_analytical=True)
        market_results.extend(ran_market)
        if not ran_market and tickers and not unsupported_reason:
            for sym in tickers[:5]:
                res = invoke("get_stock_history", {"ticker": sym, "start": start_date, "end": end_excl}, record_analytical=False)
                market_results.append(res)

        # 4: CHECK_DATA_QUALITY
        tracker.advance("CHECK_DATA_QUALITY")
        from ..evidence.builder import build_evidence_bundle as _local_bundle

        if market_results:
            pre_bundle = _local_bundle(market_results, request)
            invoke("check_data_quality", {"analysis_bundle": pre_bundle.model_dump(mode="json")}, record_analytical=False)

        # 5..10: Analytical states — execute ONLY tools permitted in each state
        for state_name in (
            "CALCULATE_TECHNICALS",
            "RUN_SECTOR_RELATIVE_ANALYSIS",
            "RUN_PATTERN_AND_REVERSAL_ANALYSIS",
            "LOAD_FUNDAMENTALS",
            "LOAD_MACRO_CONTEXT",
            "LOAD_NEWS_AND_SPEECH_CONTEXT",
        ):
            tracker.advance(state_name)
            if not unsupported_reason:
                dispatch_for_current_state(record_analytical=True)

        # 11: BUILD_EVIDENCE
        tracker.advance("BUILD_EVIDENCE")
        bundle_inputs = analytical_results if analytical_results else market_results
        bundle_res = invoke(
            "build_evidence_bundle",
            {
                "analysis_id": request.analysis_id,
                "results": [r.model_dump(mode="json") for r in bundle_inputs],
                "request": request.model_dump(mode="json"),
            },
            record_analytical=False,
        )
        bundle = EvidenceBundle.model_validate(bundle_res.payload)

        # 12: PREVIEW_STRATEGIES
        tracker.advance("PREVIEW_STRATEGIES")

        # 13: RUN_BACKTEST
        tracker.advance("RUN_BACKTEST")
        if not unsupported_reason:
            ran_bt = dispatch_for_current_state(record_analytical=True)
            if ran_bt:
                bt_res = ran_bt[-1]
                # Incorporate backtest evidence into bundle deterministically if model requested backtest
                bundle = _local_bundle(analytical_results, request)

        # Record any planned tool calls that were never permitted in any state
        for idx, tc in enumerate(remaining_plan):
            if idx not in dispatched_indices:
                rejected_tool_calls.append({
                    "tool_name": tc["name"],
                    "arguments": tc["arguments"],
                    "reason": "TOOL_NOT_PERMITTED_OR_UNKNOWN",
                })

        # 14: RISK_GATE
        tracker.advance("RISK_GATE")
        gate_res = invoke("check_data_quality", {"analysis_bundle": bundle.model_dump(mode="json")}, record_analytical=False)
        gate = GateResult.model_validate(gate_res.payload)

        # 15: GENERATE_EXPLANATION
        tracker.advance("GENERATE_EXPLANATION")
        action = choose_analytical_action(request, gate, bundle, by_tool)
        if unsupported_reason:
            action = "INVESTIGATE"
        elif gate.status == "HARD_BLOCK":
            action = "ANALYSIS_UNSAFE"

        summary, limitations = format_grounded_explanation(request, action, gate, bundle, by_tool)
        if explainer is not None and gate.status != "HARD_BLOCK":
            summary = explainer(request, action, gate, bundle, by_tool)

        result = AnalysisResult(
            action=action,
            summary=summary,
            evidence_ids=list(bundle.committed_ids),
            limitations=limitations,
            gate_status=gate.status,
        )

        # 16: HUMAN_REVIEW
        tracker.advance("HUMAN_REVIEW")

        # 17: LOG_AND_CLOSE
        tracker.advance("LOG_AND_CLOSE")
        tracker.verify_completed()
        EpisodicMemory(db_path).save_episode(
            analysis_id=request.analysis_id,
            as_of=request.as_of.isoformat(),
            request_json=request.model_dump_json(),
            tool_calls_json=json.dumps(tool_calls_log, ensure_ascii=False),
            evidence_json=bundle.model_dump_json(),
            backtest_json=bt_res.model_dump_json() if bt_res is not None else json.dumps({"skipped": True}),
            gate_json=gate.model_dump_json(),
            result_json=result.model_dump_json(),
            temporal_json=json.dumps(temporal.to_dict(), ensure_ascii=False),
            procedural_json=json.dumps(procedural.to_dict(), ensure_ascii=False),
        )
        return {
            "analysis_id": request.analysis_id,
            "result": result,
            "bundle": bundle,
            "gate": gate,
            "states_visited": list(tracker.visited),
            "tool_calls_log": tool_calls_log,
            "tool_outputs_log": tool_outputs_log,
            "rejected_tool_calls": rejected_tool_calls,
            "analytical_results": analytical_results,
            "episodic_db_path": str(db_path),
        }
    finally:
        if owns_client:
            mcp.close()
