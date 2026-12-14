"""Deterministic MCP server exposing the 17 financial tools over stdio JSON-RPC 2.0."""

from __future__ import annotations

import csv
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from ..analytics.calendar_patterns import test_weekday_pattern as _test_weekday_pattern
from ..analytics.indicators import indicator_frame
from ..analytics.reversals import (
    SUPPORTED_EVENT_TYPES,
    UnsupportedAnalysisError,
    analyze_conditional_events,
    bollinger_cases,
    detect_divergence_events,
    events_from_frame,
    summarize,
)
from ..analytics.relative import compare_period_returns, period_returns
from ..analytics.sector import rank_sector_relative_strength as _rank_sector
from ..analytics.support_resistance import level_events
from ..backtest.runner import run_backtest as _run_backtest
from ..context.news import get_news_events as _get_news_events
from ..context.speech import get_speech_features as _get_speech_features
from ..data.alignment import instant
from ..data.calendar import session_dates
from ..data.fundamentals import (
    calculate_fundamental_change as _calc_fund_change,
    get_fundamental_metrics as _get_fund_metrics,
)
from ..data.macro import analyze_fx_stock_relationship, get_macro_context as _get_macro_context
from ..data.manifest import load_snapshot
from ..data.market import get_index_history as _get_index_history, get_stock_history as _get_stock_history
from ..evidence.builder import build_evidence_bundle as _build_evidence_bundle
from ..evidence.quality import check_data_quality as _check_data_quality
from ..schemas import AnalysisRequest, EvidenceBundle, ToolResult

PROTOCOL_VERSION = "2024-11-05"


def _normalize_symbol(ticker: str) -> str:
    clean = ticker.strip().upper()
    return clean if clean.endswith(".IS") else f"{clean}.IS"


def _load_tradable_bars(ticker: str, start: str, as_of: str, warmup_days: int = 184):
    first, last = date.fromisoformat(start), date.fromisoformat(as_of)
    if first > last:
        raise ValueError("start must precede or equal as_of")
    warm = (first - timedelta(days=warmup_days)).isoformat()
    end = (last + timedelta(days=1)).isoformat()
    symbol = _normalize_symbol(ticker)
    source = _get_stock_history(symbol, warm, end)
    if source.status != "SUCCESS":
        raise ValueError(source.payload.get("error", "stock history error"))
    bars, manifest = load_snapshot(Path(source.payload["manifest"]))
    bars = bars[bars.tradable].copy().reset_index(drop=True)
    if bars.empty:
        raise ValueError("no tradable sessions")
    return bars, manifest, source, warm, end


def _members_for_sector(sector: str) -> list[str]:
    universe_path = Path("configs/universe.csv")
    if not universe_path.is_file():
        return []
    key = sector.strip().lower()
    with universe_path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return [r["yahoo_symbol"] for r in rows if key in r["sector"].lower()]


def _tool_calculate_indicators(ticker: str, start: str, as_of: str, config: dict | None = None) -> ToolResult:
    cfg = dict(config or {})
    bars, manifest, source, _, _ = _load_tradable_bars(ticker, start, as_of)
    f = indicator_frame(bars, cfg)
    window = f[f.session_date >= start].copy()
    latest = window.iloc[-1].to_dict() if not window.empty else {}
    clean_latest = {k: (None if k != "session_date" and str(v) == "nan" else v) for k, v in latest.items()}
    recent = json.loads(window.tail(10).to_json(orient="records"))
    payload = {
        "ticker": _normalize_symbol(ticker),
        "start": start,
        "as_of": as_of,
        "sessions": len(window),
        "latest": json.loads(json.dumps(clean_latest, default=str)),
        "recent_sessions": recent,
    }
    return ToolResult(
        tool_name="calculate_indicators",
        arguments={"ticker": _normalize_symbol(ticker), "start": start, "as_of": as_of, "config": cfg},
        payload=payload,
        source_ids=[manifest["sha256"]],
        warnings=list(source.warnings),
        status="SUCCESS",
    )


def _tool_detect_reversal_events(
    ticker: str,
    start: str,
    as_of: str,
    event_config: dict | None = None,
    event_type: str | None = None,
    conditions: list[Any] | None = None,
    horizons: list[int] | None = None,
    cluster_consecutive: bool = True,
    success_return_threshold: float = 0.0,
    divergence_config: dict | None = None,
    periods: list[Any] | None = None,
    end: str | None = None,
) -> ToolResult:
    event_end = str(end)[:10] if end else None  # last allowed event date (set by the harness); `end` is reused below
    cfg = dict(event_config or {})
    tolerance = float(cfg.get("tolerance", 0.01))
    effective_type = (event_type or cfg.get("event_type") or ("conditional_event" if (conditions or cfg.get("conditions")) else "bollinger_lower_touch")).strip().lower()
    effective_conditions = conditions if conditions is not None else cfg.get("conditions")
    effective_horizons = horizons if horizons is not None else cfg.get("horizons")
    effective_cluster = bool(cfg.get("cluster_consecutive", cluster_consecutive))
    effective_threshold = float(cfg.get("success_return_threshold", success_return_threshold))
    div_cfg = dict(cfg.get("divergence_config") or {})
    if divergence_config:
        div_cfg.update(divergence_config)

    args_record = {
        "ticker": _normalize_symbol(ticker),
        "start": start,
        "as_of": as_of,
        "event_type": effective_type,
        "conditions": effective_conditions,
        "horizons": effective_horizons,
        "cluster_consecutive": effective_cluster,
        "success_return_threshold": effective_threshold,
        "divergence_config": div_cfg,
        "periods": periods,
        "event_config": cfg,
    }
    if event_end:
        args_record["end"] = event_end

    if effective_type not in SUPPORTED_EVENT_TYPES:
        return ToolResult(
            tool_name="detect_reversal_events",
            arguments=args_record,
            payload={
                "supported": False,
                "ticker": _normalize_symbol(ticker),
                "start": start,
                "as_of": as_of,
                "error": f"Bu analiz türü desteklenmiyor: {effective_type}. Desteklenen türler: {sorted(SUPPORTED_EVENT_TYPES)}",
            },
            source_ids=[],
            warnings=["UNSUPPORTED_ANALYSIS"],
            status="ERROR",
        )

    bars, manifest, source, warm, end = _load_tradable_bars(ticker, start, as_of)
    calendar = {d: i for i, d in enumerate(session_dates(warm, end))}
    blocks = bars.session_date.map(calendar).diff().ne(1).cumsum()

    try:
        if effective_type == "indicator_divergence":
            f_full = indicator_frame(bars, cfg)
            div_horizons = [int(h) for h in (effective_horizons or div_cfg.get("horizons") or [20])]
            div_payload = detect_divergence_events(
                f_full,
                start,
                indicator=str(div_cfg.get("indicator", "rsi")),
                direction=str(div_cfg.get("direction", "bearish")),
                price_basis=str(div_cfg.get("price_basis", "close")),
                pivot_left=int(div_cfg.get("pivot_left", 5)),
                pivot_right=int(div_cfg.get("pivot_right", 5)),
                min_peak_separation=int(div_cfg.get("min_peak_separation", 5)),
                max_peak_separation=int(div_cfg.get("max_peak_separation", 60)),
                price_tolerance_pct=float(div_cfg.get("price_tolerance_pct", 0.0)),
                min_indicator_diff=float(div_cfg.get("min_indicator_diff", 2.0)),
                min_first_indicator=div_cfg.get("min_first_indicator", 50.0),
                horizons=div_horizons,
            )
            payload = {
                "supported": True,
                "ticker": _normalize_symbol(ticker),
                "start": start,
                "as_of": as_of,
                **div_payload,
            }
            return ToolResult(
                tool_name="detect_reversal_events",
                arguments=args_record,
                payload=payload,
                source_ids=[manifest["sha256"]],
                warnings=list(source.warnings),
                status="SUCCESS",
            )

        if effective_type == "conditional_event" or effective_conditions:
            f_full = indicator_frame(bars, cfg)
            observed_full = events_from_frame(f_full, tolerance)
            cond_horizons = [int(h) for h in (effective_horizons or [5, 10, 20])]
            cond_payload = analyze_conditional_events(
                f_full,
                observed_full,
                start,
                conditions=list(effective_conditions or ["bollinger_lower_touch"]),
                horizons=cond_horizons,
                cluster_consecutive=effective_cluster,
                success_return_threshold=effective_threshold,
                periods=periods,
                end=event_end,
            )
            payload = {
                "supported": True,
                "ticker": _normalize_symbol(ticker),
                "start": start,
                "as_of": as_of,
                **({"end": event_end} if event_end else {}),
                **cond_payload,
            }
            return ToolResult(
                tool_name="detect_reversal_events",
                arguments=args_record,
                payload=payload,
                source_ids=[manifest["sha256"]],
                warnings=list(source.warnings),
                status="SUCCESS",
            )

        events, cases = [], []
        for _, block in bars.groupby(blocks):
            f = indicator_frame(block, cfg)
            observed = events_from_frame(f, tolerance)
            events.extend(e for e in observed if e["event_date"] >= start)
            cases.extend(bollinger_cases(f, observed, start))
        f_full = indicator_frame(bars, cfg)
        observed_full = events_from_frame(f_full, tolerance)
        clustered_bb = analyze_conditional_events(
            f_full,
            observed_full,
            start,
            conditions=["bollinger_lower_touch"],
            horizons=[int(h) for h in (effective_horizons or [5, 10, 20])],
            cluster_consecutive=effective_cluster,
            success_return_threshold=effective_threshold,
            periods=periods,
        )
        counts: dict[str, int] = {}
        for ev in events:
            counts[ev["kind"]] = counts.get(ev["kind"], 0) + 1
        payload = {
            "supported": True,
            "ticker": _normalize_symbol(ticker),
            "start": start,
            "as_of": as_of,
            "analysis_type": effective_type,
            "total_events": len(events),
            "event_counts": counts,
            "bollinger_lower_summary": summarize(cases),
            "clustered_bollinger_summary": clustered_bb,
            "statistically_significant": clustered_bb["statistically_significant"],
            "recommended_action": clustered_bb["recommended_action"],
            "failure_examples": [c["date"] for c in cases if c["rose_within_5"] is False][:5],
            "recent_events": events[-15:],
        }
        return ToolResult(
            tool_name="detect_reversal_events",
            arguments=args_record,
            payload=payload,
            source_ids=[manifest["sha256"]],
            warnings=list(source.warnings),
            status="SUCCESS",
        )
    except UnsupportedAnalysisError as exc:
        return ToolResult(
            tool_name="detect_reversal_events",
            arguments=args_record,
            payload={
                "supported": False,
                "ticker": _normalize_symbol(ticker),
                "start": start,
                "as_of": as_of,
                "error": str(exc),
            },
            source_ids=[manifest["sha256"]],
            warnings=["UNSUPPORTED_ANALYSIS"],
            status="ERROR",
        )


def _tool_find_support_resistance(ticker: str, start: str, as_of: str, tolerance: float = 0.01) -> ToolResult:
    bars, manifest, source, _, _ = _load_tradable_bars(ticker, start, as_of)
    events = level_events(bars, tolerance)
    filtered = [e for e in events if e["known_at"] >= start]
    supports = sorted({round(e["price"], 2) for e in filtered if e["kind"].startswith("support")})
    resistances = sorted({round(e["price"], 2) for e in filtered if e["kind"].startswith("resistance")})
    payload = {
        "ticker": _normalize_symbol(ticker),
        "start": start,
        "as_of": as_of,
        "tolerance": tolerance,
        "support_levels": supports[-10:],
        "resistance_levels": resistances[-10:],
        "touch_events_count": sum(1 for e in filtered if e["kind"].endswith("_touch")),
        "recent_events": filtered[-15:],
    }
    return ToolResult(
        tool_name="find_support_resistance",
        arguments={"ticker": _normalize_symbol(ticker), "start": start, "as_of": as_of, "tolerance": tolerance},
        payload=payload,
        source_ids=[manifest["sha256"]],
        warnings=list(source.warnings),
        status="SUCCESS",
    )


def _tool_rank_sector_relative_strength(
    sector: str,
    as_of: str,
    horizon: int = 20,
    members: list[str] | None = None,
    median_basis: str = "inclusive",
    start: str = "2024-01-01",
) -> ToolResult:
    selected = [_normalize_symbol(m) for m in members] if members else _members_for_sector(sector)
    if not selected:
        raise ValueError(f"no universe members found for sector: {sector}")
    res = _rank_sector(sector, as_of, horizon, selected, median_basis)
    if start != "2024-01-01":
        from ..analytics.research import run_research
        res = run_research(
            "sector",
            dict(sector=sector, start=start, as_of=as_of, horizon=horizon, members=selected, median_basis=median_basis),
        ).model_copy(update={"tool_name": "rank_sector_relative_strength"})
    return res


def _tool_compare_stock_returns(
    tickers: list[str],
    start: str,
    as_of: str,
    frequency: str = "monthly",
) -> ToolResult:
    if not isinstance(tickers, list) or len(tickers) != 2:
        raise ValueError("tickers must contain exactly two symbols")
    frames = {}
    sources: list[str] = []
    warnings: list[str] = []
    for t in tickers:
        bars, manifest, source, _, _ = _load_tradable_bars(t, start, as_of, warmup_days=40)
        frames[_normalize_symbol(t)] = period_returns(bars.session_date, bars.adj_close, start, as_of, frequency)
        sources.append(manifest["sha256"])
        warnings.extend(source.warnings)
    payload = compare_period_returns(frames, start, as_of, frequency)
    return ToolResult(
        tool_name="compare_stock_returns",
        arguments={"tickers": [_normalize_symbol(t) for t in tickers], "start": start, "as_of": as_of, "frequency": frequency},
        payload=payload,
        source_ids=sources,
        warnings=sorted(set(warnings)),
        status="SUCCESS",
    )


_SECTOR_INDEX = {"TUPRS": "XKMYA.IS", "PETKM": "XKMYA.IS", "SASA": "XKMYA.IS", "GUBRF": "XKMYA.IS"}


def _tool_analyze_disclosure_reaction(
    ticker: str,
    start: str,
    as_of: str,
    horizons: list[int] | None = None,
) -> ToolResult:
    """Post-disclosure (KAP publication time) returns and abnormal returns vs XU100 and a sector benchmark."""
    from ..analytics.research import run_research

    entity = ticker.upper().removesuffix(".IS")
    symbol = f"{entity}.IS"
    hz = sorted({int(h) for h in (horizons or [1, 5, 20]) if int(h) > 0})
    sector_bench = _SECTOR_INDEX.get(entity, "PEER_BASKET")
    res = run_research("fundamental", dict(ticker=symbol, start=start, as_of=as_of, benchmark="XU100.IS",
                                           sector_benchmark=sector_bench, forward_sessions=hz))
    payload = res.payload if isinstance(res.payload, dict) else {}
    if res.status == "SUCCESS" and not payload.get("disclosures"):
        return ToolResult(tool_name="analyze_disclosure_reaction",
                          arguments={"ticker": entity, "start": start, "as_of": as_of, "horizons": hz},
                          payload={"ticker": entity, "disclosures": 0,
                                   "error": f"{entity} için {start}..{as_of} aralığında sistemde point-in-time finansal tablo kaydı yok."},
                          source_ids=res.source_ids, warnings=list(res.warnings) + ["NO_AVAILABLE_RECORD"], status="ERROR")
    if res.status == "SUCCESS":
        payload = dict(payload, ticker=entity, benchmarks=["XU100.IS", sector_bench],
                       method={
                           "event_day": "KAP yayın zamanından sonraki ilk seans açılışı giriş fiyatıdır (bilanço dönem sonu değil).",
                           "return": "h günlük getiri = giriş açılışından h. seans kapanışına; pencere kesim tarihini aşarsa None (eksik veri).",
                           "abnormal": "Fazla getiri = hisse getirisi - karşılaştırma getirisi.",
                           "improved_rule": "İyileşen çeyrek: FAVÖK marjı arttı VE Net Borç/FAVÖK azaldı.",
                       })
    return ToolResult(tool_name="analyze_disclosure_reaction",
                      arguments={"ticker": entity, "start": start, "as_of": as_of, "horizons": hz},
                      payload=payload, source_ids=res.source_ids, warnings=res.warnings, status=res.status)


def _tool_calculate_fundamental_change(
    ticker: str,
    periods: list[str],
    metric: str | None = None,
    as_of: str = "2026-09-10",
    start: str = "2024-01-01",
) -> ToolResult:
    if len(periods) != 2:
        raise ValueError("periods must contain exactly two quarter-end dates")
    pubs = _get_fund_metrics(ticker, start, as_of, as_of)
    rows = pubs.payload
    metrics = [metric] if metric else sorted({r["metric"] for r in rows})
    changes = {}
    warnings = list(pubs.warnings)
    sources = set(pubs.source_ids)
    for m in metrics:
        sub = [r for r in rows if r["metric"] == m]
        res = _calc_fund_change(sub, periods)
        if res.status == "SUCCESS":
            changes[m] = res.payload
            sources.update(res.source_ids)
        else:
            warnings.append(f"INCOMPARABLE_OR_MISSING:{m}")
    return ToolResult(
        tool_name="calculate_fundamental_change",
        arguments={"ticker": ticker.upper().removesuffix(".IS"), "periods": periods, "metric": metric, "as_of": as_of},
        payload={"ticker": ticker.upper().removesuffix(".IS"), "periods": periods, "changes": changes},
        source_ids=sorted(sources),
        warnings=sorted(set(warnings)),
        status="SUCCESS" if changes else "ERROR",
    )


def _tool_get_macro_context(
    series_ids: list[str],
    start: str,
    end: str,
    as_of: str,
    ticker: str | None = None,
) -> ToolResult:
    macro = _get_macro_context(series_ids, start, end, as_of)
    if not ticker:
        return macro
    fx_series = next((s for s in series_ids if "USD_TRY" in s or "EUR_TRY" in s), "USD_TRY_BUY")
    rel = analyze_fx_stock_relationship(ticker, fx_series, start, as_of)
    return ToolResult(
        tool_name="get_macro_context",
        arguments={"series_ids": series_ids, "start": start, "end": end, "as_of": as_of, "ticker": ticker},
        payload={"observations": macro.payload, "fx_stock_relationship": rel.payload},
        source_ids=sorted(set(macro.source_ids) | set(rel.source_ids)),
        warnings=sorted(set(macro.warnings) | set(rel.warnings)),
        status="SUCCESS" if rel.status == "SUCCESS" else "ERROR",
    )


def _tool_get_news_events(topic: str, as_of: str, date_range: list[str] | None = None) -> ToolResult:
    res = _get_news_events(topic, as_of)
    if date_range and len(date_range) == 2:
        lo, hi = instant(date_range[0]), instant(date_range[1])
        filtered = [item for item in res.payload if lo <= instant(item["available_at"]) <= hi]
        return res.model_copy(
            update={
                "arguments": dict(res.arguments, date_range=date_range),
                "payload": filtered,
                "source_ids": [r["source_url"] for r in filtered],
            }
        )
    return res


def _tool_run_backtest(strategy_spec: dict, universe: list[str], start: str, end: str) -> ToolResult:
    bt = _run_backtest(strategy_spec, universe, start, end)
    src = bt.cost_config.get("sources", {})
    source_ids = sorted({str(v) for v in src.values() if v})
    return ToolResult(
        tool_name="run_backtest",
        arguments={"strategy_spec": strategy_spec, "universe": universe, "start": start, "end": end},
        payload=bt.model_dump(mode="json"),
        source_ids=source_ids,
        warnings=[],
        status="SUCCESS",
    )


def _tool_check_data_quality(analysis_bundle: dict) -> ToolResult:
    bundle = EvidenceBundle.model_validate(analysis_bundle)
    gate = _check_data_quality(bundle)
    return ToolResult(
        tool_name="check_data_quality",
        arguments={"analysis_id": bundle.analysis_id},
        payload=gate.model_dump(mode="json"),
        source_ids=[bundle.data_version],
        warnings=list(gate.warnings),
        status="SUCCESS",
    )


def _tool_build_evidence_bundle(analysis_id: str, results: list[dict], request: dict) -> ToolResult:
    req = AnalysisRequest.model_validate(request)
    parsed = [ToolResult.model_validate(r) for r in results]
    bundle = _build_evidence_bundle(parsed, req)
    return ToolResult(
        tool_name="build_evidence_bundle",
        arguments={"analysis_id": analysis_id},
        payload=bundle.model_dump(mode="json"),
        source_ids=sorted({s for item in bundle.observed for s in item.source_ids}),
        warnings=[],
        status="SUCCESS",
    )


TOOL_HANDLERS = {
    "get_stock_history": lambda **kw: _get_stock_history(**kw),
    "get_index_history": lambda **kw: _get_index_history(**kw),
    "calculate_indicators": _tool_calculate_indicators,
    "detect_reversal_events": _tool_detect_reversal_events,
    "find_support_resistance": _tool_find_support_resistance,
    "rank_sector_relative_strength": _tool_rank_sector_relative_strength,
    "compare_stock_returns": _tool_compare_stock_returns,
    "test_weekday_pattern": lambda **kw: _test_weekday_pattern(**kw),
    "get_fundamental_metrics": lambda **kw: _get_fund_metrics(**kw),
    "calculate_fundamental_change": _tool_calculate_fundamental_change,
    "analyze_disclosure_reaction": _tool_analyze_disclosure_reaction,
    "get_macro_context": _tool_get_macro_context,
    "get_news_events": _tool_get_news_events,
    "get_speech_features": lambda **kw: _get_speech_features(**kw),
    "run_backtest": _tool_run_backtest,
    "check_data_quality": _tool_check_data_quality,
    "build_evidence_bundle": _tool_build_evidence_bundle,
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {"name": "get_stock_history", "description": "Load OHLCV history and snapshot metadata for a BIST ticker.",
     "inputSchema": {"type": "object", "properties": {"ticker": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}}, "required": ["ticker", "start", "end"], "additionalProperties": False}},
    {"name": "get_index_history", "description": "Load OHLCV history for a benchmark index (e.g. XU100.IS).",
     "inputSchema": {"type": "object", "properties": {"index": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}}, "required": ["index", "start", "end"], "additionalProperties": False}},
    {"name": "calculate_indicators", "description": "Compute causal SMA/EMA/RSI/MACD/Bollinger/ATR/KAMA/Supertrend/Ichimoku indicators.",
     "inputSchema": {"type": "object", "properties": {"ticker": {"type": "string"}, "start": {"type": "string"}, "as_of": {"type": "string"}, "config": {"type": "object"}}, "required": ["ticker", "start", "as_of"], "additionalProperties": False}},
    {"name": "detect_reversal_events", "description": "Detect technical reversal events, compound indicator conditions (e.g. rsi_lte + bollinger_lower_touch with consecutive clustering, fixed-horizon returns, and base-rate significance), or algorithmic indicator divergences (bearish/bullish RSI/MACD divergence with pivot window and thresholds).",
     "inputSchema": {
         "type": "object",
         "properties": {
             "ticker": {"type": "string"},
             "start": {"type": "string"},
             "as_of": {"type": "string"},
             "event_type": {"type": "string", "enum": ["bollinger_lower_touch", "conditional_event", "indicator_divergence", "all_events"]},
             "conditions": {"type": "array", "items": {}},
             "horizons": {"type": "array", "items": {"type": "integer"}},
             "cluster_consecutive": {"type": "boolean"},
             "success_return_threshold": {"type": "number"},
             "divergence_config": {"type": "object"},
             "periods": {"type": "array", "items": {"type": "object", "properties": {"start": {"type": "string"}, "end": {"type": "string"}}}},
             "event_config": {"type": "object"},
             "end": {"type": "string"},
         },
         "required": ["ticker", "start", "as_of"],
         "additionalProperties": False,
     }},
    {"name": "find_support_resistance", "description": "Find confirmed pivot-based support and resistance zones without look-ahead bias.",
     "inputSchema": {"type": "object", "properties": {"ticker": {"type": "string"}, "start": {"type": "string"}, "as_of": {"type": "string"}, "tolerance": {"type": "number"}}, "required": ["ticker", "start", "as_of"], "additionalProperties": False}},
    {"name": "rank_sector_relative_strength", "description": "Rank sector peers by trailing return vs peer/inclusive median and test catch-up hit rates.",
     "inputSchema": {"type": "object", "properties": {"sector": {"type": "string"}, "as_of": {"type": "string"}, "horizon": {"type": "integer"}, "members": {"type": "array", "items": {"type": "string"}}, "median_basis": {"type": "string"}, "start": {"type": "string"}}, "required": ["sector", "as_of"], "additionalProperties": False}},
    {"name": "compare_stock_returns", "description": "Compare two tickers' monthly/weekly/quarterly dividend-adjusted returns: per-period returns, spread (first minus second, pp), widest spread period and cumulative gap.",
     "inputSchema": {"type": "object", "properties": {"tickers": {"type": "array", "items": {"type": "string"}}, "start": {"type": "string"}, "as_of": {"type": "string"}, "frequency": {"type": "string", "enum": ["monthly", "weekly", "quarterly"]}}, "required": ["tickers", "start", "as_of"], "additionalProperties": False}},
    {"name": "test_weekday_pattern", "description": "Test in-sample and out-of-sample weekday/multi-day return sequences after costs.",
     "inputSchema": {"type": "object", "properties": {"ticker": {"type": "string"}, "pattern": {"type": "string"}, "start": {"type": "string"}, "as_of": {"type": "string"}, "split": {"type": "string"}, "cost_bps_per_leg": {"type": "integer"}}, "required": ["ticker", "start", "as_of"], "additionalProperties": False}},
    {"name": "get_fundamental_metrics", "description": "Retrieve point-in-time quarterly financial statement metrics available on or before as_of.",
     "inputSchema": {"type": "object", "properties": {"ticker": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}, "as_of": {"type": "string"}}, "required": ["ticker", "start", "end", "as_of"], "additionalProperties": False}},
    {"name": "calculate_fundamental_change", "description": "Calculate comparable period-to-period fundamental metric changes.",
     "inputSchema": {"type": "object", "properties": {"ticker": {"type": "string"}, "periods": {"type": "array", "items": {"type": "string"}}, "metric": {"type": "string"}, "as_of": {"type": "string"}, "start": {"type": "string"}}, "required": ["ticker", "periods"], "additionalProperties": False}},
    {"name": "analyze_disclosure_reaction", "description": "For each publicly disclosed quarterly statement (KAP time), compute metric changes and 1/5/20-day post-disclosure returns and abnormal returns vs XU100 and sector; compare improving vs other quarters.",
     "inputSchema": {"type": "object", "properties": {"ticker": {"type": "string"}, "start": {"type": "string"}, "as_of": {"type": "string"}, "horizons": {"type": "array", "items": {"type": "integer"}}}, "required": ["ticker", "start", "as_of"], "additionalProperties": False}},
    {"name": "get_macro_context", "description": "Retrieve point-in-time TCMB FX, CBRT policy rate, TUİK CPI, Fed rates, and optional FX-stock relationship.",
     "inputSchema": {"type": "object", "properties": {"series_ids": {"type": "array", "items": {"type": "string"}}, "start": {"type": "string"}, "end": {"type": "string"}, "as_of": {"type": "string"}, "ticker": {"type": "string"}}, "required": ["series_ids", "start", "end", "as_of"], "additionalProperties": False}},
    {"name": "get_news_events", "description": "Retrieve timestamped KAP disclosures and approved financial news metadata.",
     "inputSchema": {"type": "object", "properties": {"topic": {"type": "string"}, "as_of": {"type": "string"}, "date_range": {"type": "array", "items": {"type": "string"}}}, "required": ["topic", "as_of"], "additionalProperties": False}},
    {"name": "get_speech_features", "description": "Retrieve timestamped transcript topics, stance, and uncertainty from approved speech sources.",
     "inputSchema": {"type": "object", "properties": {"source_id": {"type": "string"}, "as_of": {"type": "string"}}, "required": ["source_id", "as_of"], "additionalProperties": False}},
    {"name": "run_backtest", "description": "Execute causal t+1 open-to-close backtest with costs and benchmarks.",
     "inputSchema": {"type": "object", "properties": {"strategy_spec": {"type": "object"}, "universe": {"type": "array", "items": {"type": "string"}}, "start": {"type": "string"}, "end": {"type": "string"}}, "required": ["strategy_spec", "universe", "start", "end"], "additionalProperties": False}},
    {"name": "check_data_quality", "description": "Evaluate look-ahead bias, source provenance, and quality gates on an EvidenceBundle.",
     "inputSchema": {"type": "object", "properties": {"analysis_bundle": {"type": "object"}}, "required": ["analysis_bundle"], "additionalProperties": False}},
    {"name": "build_evidence_bundle", "description": "Construct an audited EvidenceBundle separating observed and committed evidence.",
     "inputSchema": {"type": "object", "properties": {"analysis_id": {"type": "string"}, "results": {"type": "array", "items": {"type": "object"}}, "request": {"type": "object"}}, "required": ["analysis_id", "results", "request"], "additionalProperties": False}},
]

_TOOL_SCHEMAS = {d["name"]: d["inputSchema"] for d in TOOL_DEFINITIONS}


def list_tools() -> list[dict[str, Any]]:
    return list(TOOL_DEFINITIONS)


def validate_tool_args(tool_name: str, arguments: dict[str, Any]) -> None:
    if tool_name not in _TOOL_SCHEMAS:
        raise ValueError(f"unknown MCP tool: {tool_name}")
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be a JSON object")
    schema = _TOOL_SCHEMAS[tool_name]
    required = set(schema.get("required", []))
    allowed = set(schema.get("properties", {}))
    missing = sorted(required - set(arguments))
    if missing:
        raise ValueError(f"missing required arguments for {tool_name}: {missing}")
    unknown = sorted(set(arguments) - allowed)
    if unknown:
        raise ValueError(f"unexpected arguments for {tool_name}: {unknown}")


def call_tool(tool_name: str, arguments: dict[str, Any]) -> ToolResult:
    try:
        validate_tool_args(tool_name, arguments)
        return TOOL_HANDLERS[tool_name](**arguments)
    except Exception as exc:
        return ToolResult(
            tool_name=tool_name,
            arguments=arguments if isinstance(arguments, dict) else {},
            payload={"error": str(exc), "type": type(exc).__name__},
            source_ids=[],
            warnings=["INVALID_TOOL_CALL_OR_EXECUTION_ERROR"],
            status="ERROR",
        )


def handle_jsonrpc_message(message: dict[str, Any]) -> dict[str, Any] | None:
    method = message.get("method")
    msg_id = message.get("id")
    params = message.get("params") or {}
    if method == "notifications/initialized":
        return None
    if method == "initialize":
        result = {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "bist-harness-mcp", "version": "0.1.0"},
        }
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": list_tools()}}
    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments", {})
        tool_result = call_tool(name, args)
        text = tool_result.model_dump_json()
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [{"type": "text", "text": text}],
                "isError": tool_result.status == "ERROR",
            },
        }
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> None:
    """Run blocking line-delimited JSON-RPC 2.0 MCP server on stdin/stdout."""
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        reply = handle_jsonrpc_message(msg)
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
