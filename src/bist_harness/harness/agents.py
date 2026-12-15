"""Specialist agent roles operating over deterministic MCP tool outputs (PDF Section 20)."""

from __future__ import annotations

from typing import Any

from ..schemas import Action, AnalysisRequest, EvidenceBundle, GateResult, ToolResult


def choose_analytical_action(
    request: AnalysisRequest,
    gate: GateResult,
    bundle: EvidenceBundle,
    results_by_tool: dict[str, ToolResult],
) -> Action:
    """Map verified evidence and gate status to the finite educational action space."""
    if gate.status in {"HARD_BLOCK", "ANALYSIS_UNSAFE"}:
        return "ANALYSIS_UNSAFE"
    if gate.status == "INVESTIGATE" or not bundle.committed_ids:
        return "INVESTIGATE"

    scenario = request.scenario.lower()
    if "sector" in scenario or "catch" in scenario:
        sec_res = results_by_tool.get("rank_sector_relative_strength")
        if sec_res and isinstance(sec_res.payload, dict) and sec_res.payload.get("latest_qualifies"):
            bt_res = results_by_tool.get("run_backtest")
            bt_ret = (bt_res.payload.get("metrics", {}) if bt_res and isinstance(bt_res.payload, dict) else {}).get("total_return")
            if bt_ret is not None and bt_ret > 0:
                return "POTENTIAL_CATCH_UP_CANDIDATE"
        return "INVESTIGATE"

    if "technical" in scenario or "reversal" in scenario or "divergence" in scenario:
        rev_res = results_by_tool.get("detect_reversal_events")
        if rev_res and isinstance(rev_res.payload, dict):
            if rev_res.payload.get("supported") is False:
                return "INVESTIGATE"
            if rev_res.payload.get("statistically_significant") is True:
                return "TECHNICAL_REVERSAL_CANDIDATE"
            clustered = rev_res.payload.get("clustered_bollinger_summary")
            if isinstance(clustered, dict) and clustered.get("statistically_significant") is True:
                return "TECHNICAL_REVERSAL_CANDIDATE"
            if rev_res.payload.get("recommended_action") in {"INVESTIGATE", "WATCH", "REJECT_SIGNAL"}:
                return rev_res.payload["recommended_action"]
        return "WATCH"

    if "fundamental" in scenario:
        chg_res = results_by_tool.get("calculate_fundamental_change")
        if chg_res and chg_res.status == "SUCCESS":
            changes = chg_res.payload.get("changes", {}) if isinstance(chg_res.payload, dict) else {}
            ebitda_m = changes.get("ebitda_margin", {}).get("change")
            if isinstance(ebitda_m, (int, float)) and ebitda_m > 0:
                return "FUNDAMENTAL_IMPROVEMENT_CANDIDATE"
        return "WATCH"

    if "calendar" in scenario or "weekday" in scenario:
        cal_res = results_by_tool.get("test_weekday_pattern")
        if cal_res and isinstance(cal_res.payload, dict):
            oos = cal_res.payload.get("out_of_sample", {})
            if not oos or (oos.get("occurrences", 0) == 0) or (oos.get("mean_net") or 0) <= 0:
                return "REJECT_SIGNAL"
        return "WATCH"

    return "WATCH"


def format_grounded_explanation(
    request: AnalysisRequest,
    action: Action,
    gate: GateResult,
    bundle: EvidenceBundle,
    results_by_tool: dict[str, ToolResult],
) -> tuple[str, list[str]]:
    """Build a deterministic, citation-backed Turkish summary strictly from committed evidence."""
    committed_items = [item for item in bundle.observed if item.evidence_id in bundle.committed_ids]
    citations = [f"[{item.evidence_id[:12]}]" for item in committed_items[:6]]
    limitations = list(gate.warnings) + list(gate.hard_blocks)
    if gate.status == "HARD_BLOCK":
        return (
            f"Veri kalitesi kapısı HARD_BLOCK verdi ({', '.join(gate.hard_blocks)}). "
            f"Geleceğe sızma veya bütünlük ihlali nedeniyle analiz durduruldu; durum: {action}.",
            limitations + ["Historical evidence only; blocked by quality gate."],
        )
    if gate.status == "ANALYSIS_UNSAFE":
        return (
            f"Veri kalitesi kapısı ANALYSIS_UNSAFE döndü ({', '.join(gate.warnings)}). "
            f"Güvenilir sonuç üretilemedi; durum: {action}.",
            limitations,
        )
    parts: list[str] = []
    for item in committed_items[:4]:
        parts.append(f"{item.kind} kanıtı ({item.as_of.date().isoformat()}) [{item.evidence_id}]")
    if "run_backtest" in results_by_tool and isinstance(results_by_tool["run_backtest"].payload, dict):
        m = results_by_tool["run_backtest"].payload.get("metrics", {})
        parts.append(
            f"Backtest getirisi={m.get('total_return')}, işlem={m.get('trades')}, "
            f"max_drawdown={m.get('max_drawdown')}"
        )
    summary = (
        f"Kesim tarihi {request.as_of.date().isoformat()} itibarıyla '{request.scenario}' analizi "
        f"sonucu: {action}. Dayanaklar: " + "; ".join(parts) + ". "
        "Tarihsel kanıt gelecek getiri garantisi değildir ve yatırım tavsiyesi içermez."
    )
    _ = citations
    return summary, sorted(set(limitations + ["Educational research only; no investment advice."]))
