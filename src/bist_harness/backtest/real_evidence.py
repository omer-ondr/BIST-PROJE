"""Point-in-time evidence rows for strategy variants S-C/S-D/S-E, built from the system's real catalogs.

* fundamental (S-C+): one row per KAP financial-statement disclosure, available at its KAP publication time.
  passes = EBITDA margin did not fall AND Net debt/EBITDA did not rise versus the previous disclosure; for the
  first disclosure in the catalog (no previous one) passes = net profit > 0. Valid until the next disclosure
  (or 120 days).
* macro (S-D+): one row per TCMB policy-rate decision or TÜİK CPI release, available at publication time.
  passes = the latest policy decision was not a hike AND the latest annual CPI did not rise versus the prior release.
* context (S-E): one row per verified KAP disclosure event (news catalog), passes = the disclosure is a scheduled
  financial report (no unscheduled/negative event types exist in the catalog); valid for 120 days, so the layer
  removes stocks whose disclosure flow is stale.

Rows never use information published after `as_of`; all rows carry their source URL.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from ..data.alignment import instant

VALIDITY_DAYS = 120


def _day(ts: str) -> str:
    return instant(ts).date().isoformat()


def _plus(day: str, days: int) -> str:
    return (date.fromisoformat(day) + timedelta(days=days)).isoformat()


def fundamental_rows(universe: list[str], start: str, as_of: str) -> list[dict[str, Any]]:
    from ..mcp.server import TOOL_HANDLERS

    rows: list[dict[str, Any]] = []
    for symbol in universe:
        ticker = symbol.removesuffix(".IS")
        res = TOOL_HANDLERS["get_fundamental_metrics"](ticker=ticker, start="2023-01-01", end=as_of, as_of=as_of)
        if res.status != "SUCCESS" or not res.payload:
            continue
        by_pub: dict[str, dict[str, Any]] = {}
        for r in res.payload:
            d = by_pub.setdefault(r["available_at"], {"source": r["source_url"], "period": r["period"]})
            d[r["metric"]] = r["value"]
        pubs = sorted(by_pub, key=instant)
        for i, pub in enumerate(pubs):
            cur = by_pub[pub]
            prev = by_pub[pubs[i - 1]] if i else None
            if prev and cur.get("ebitda_margin") is not None and prev.get("ebitda_margin") is not None:
                margin_ok = cur["ebitda_margin"] >= prev["ebitda_margin"]
                lev_ok = (cur.get("net_debt_ebitda") is None or prev.get("net_debt_ebitda") is None
                          or cur["net_debt_ebitda"] <= prev["net_debt_ebitda"])
                passes, rule = bool(margin_ok and lev_ok), "margin_not_down_and_leverage_not_up"
            else:
                passes, rule = bool((cur.get("net_profit") or 0) > 0), "first_or_no_margin:net_profit_positive"
            nxt = _day(pubs[i + 1]) if i + 1 < len(pubs) else _plus(_day(pub), VALIDITY_DAYS)
            rows.append({"layer": "fundamental", "ticker": symbol, "available_at": pub,
                         "expires_on": min(nxt, _plus(_day(pub), VALIDITY_DAYS), as_of), "passes": passes,
                         "source_id": cur["source"], "period": cur["period"], "rule": rule})
    return rows


def macro_rows(start: str, as_of: str) -> list[dict[str, Any]]:
    from ..mcp.server import _get_macro_context

    res = _get_macro_context(["CBRT_POLICY_RATE", "TR_CPI_YOY"], "2023-06-01", as_of, as_of)
    events = sorted(res.payload, key=lambda r: instant(r["available_at"]))
    last: dict[str, list[float]] = {"CBRT_POLICY_RATE": [], "TR_CPI_YOY": []}
    rows = []
    for r in events:
        last[r["metric"]].append(float(r["value"]))
        rate, cpi = last["CBRT_POLICY_RATE"], last["TR_CPI_YOY"]
        if len(rate) < 2 or len(cpi) < 2:
            continue
        passes = rate[-1] <= rate[-2] and cpi[-1] <= cpi[-2]
        rows.append({"layer": "macro", "ticker": "*", "available_at": r["available_at"], "expires_on": as_of,
                     "passes": bool(passes), "source_id": r["source_url"], "trigger": r["metric"],
                     "rule": "no_policy_hike_and_cpi_yoy_not_rising"})
    return rows


def context_rows(universe: list[str], start: str, as_of: str) -> list[dict[str, Any]]:
    from ..mcp.server import _get_news_events

    rows = []
    for symbol in universe:
        ticker = symbol.removesuffix(".IS")
        res = _get_news_events(ticker, as_of)
        for ev in sorted(res.payload, key=lambda e: instant(e["available_at"])):
            day = _day(ev["available_at"])
            rows.append({"layer": "context", "ticker": symbol, "available_at": ev["available_at"],
                         "expires_on": min(_plus(day, VALIDITY_DAYS), as_of), "passes": ev["event_type"] == "financial_report",
                         "verified": True, "source_id": ev["source_url"], "rule": "scheduled_kap_report_within_120_days"})
    return rows


def build_strategy_evidence(universe: list[str], start: str, as_of: str) -> dict[str, Any]:
    rows = fundamental_rows(universe, start, as_of) + macro_rows(start, as_of) + context_rows(universe, start, as_of)
    if any(instant(r["available_at"]) > instant(f"{as_of}T23:59:59+03:00") for r in rows):
        raise ValueError("look-ahead: evidence published after as_of")
    summary = {layer: {"rows": sum(1 for r in rows if r["layer"] == layer),
                       "passing": sum(1 for r in rows if r["layer"] == layer and r["passes"]),
                       "first_available": min((r["available_at"] for r in rows if r["layer"] == layer), default=None)}
               for layer in ("fundamental", "macro", "context")}
    return {"rows": rows, "summary": summary}
