"""Point-in-time quarterly fundamentals for the 30-stock universe, rebuilt from saved raw sources.

Sources (raw responses are kept under data_sources/fundamentals so the build is reproducible offline):
  * Is Yatirim "MaliTablo" endpoint: the KAP financial statements, year-to-date, per company and period.
  * KAP disclosure query: publication timestamp and link of each "Finansal Rapor" notification.
  * TCMB consumer prices page: monthly CPI % changes (TUIK), used for TMS29 purchasing-power adjustments.

Method (documented in docs/fundamentals_method.md):
  * Statements are year-to-date. A quarter's flow is YTD_k - YTD_{k-1} * CPI(end_k) / CPI(end_{k-1}) for TMS29
    reporters (both terms in end_k purchasing power) and YTD_k - YTD_{k-1} otherwise.
  * Is Yatirim restates fiscal year-end columns into a later purchasing power (the next year-end report, or the
    latest quarter if that does not exist yet); those columns are brought back to their own period end with CPI.
  * EBITDA = core operating profit (gross profit - selling, G&A, R&D expenses) + depreciation and amortisation; net debt = short + long financial debt - cash.
  * Net debt / EBITDA uses trailing four-quarter EBITDA; ROE uses trailing four-quarter parent net profit over
    period-end parent equity. Trailing quarters are expressed in the latest quarter's purchasing power.
  * published_at is the first KAP "Finansal Rapor" notification for the period; without it the period is skipped.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
from calendar import monthrange
from datetime import date, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data_sources" / "fundamentals"
CATALOG = Path(__file__).with_name("publications.csv")
FIELDS = ["entity", "metric", "period", "value_reported", "scale", "unit", "basis", "scope", "published_at", "source_url"]

FIRST_PERIOD = "2025-01-01"  # assignment window: data from 1 January 2025
# Not restated under TMS29: banks (BDDK) and insurers (SEDDK) were exempted; THY, Erdemir and Enka (USD) and
# Pegasus (EUR) have a non-hyperinflationary functional currency and translate their statements into TRY.
NON_TMS29 = {"AKBNK": "BDDK", "TURSG": "SEDDK", "THYAO": "TFRS-USD", "PGSUS": "TFRS-EUR", "EREGL": "TFRS-USD",
             "ENKAI": "TFRS-USD"}
# MAVI's fiscal year runs February-January; Is Yatirim period p of year Y ends one month later.
FISCAL_SHIFT = {"MAVI": 1}


def load_cpi(path: Path | None = None) -> dict[tuple[int, int], float]:
    """Chain-linked CPI level from TCMB's monthly % changes; only ratios are used."""
    text = (path or RAW / "tcmb_tufe.html").read_text(encoding="utf-8", errors="ignore")
    monthly = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.S):
        cells = [html.unescape(re.sub("<[^>]+>", "", c)).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
        if len(cells) == 3 and re.fullmatch(r"\d{2}-\d{4}", cells[0]):
            monthly[(int(cells[0][3:]), int(cells[0][:2]))] = float(cells[2].replace(",", "."))
    level, out = 100.0, {}
    for key in sorted(monthly):
        level *= 1 + monthly[key] / 100
        out[key] = level
    return out


def period_end(ticker: str, year: int, period: int) -> date:
    month = period + FISCAL_SHIFT.get(ticker, 0)
    if month > 12:
        year, month = year + 1, month - 12
    return date(year, month, monthrange(year, month)[1])


def load_statements(ticker: str, cpi: dict[tuple[int, int], float]) -> dict[tuple[int, int], dict[str, float]]:
    """{(year, period): {itemCode: value}} with year-end columns brought back to their own purchasing power."""
    raw = json.loads((RAW / "isyatirim" / f"{ticker}.json").read_text(encoding="utf-8"))
    cols: dict[tuple[int, int], dict[str, float]] = {}
    for call in raw["calls"]:
        for i, (y, p) in enumerate(call["periods"], start=1):
            vals = {it["itemCode"]: float(it[f"value{i}"]) for it in call["value"] if it.get(f"value{i}") not in (None, "")}
            if vals:
                cols[(y, p)] = vals
    if raw["financialGroup"] == "XI_29":
        for (y, p) in [k for k in cols if k[1] == 12]:
            # Is Yatirim shows year-end columns in a later purchasing power: the next year-end report if it exists,
            # otherwise the latest quarter. Balance sheets are always shown restated; income and cash-flow
            # statements only for companies that do not report under TMS29 (their TRY figures are translations).
            later = (y + 1, 12) if (y + 1, 12) in cols else max(cols)
            ref, own = period_end(ticker, *later), period_end(ticker, y, p)
            factor = cpi[(ref.year, ref.month)] / cpi[(own.year, own.month)]
            flow_factor = factor if ticker in NON_TMS29 else 1.0
            cols[(y, p)] = {k: v / (factor if k[0] in "12" else flow_factor) for k, v in cols[(y, p)].items()}
    return cols


def _g(col: dict[str, float], *codes: str) -> float | None:
    vals = [col.get(c) for c in codes]
    return None if any(v is None for v in vals) else sum(vals)


def quarterly(ticker: str, cols, cpi) -> dict[tuple[int, int], dict[str, float | None]]:
    group = {"AKBNK": "bank", "TURSG": "insurer", "ISMEN": "broker"}.get(ticker, "industrial")
    tms29 = ticker not in NON_TMS29
    flows = {
        "industrial": {"revenue": ("3C",), "operating_profit": ("3H",), "depreciation": ("4B",),
                       "net_profit": ("3Z",), "operating_cash_flow": ("4C",)},
        "bank": {"revenue": ("3C", "3CA"), "net_profit": ("3ZA",)},
        "insurer": {"revenue": ("3AA",), "net_profit": ("3Z",)},
        "broker": {"revenue": ("3C",), "net_profit": ("3Z",)},  # EBITDA and net debt are not meaningful
    }[group]
    out: dict[tuple[int, int], dict[str, float | None]] = {}
    for (y, p) in sorted(cols):
        col, prev = cols[(y, p)], cols.get((y, p - 3)) if p > 3 else None
        if p > 3 and prev is None:
            continue
        end = period_end(ticker, y, p)
        rec: dict[str, Any] = {"end": end, "basis": NON_TMS29.get(ticker, "TMS29")}
        for name, codes in flows.items():
            cur = _g(col, *codes)
            if cur is None:
                rec[name] = None
                continue
            if prev is None:
                rec[name] = cur
            else:
                before = _g(prev, *codes)
                if before is None:
                    rec[name] = None
                    continue
                pend = period_end(ticker, y, p - 3)
                factor = cpi[(end.year, end.month)] / cpi[(pend.year, pend.month)] if tms29 else 1.0
                rec[name] = cur - before * factor
        if group == "industrial":
            rec["ebitda"] = (rec["operating_profit"] + abs(rec["depreciation"])
                             if rec["operating_profit"] is not None and rec["depreciation"] is not None else None)
            debt, cash = _g(col, "2AA", "2BA"), col.get("1AA")
            rec["net_debt"] = debt - cash if debt is not None and cash is not None else None
            rec["parent_equity"] = col.get("2O")
        elif group == "bank":
            rec["parent_equity"] = col.get("2O")
        else:
            rec["parent_equity"] = col.get("2O")
        out[(y, p)] = rec
    # trailing four quarters, each restated into the latest quarter's purchasing power
    keys = sorted(out)
    for i, k in enumerate(keys):
        rec = out[k]
        window = keys[max(0, i - 3): i + 1]
        if len(window) < 4 or (keys[i][0] * 4 + keys[i][1] // 3) - (window[0][0] * 4 + window[0][1] // 3) != 3:
            rec["ebitda_ttm"] = rec["net_profit_ttm"] = None
            continue
        end = rec["end"]

        def ttm(name):
            vals = []
            for w in window:
                v = out[w].get(name)
                if v is None:
                    return None
                e = out[w]["end"]
                vals.append(v * (cpi[(end.year, end.month)] / cpi[(e.year, e.month)] if ticker not in NON_TMS29 else 1.0))
            return sum(vals)
        rec["ebitda_ttm"] = ttm("ebitda") if "ebitda" in rec else None
        rec["net_profit_ttm"] = ttm("net_profit")
    return out


def kap_reports(path: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """First 'Finansal Rapor' notification per stock, keyed by stock code."""
    rows = []
    folder = path or RAW / "kap" / "windows"
    for f in sorted(folder.glob("*.json")):
        rows += json.loads(f.read_text(encoding="utf-8"))["rows"]
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if not str(r.get("subject", "")).startswith("Finansal Rapor"):
            continue
        published = datetime.strptime(r["publishDate"], "%d.%m.%Y %H:%M:%S")
        for code in str(r.get("stockCodes") or "").split(","):
            out.setdefault(code.strip(), []).append({**r, "published": published})
    for v in out.values():
        v.sort(key=lambda r: r["published"])
    return out


def kap_match(ticker: str, end: date, reports: dict[str, list[dict[str, Any]]]) -> dict[str, Any] | None:
    """The first financial report notification published after the period end and within 120 days of it."""
    for r in reports.get(ticker, []):
        days = (r["published"].date() - end).days
        if 0 < days <= 120:
            return r
    return None


def build_rows(tickers: list[str]) -> tuple[list[dict[str, str]], list[str]]:
    cpi, reports = load_cpi(), kap_reports()
    rows, notes = [], []
    for t in tickers:
        q = quarterly(t, load_statements(t, cpi), cpi)
        for (y, p), rec in sorted(q.items()):
            end = rec["end"]
            match = kap_match(t, end, reports)
            if match is None:
                notes.append(f"{t} {end}: no KAP financial report notification found")
                continue
            published = match["published"].strftime("%Y-%m-%dT%H:%M:%S+03:00")
            if published < FIRST_PERIOD:
                continue
            base = {"entity": t, "period": end.isoformat(), "basis": rec["basis"], "scope": "consolidated",
                    "published_at": published, "source_url": f"https://www.kap.org.tr/tr/Bildirim/{match['disclosureIndex']}"}

            def add(metric, value, scale, unit, digits=None):
                if value is None:
                    return
                text = f"{value / 1000:.0f}" if scale == "1000" else f"{round(value, digits):.{digits}f}"
                rows.append({**base, "metric": metric, "value_reported": text, "scale": scale, "unit": unit})

            for m in ("revenue", "ebitda", "net_profit", "net_debt", "operating_cash_flow"):
                add(m, rec.get(m), "1000", "TRY")
            if rec.get("ebitda") is not None and rec.get("revenue"):
                add("ebitda_margin", rec["ebitda"] / rec["revenue"] * 100, "1", "percent", 2)
            if rec.get("net_debt") is not None and rec.get("ebitda_ttm") and rec["ebitda_ttm"] > 0:
                add("net_debt_ebitda", rec["net_debt"] / rec["ebitda_ttm"], "1", "ratio", 2)
            if rec.get("net_profit_ttm") is not None and rec.get("parent_equity"):
                add("roe", rec["net_profit_ttm"] / rec["parent_equity"] * 100, "1", "percent", 2)
    return rows, notes


def write_catalog(rows: list[dict[str, str]], path: Path = CATALOG) -> int:
    """Keep macro releases and verified per-notification rows; replace the hand-entered company rows."""
    with path.open(encoding="utf-8") as fh:
        old = list(csv.DictReader(fh))
    built = {(r["entity"], r["metric"], r["period"]) for r in rows}
    kept = [r for r in old if r["entity"] == "MACRO"
            or ("/Bildirim/" in r["source_url"] and (r["entity"], r["metric"], r["period"]) not in built)]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for r in kept + rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    return len(rows)


def write_approved_sources(path: Path = ROOT / "configs" / "approved_sources.yaml") -> int:
    """List every KAP notification the catalog cites as an approved context source (verified primary links)."""
    with CATALOG.open(encoding="utf-8") as fh:
        urls = sorted({r["source_url"] for r in csv.DictReader(fh) if "/Bildirim/" in r["source_url"]},
                      key=lambda u: int(u.rsplit("/", 1)[1]))
    lines = ["kap_disclosures:", *(f"- {u}" for u in urls), "approved_speech: []", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return len(urls)


def universe() -> list[str]:
    with (ROOT / "configs" / "universe.csv").open(encoding="utf-8") as fh:
        return [r["ticker"] for r in csv.DictReader(fh)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preview", "write"])
    ap.add_argument("--tickers", nargs="*")
    a = ap.parse_args()
    built, missing = build_rows(a.tickers or universe())
    print(f"{len(built)} rows, {len({(r['entity'], r['period']) for r in built})} company-quarters")
    for n in missing:
        print("  -", n)
    if a.cmd == "write":
        print(f"catalog: {write_catalog(built)} company rows written")
        print(f"approved_sources: {write_approved_sources()} KAP notifications")
