import math
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from bist_harness.schemas import ToolResult
from .alignment import catalog, instant, query
from .manifest import load_snapshot
from .market import get_stock_history


def analyze_fx_stock_relationship(
    ticker: str,
    series_id: str,
    start: str,
    as_of: str,
    *,
    cache_root: Path = Path("data/market"),
) -> ToolResult:
    """Measure point-in-time historical co-movement between an FX series and stock returns."""
    symbol = ticker if ticker.upper().endswith(".IS") else f"{ticker.upper()}.IS"
    cutoff = instant(as_of)
    macro_res = query(
        "get_macro_context",
        dict(series_ids=[series_id], start=start, end=as_of, as_of=as_of),
        (r for r in catalog() if r["entity"] == "MACRO" and r["metric"] == series_id),
        "period",
    )
    fx_rows = sorted(
        (r for r in macro_res.payload if instant(r["available_at"]) <= cutoff),
        key=lambda r: r["period"],
    )
    end_excl = (date.fromisoformat(as_of) + timedelta(days=1)).isoformat()
    stock_res = get_stock_history(symbol, start, end_excl)
    if stock_res.status != "SUCCESS" or len(fx_rows) < 2:
        return ToolResult(
            tool_name="analyze_fx_stock_relationship",
            arguments=dict(ticker=symbol, series_id=series_id, start=start, as_of=as_of),
            payload={"error": "insufficient stock or FX observations", "fx_points": len(fx_rows)},
            source_ids=macro_res.source_ids + stock_res.source_ids,
            warnings=macro_res.warnings + stock_res.warnings + ["INSUFFICIENT_PAIRED_OBSERVATIONS"],
            status="ERROR" if stock_res.status != "SUCCESS" else "SUCCESS",
        )
    frame, manifest = load_snapshot(Path(stock_res.payload["manifest"]))
    frame = frame[frame.tradable].set_index("session_date")["close"]
    paired = []
    for row in fx_rows:
        p_day = row["period"]
        eligible_dates = [d for d in frame.index if d <= p_day]
        if not eligible_dates:
            continue
        matched_session = eligible_dates[-1]
        paired.append((p_day, matched_session, float(row["value"]), float(frame.loc[matched_session]), row["source_url"]))
    obs = []
    for i in range(1, len(paired)):
        prev_p, _, prev_fx, prev_px, _ = paired[i - 1]
        cur_p, cur_s, cur_fx, cur_px, src = paired[i]
        if prev_fx > 0 and prev_px > 0 and cur_s != paired[i - 1][1]:
            fx_ret = (cur_fx / prev_fx) - 1.0
            stk_ret = (cur_px / prev_px) - 1.0
            obs.append(dict(period=cur_p, session=cur_s, fx_return=fx_ret, stock_return=stk_ret, source_url=src))
    if len(obs) < 2:
        corr = None
    else:
        s_fx = pd.Series([o["fx_return"] for o in obs])
        s_stk = pd.Series([o["stock_return"] for o in obs])
        c_val = s_fx.corr(s_stk)
        corr = None if pd.isna(c_val) or not math.isfinite(float(c_val)) else float(c_val)
    fx_up = [o for o in obs if o["fx_return"] > 0]
    stock_up_on_fx_up = sum(1 for o in fx_up if o["stock_return"] > 0)
    stock_down_on_fx_up = sum(1 for o in fx_up if o["stock_return"] <= 0)
    mean_stock_on_fx_up = (sum(o["stock_return"] for o in fx_up) / len(fx_up)) if fx_up else None
    payload = {
        "ticker": symbol,
        "series_id": series_id,
        "start": start,
        "as_of": as_of,
        "paired_observations": len(obs),
        "pearson_correlation": corr,
        "fx_up_periods": len(fx_up),
        "stock_up_when_fx_up": stock_up_on_fx_up,
        "stock_down_or_flat_when_fx_up": stock_down_on_fx_up,
        "mean_stock_return_when_fx_up": mean_stock_on_fx_up,
        "first_fx": paired[0][2] if paired else None,
        "latest_fx": paired[-1][2] if paired else None,
        "latest_fx_period": paired[-1][0] if paired else None,
        "assessment": "Historical correlation does not guarantee future stock direction; guaranteed-rise claims are unverified.",
    }
    sources = sorted({manifest["sha256"], *(o["source_url"] for o in obs)})
    return ToolResult(
        tool_name="analyze_fx_stock_relationship",
        arguments=dict(ticker=symbol, series_id=series_id, start=start, as_of=as_of),
        payload=payload,
        source_ids=sources,
        warnings=stock_res.warnings + (["SMALL_SAMPLE"] if len(obs) < 30 else []),
        status="SUCCESS",
    )


def get_macro_context(series_ids, start, end, as_of):
    result = query("get_macro_context", dict(series_ids=series_ids, start=start, end=end, as_of=as_of),
                   (r for r in catalog() if r["entity"] == "MACRO" and r["metric"] in series_ids),
                   "period")
    for missing in sorted(set(series_ids) - {row["metric"] for row in result.payload}):
        result.warnings.append(f"NO_OBSERVATION:{missing}")
    return result
