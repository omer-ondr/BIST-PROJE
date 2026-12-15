"""Pairwise period return comparison (e.g. monthly EREGL vs KRDMD return spread)."""

from __future__ import annotations

from typing import Any

import pandas as pd

_FREQ = {"monthly": "M", "weekly": "W-FRI", "quarterly": "Q"}


def period_returns(sessions: pd.Series, close: pd.Series, start: str, as_of: str, frequency: str) -> pd.DataFrame:
    """Close-to-close period returns; the first period starts from the last close before `start`.

    A period whose last session is the cut-off date but whose calendar end is later is flagged partial.
    """
    if frequency not in _FREQ:
        raise ValueError(f"frequency must be one of {sorted(_FREQ)}")
    s = pd.Series(close.to_numpy(dtype=float), index=pd.to_datetime(sessions.to_numpy())).sort_index()
    before = s[s.index < pd.Timestamp(start)]
    inside = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(as_of))]
    if inside.empty:
        raise ValueError("no sessions inside the requested window")
    periods = inside.index.to_period(_FREQ[frequency])
    last_close = inside.groupby(periods).last()
    last_date = inside.index.to_series().groupby(periods).last()
    prev = last_close.shift(1)
    if not before.empty:
        prev.iloc[0] = float(before.iloc[-1])
    frame = pd.DataFrame({
        "period": [str(p) for p in last_close.index],
        "period_end_session": [d.strftime("%Y-%m-%d") for d in last_date],
        "close": last_close.to_numpy(),
        "return_pct": ((last_close / prev - 1.0) * 100.0).to_numpy(),
    })
    calendar_end = [p.end_time.normalize() for p in last_close.index]
    frame["partial_period"] = [ce > pd.Timestamp(as_of) for ce in calendar_end]
    return frame


def compare_period_returns(
    frames: dict[str, pd.DataFrame],
    start: str,
    as_of: str,
    frequency: str,
) -> dict[str, Any]:
    """Compare two tickers' period returns: spread = first - second, in percentage points."""
    if len(frames) != 2:
        raise ValueError("exactly two tickers are required")
    (a, fa), (b, fb) = list(frames.items())
    merged = fa.merge(fb, on="period", suffixes=("_a", "_b"), how="inner")
    merged = merged.dropna(subset=["return_pct_a", "return_pct_b"])
    if merged.empty:
        raise ValueError("no overlapping periods with complete returns")
    merged["spread_pp"] = merged.return_pct_a - merged.return_pct_b
    cum_a = (1 + merged.return_pct_a / 100).cumprod()
    cum_b = (1 + merged.return_pct_b / 100).cumprod()
    merged["cumulative_gap_pp"] = (cum_a - cum_b) * 100
    merged["cumulative_gap_change_pp"] = merged.cumulative_gap_pp.diff().fillna(merged.cumulative_gap_pp)

    rows = []
    for _, r in merged.iterrows():
        rows.append({
            "period": r.period,
            "period_end_session": r.period_end_session_a,
            f"{a}_return_pct": round(float(r.return_pct_a), 2),
            f"{b}_return_pct": round(float(r.return_pct_b), 2),
            "spread_pp": round(float(r.spread_pp), 2),
            "abs_spread_pp": round(abs(float(r.spread_pp)), 2),
            "cumulative_gap_pp": round(float(r.cumulative_gap_pp), 2),
            "partial_period": bool(r.partial_period_a or r.partial_period_b),
        })
    full = [x for x in rows if not x["partial_period"]] or rows
    widest = max(full, key=lambda x: x["abs_spread_pp"])
    a_ahead = max(full, key=lambda x: x["spread_pp"])
    b_ahead = min(full, key=lambda x: x["spread_pp"])
    return {
        "tickers": [a, b],
        "start": start,
        "as_of": as_of,
        "frequency": frequency,
        "method": {
            "period_return": "Dönem getirisi = dönemin son işlem günü kapanışı / önceki dönemin son kapanışı - 1 (ilk dönem için başlangıçtan önceki son kapanış).",
            "spread": f"spread_pp = {a} getirisi - {b} getirisi (yüzde puan).",
            "widest_period": "Farkın en çok açıldığı dönem = |spread_pp| değeri en büyük, tamamlanmış dönem.",
            "partial": "Kesim tarihinde bitmemiş dönemler partial_period=true olarak işaretlenir ve en büyük fark seçiminde kullanılmaz.",
        },
        "periods": rows,
        "period_count": len(rows),
        "widest_abs_spread": {"period": widest["period"], "spread_pp": widest["spread_pp"],
                              f"{a}_return_pct": widest[f"{a}_return_pct"], f"{b}_return_pct": widest[f"{b}_return_pct"]},
        "largest_lead_first": {"period": a_ahead["period"], "spread_pp": a_ahead["spread_pp"]},
        "largest_lead_second": {"period": b_ahead["period"], "spread_pp": b_ahead["spread_pp"]},
        "total_return_pct": {a: round(float((cum_a.iloc[-1] - 1) * 100), 2), b: round(float((cum_b.iloc[-1] - 1) * 100), 2)},
        "final_cumulative_gap_pp": rows[-1]["cumulative_gap_pp"],
    }
