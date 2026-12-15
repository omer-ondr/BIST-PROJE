import math
import re
from typing import Any

import numpy as np
import pandas as pd

from .indicators import indicator_frame, result
from .support_resistance import level_events, pivots


class UnsupportedAnalysisError(ValueError):
    """Raised when a requested technical event type or condition is not supported."""


SUPPORTED_EVENT_TYPES: frozenset[str] = frozenset({
    "bollinger_lower_touch",
    "conditional_event",
    "indicator_divergence",
    "all_events",
})


def _binom_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    return math.comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k))


def _binom_upper_p(k: int, n: int, p0: float) -> float:
    """Exact one-sided P(X >= k) under Binomial(n, p0)."""
    if n <= 0:
        return 1.0
    return min(1.0, sum(_binom_pmf(j, n, p0) for j in range(k, n + 1)))


def _binom_two_sided_p(k: int, n: int, p0: float) -> float:
    """Exact two-sided binomial p-value under Binomial(n, p0)."""
    if n <= 0:
        return 1.0
    pk = _binom_pmf(k, n, p0)
    total = sum(_binom_pmf(j, n, p0) for j in range(n + 1) if _binom_pmf(j, n, p0) <= pk + 1e-12)
    return min(1.0, total)


def events_from_frame(f, tolerance):
    dates = f.session_date
    events = level_events(f, tolerance)

    def emit(mask, kind):
        for i in f.index[mask.fillna(False)]:
            events.append(dict(kind=kind, event_date=dates[i], known_at=dates[i]))

    for band, name in [(f.bb_lower, "lower"), (f.sma, "middle"), (f.bb_upper, "upper")]:
        emit((f.low <= band) & (band <= f.high), "bollinger_" + name + "_touch")
    slope = f.kama.diff()
    for value, name in [(slope, "kama_slope"), (f.close - f.kama, "kama_cross"),
                        (f.supertrend_dir, "supertrend_flip"), (f.tenkan - f.kijun, "tenkan_kijun")]:
        emit((value > 0) & (value.shift() <= 0), name + "_up")
        emit((value < 0) & (value.shift() >= 0), name + "_down")
    above, below = f.close > f.cloud_top, f.close < f.cloud_bottom
    ready = f.cloud_bottom.shift().notna() & f.cloud_bottom.notna()
    emit(ready & above & ~above.shift(fill_value=False), "cloud_breakout_up")
    emit(ready & below & ~below.shift(fill_value=False), "cloud_breakout_down")
    emit(ready & ~(above | below) & (above | below).shift(fill_value=False), "cloud_return")
    emit(ready & above.shift(fill_value=False) & above & (f.low <= f.cloud_top), "cloud_rejection_up")
    emit(ready & below.shift(fill_value=False) & below & (f.high >= f.cloud_bottom), "cloud_rejection_down")
    for i in f.index:
        for low, kind in [(True, "rsi_trough"), (False, "rsi_peak")]:
            if pivots(f.rsi, i, low):
                events.append(dict(kind=kind, event_date=dates[i - 2], known_at=dates[i]))
    return sorted(events, key=lambda e: (e["known_at"], e["kind"]))


def detect_reversal_events(series: pd.DataFrame, config: dict):
    f = indicator_frame(series, config)
    return result("detect_reversal_events", events_from_frame(f, config.get("tolerance", 0.01)), config, series)


def bollinger_cases(f, events, start):
    """Forward outcomes live separately from causal events."""
    trough_confirmations = {e["known_at"] for e in events if e["kind"] == "rsi_trough"}
    touches = {e["known_at"] for e in events if e["kind"] == "bollinger_lower_touch"}
    cases = []
    for i, row in f.iterrows():
        if row.session_date < start or row.session_date not in touches:
            continue
        groups = ["all"]
        if row.session_date in trough_confirmations and row.volume > 1.5 * row.volume_baseline:
            groups.append("confirmed_rsi_trough_high_volume")
        if row.supertrend_dir == -1 and row.close < row.cloud_bottom:
            groups.append("bearish_below_cloud")
        returns = {str(h): float(f.close[i + h] / row.close - 1) if i + h < len(f) else None
                   for h in (1, 3, 5, 10, 20)}
        rose = bool((f.close.iloc[i + 1:i + 6] > row.close).any()) if returns["5"] is not None else None
        cases.append(dict(date=row.session_date, groups=groups, returns=returns, rose_within_5=rose))
    return cases


def summarize(cases):
    summary = {}
    for group in ("all", "confirmed_rsi_trough_high_volume", "bearish_below_cloud"):
        selected = [c for c in cases if group in c["groups"]]
        eligible = [c for c in selected if c["rose_within_5"] is not None]
        successes = sum(c["rose_within_5"] for c in eligible)
        horizons = {}
        for h in ("1", "3", "5", "10", "20"):
            values = [c["returns"][h] for c in selected if c["returns"].get(h) is not None]
            horizons[h] = dict(n=len(values), excluded=len(selected) - len(values),
                               mean_return=sum(values) / len(values) if values else None)
        summary[group] = dict(touches=len(selected), successes=successes, failures=len(eligible) - successes,
                              excluded_5=len(selected) - len(eligible), small_sample=len(eligible) < 30,
                              horizons=horizons)
    return summary


_COND_EXPR_RE = re.compile(r"^\s*([a-z_]+)\s*(<=|>=|<|>)\s*(-?\d+(?:\.\d+)?)\s*$", re.IGNORECASE)


def _normalize_condition(cond: Any) -> dict[str, Any]:
    if isinstance(cond, str):
        raw = cond.strip().lower()
        m = _COND_EXPR_RE.match(raw)
        if m:
            ind, op, val = m.group(1), m.group(2), float(m.group(3))
            op_map = {"<=": "lte", "<": "lt", ">=": "gte", ">": "gt"}
            return {"kind": f"{ind}_{op_map[op]}", "indicator": ind, "op": op, "value": val}
        return {"kind": raw}
    if isinstance(cond, dict):
        out = dict(cond)
        if "indicator" in out and "op" in out and "value" in out:
            ind = str(out["indicator"]).strip().lower()
            op = str(out["op"]).strip()
            op_map = {"<=": "lte", "<": "lt", ">=": "gte", ">": "gt", "lte": "lte", "lt": "lt", "gte": "gte", "gt": "gt"}
            if op not in op_map:
                raise UnsupportedAnalysisError(f"Desteklenmeyen karşılaştırma operatörü: {op}")
            return {"kind": f"{ind}_{op_map[op]}", "indicator": ind, "op": op_map[op], "value": float(out["value"])}
        if "kind" in out:
            out["kind"] = str(out["kind"]).strip().lower()
            return out
    raise UnsupportedAnalysisError(f"Desteklenmeyen koşul biçimi: {cond!r}")


def evaluate_condition_mask(f: pd.DataFrame, events: list[dict], condition: Any) -> tuple[pd.Series, dict[str, Any]]:
    """Evaluate a single composable technical condition into a causal boolean mask."""
    spec = _normalize_condition(condition)
    kind = spec["kind"]
    idx = f.index

    if kind in {"bollinger_lower_touch", "lower_bollinger_touch", "bb_lower_touch"}:
        mask = (f.low <= f.bb_lower) & f.bb_lower.notna()
        return mask.fillna(False), {"kind": "bollinger_lower_touch", "rule": "low <= bb_lower"}
    if kind in {"bollinger_upper_touch", "upper_bollinger_touch", "bb_upper_touch"}:
        mask = (f.high >= f.bb_upper) & f.bb_upper.notna()
        return mask.fillna(False), {"kind": "bollinger_upper_touch", "rule": "high >= bb_upper"}
    if kind in {"rsi_lte", "rsi_le"}:
        thr = float(spec.get("threshold", spec.get("value", 30.0)))
        return (f.rsi <= thr).fillna(False), {"kind": "rsi_lte", "threshold": thr, "rule": f"rsi <= {thr}"}
    if kind == "rsi_lt":
        thr = float(spec.get("threshold", spec.get("value", 30.0)))
        return (f.rsi < thr).fillna(False), {"kind": "rsi_lt", "threshold": thr, "rule": f"rsi < {thr}"}
    if kind in {"rsi_gte", "rsi_ge"}:
        thr = float(spec.get("threshold", spec.get("value", 70.0)))
        return (f.rsi >= thr).fillna(False), {"kind": "rsi_gte", "threshold": thr, "rule": f"rsi >= {thr}"}
    if kind == "rsi_gt":
        thr = float(spec.get("threshold", spec.get("value", 70.0)))
        return (f.rsi > thr).fillna(False), {"kind": "rsi_gt", "threshold": thr, "rule": f"rsi > {thr}"}
    if kind == "rsi_trough":
        confirmed = {e["known_at"] for e in events if e["kind"] == "rsi_trough"}
        return f.session_date.isin(confirmed), {"kind": "rsi_trough", "rule": "confirmed_causal_rsi_trough"}
    if kind == "rsi_peak":
        confirmed = {e["known_at"] for e in events if e["kind"] == "rsi_peak"}
        return f.session_date.isin(confirmed), {"kind": "rsi_peak", "rule": "confirmed_causal_rsi_peak"}
    if kind == "high_volume":
        mult = float(spec.get("multiplier", spec.get("value", 1.5)))
        mask = (f.volume > mult * f.volume_baseline) & f.volume_baseline.notna()
        return mask.fillna(False), {"kind": "high_volume", "multiplier": mult, "rule": f"volume > {mult} * volume_baseline"}
    if kind in {"supertrend_bearish", "bearish_supertrend"}:
        return (f.supertrend_dir == -1).fillna(False), {"kind": "supertrend_bearish", "rule": "supertrend_dir == -1"}
    if kind in {"supertrend_bullish", "bullish_supertrend"}:
        return (f.supertrend_dir == 1).fillna(False), {"kind": "supertrend_bullish", "rule": "supertrend_dir == 1"}
    if kind in {"below_cloud", "below_ichimoku_cloud"}:
        mask = (f.close < f.cloud_bottom) & f.cloud_bottom.notna()
        return mask.fillna(False), {"kind": "below_cloud", "rule": "close < cloud_bottom"}
    if kind in {"above_cloud", "above_ichimoku_cloud"}:
        mask = (f.close > f.cloud_top) & f.cloud_top.notna()
        return mask.fillna(False), {"kind": "above_cloud", "rule": "close > cloud_top"}
    if kind == "macd_bullish_cross":
        diff = f.macd - f.macd_signal
        mask = (diff > 0) & (diff.shift() <= 0)
        return mask.fillna(False), {"kind": "macd_bullish_cross", "rule": "macd crosses above macd_signal"}
    if kind == "macd_bearish_cross":
        diff = f.macd - f.macd_signal
        mask = (diff < 0) & (diff.shift() >= 0)
        return mask.fillna(False), {"kind": "macd_bearish_cross", "rule": "macd crosses below macd_signal"}

    # Generic numeric comparison against any existing indicator column
    if "indicator" in spec and spec["indicator"] in f.columns and "op" in spec and "value" in spec:
        col = f[spec["indicator"]]
        val = float(spec["value"])
        op = spec["op"]
        if op in {"<=", "lte"}:
            mask = (col <= val).fillna(False)
        elif op in {"<", "lt"}:
            mask = (col < val).fillna(False)
        elif op in {">=", "gte"}:
            mask = (col >= val).fillna(False)
        else:
            mask = (col > val).fillna(False)
        return pd.Series(mask, index=idx), {"kind": kind, "indicator": spec["indicator"], "op": op, "value": val}

    raise UnsupportedAnalysisError(f"Bu analiz koşulu desteklenmiyor: {kind}")


def analyze_conditional_events(
    f: pd.DataFrame,
    events: list[dict],
    start: str,
    *,
    conditions: list[Any],
    horizons: list[int] = (5, 10, 20),
    cluster_consecutive: bool = True,
    cluster_gap_days: int = 1,
    success_return_threshold: float = 0.0,
    periods: list[Any] | None = None,
    end: str | None = None,
) -> dict[str, Any]:
    """Detect clustered compound technical events and compare fixed-horizon returns against unconditional base rates.

    `end` (optional) is the last allowed event date; forward returns still use prices up to the cutoff."""
    if not conditions:
        raise UnsupportedAnalysisError("En az bir teknik koşul belirtilmelidir.")
    norm_horizons = sorted({int(h) for h in horizons if int(h) > 0})
    if not norm_horizons:
        raise UnsupportedAnalysisError("En az bir pozitif işlem günü ufku belirtilmelidir.")

    in_window = f.session_date >= start
    if end:
        in_window &= f.session_date <= str(end)[:10]
    combined = in_window.copy()
    normalized_conditions: list[dict[str, Any]] = []
    for cond in conditions:
        mask, norm = evaluate_condition_mask(f, events, cond)
        combined &= mask
        normalized_conditions.append(norm)

    raw_indices = [int(i) for i in f.index[combined]]

    clusters: list[list[int]] = []
    if cluster_consecutive:
        for idx in raw_indices:
            if not clusters or (idx - clusters[-1][-1]) > cluster_gap_days:
                clusters.append([idx])
            else:
                clusters[-1].append(idx)
    else:
        clusters = [[idx] for idx in raw_indices]

    event_rows: list[dict[str, Any]] = []
    for group in clusters:
        i = group[0]
        row = f.iloc[i]
        fwd: dict[str, dict[str, Any]] = {}
        for h in norm_horizons:
            if i + h < len(f):
                end_close = float(f.close.iloc[i + h])
                ret = float(end_close / float(row.close) - 1.0)
                fwd[str(h)] = {
                    "target_date": str(f.session_date.iloc[i + h]),
                    "target_close": round(end_close, 4),
                    "return_pct": round(ret * 100.0, 2),
                    "upward_reversal": bool(ret > success_return_threshold),
                }
            else:
                fwd[str(h)] = {
                    "target_date": None,
                    "target_close": None,
                    "return_pct": None,
                    "upward_reversal": None,
                }
        event_rows.append({
            "event_date": str(row.session_date),
            "cluster_end_date": str(f.session_date.iloc[group[-1]]),
            "cluster_days": len(group),
            "raw_dates": [str(f.session_date.iloc[g]) for g in group],
            "close": round(float(row.close), 4),
            "low": round(float(row.low), 4),
            "bb_lower": round(float(row.bb_lower), 4) if pd.notna(row.bb_lower) else None,
            "rsi_14": round(float(row.rsi), 2) if pd.notna(row.rsi) else None,
            "horizons": fwd,
        })

    window_indices = [int(i) for i in f.index[in_window]]
    horizon_summary = _horizon_statistics(f, event_rows, window_indices, norm_horizons, success_return_threshold)
    any_significant = any(v["statistically_significant"] for v in horizon_summary.values())

    period_results: list[dict[str, Any]] | None = None
    period_comparisons: list[dict[str, Any]] | None = None
    if periods:
        period_results = []
        for spec in _normalize_periods(periods, start):
            p_events = [ev for ev in event_rows if spec["start"] <= ev["event_date"] <= spec["end"]]
            p_window = [
                int(i) for i in f.index[(f.session_date >= spec["start"]) & (f.session_date <= spec["end"])]
            ]
            stats = _horizon_statistics(f, p_events, p_window, norm_horizons, success_return_threshold)
            period_results.append({
                "label": spec["label"],
                "start": spec["start"],
                "end": spec["end"],
                "event_count": len(p_events),
                "event_dates": [ev["event_date"] for ev in p_events],
                "small_sample_warning": len(p_events) < 10,
                "horizons_summary": stats,
            })
        period_comparisons = _compare_periods(period_results, event_rows, norm_horizons)

    recommended_action = "TECHNICAL_REVERSAL_CANDIDATE" if any_significant else ("INVESTIGATE" if len(event_rows) < 10 else "WATCH")
    out = {
        "analysis_type": "conditional_event",
        "conditions": normalized_conditions,
        "cluster_consecutive": cluster_consecutive,
        "cluster_gap_days": cluster_gap_days,
        "success_rule": f"close[t+h] / close[t] - 1 > {success_return_threshold:.4f}",
        "method": {
            "condition_rules": [c.get("rule", c.get("kind")) for c in normalized_conditions],
            "event_merge_rule": (
                f"Koşulu sağlayan ve aralarında en fazla {cluster_gap_days} işlem günü olan ardışık günler tek olay sayılır; "
                "olay tarihi kümenin ilk günüdür."
                if cluster_consecutive else "Her koşul günü ayrı olay sayılır."
            ),
            "forward_return_rule": "Getiri = olay günü kapanışından t+h işlem günü kapanışına; t+h kesim tarihini aşarsa olay o ufukta istatistikten çıkarılır.",
            "base_rate_rule": "Koşulsuz temel oran: aynı dönemdeki tüm işlem günlerinden aynı ufuk ve aynı başarı ölçütüyle hesaplanır.",
            "significance_rule": "İki yönlü kesin binom testi; en az 10 tamamlanmış olay, isabet > temel oran ve p < 0.05 gerekir.",
        },
        "raw_qualifying_days": len(raw_indices),
        "clustered_event_count": len(event_rows),
        "events": event_rows,
        "horizons_summary": horizon_summary,
        "statistically_significant": any_significant,
        "recommended_action": recommended_action,
    }
    if period_results is not None:
        out["periods"] = period_results
        out["period_comparisons"] = period_comparisons
    return out


def _horizon_statistics(
    f: pd.DataFrame,
    event_rows: list[dict[str, Any]],
    window_indices: list[int],
    horizons: list[int],
    success_return_threshold: float,
) -> dict[str, dict[str, Any]]:
    """Fixed-horizon outcome statistics of a set of events versus the unconditional base rate of its window."""
    summary: dict[str, dict[str, Any]] = {}
    for h in horizons:
        hs = str(h)
        completed = [ev for ev in event_rows if ev["horizons"][hs]["return_pct"] is not None]
        successes = sum(1 for ev in completed if ev["horizons"][hs]["upward_reversal"])
        rets = [ev["horizons"][hs]["return_pct"] for ev in completed]
        hit_rate = (successes / len(completed)) if completed else None
        mean_ret = float(np.mean(rets)) if rets else None
        median_ret = float(np.median(rets)) if rets else None

        base_rets = [
            float(f.close.iloc[idx + h] / f.close.iloc[idx] - 1.0)
            for idx in window_indices
            if idx + h < len(f)
        ]
        base_n = len(base_rets)
        base_hits = sum(1 for r in base_rets if r > success_return_threshold)
        base_rate = (base_hits / base_n) if base_n else None
        base_mean_pct = (sum(base_rets) / base_n * 100.0) if base_n else None

        p_greater = _binom_upper_p(successes, len(completed), base_rate) if (completed and base_rate is not None) else None
        p_two = _binom_two_sided_p(successes, len(completed), base_rate) if (completed and base_rate is not None) else None
        lift_pp = ((hit_rate - base_rate) * 100.0) if (hit_rate is not None and base_rate is not None) else None
        sig = bool(
            len(completed) >= 10
            and hit_rate is not None
            and base_rate is not None
            and hit_rate > base_rate
            and p_two is not None
            and p_two < 0.05
        )
        summary[hs] = {
            "completed": len(completed),
            "excluded": len(event_rows) - len(completed),
            "successes": successes,
            "failures": len(completed) - successes,
            "hit_rate_pct": round(hit_rate * 100.0, 2) if hit_rate is not None else None,
            "mean_return_pct": round(mean_ret, 2) if mean_ret is not None else None,
            "median_return_pct": round(median_ret, 2) if median_ret is not None else None,
            "unconditional_base_n": base_n,
            "unconditional_base_rate_pct": round(base_rate * 100.0, 2) if base_rate is not None else None,
            "unconditional_mean_return_pct": round(base_mean_pct, 2) if base_mean_pct is not None else None,
            "lift_vs_base_pp": round(lift_pp, 2) if lift_pp is not None else None,
            "binomial_p_value_greater": round(p_greater, 4) if p_greater is not None else None,
            "binomial_p_value_two_sided": round(p_two, 4) if p_two is not None else None,
            "small_sample": len(completed) < 30,
            "statistically_significant": sig,
        }
    return summary


def _normalize_periods(periods: list[Any], default_start: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for i, p in enumerate(periods):
        if isinstance(p, (list, tuple)) and len(p) == 2:
            p = {"start": p[0], "end": p[1]}
        if not isinstance(p, dict) or not p.get("end"):
            raise UnsupportedAnalysisError(f"Dönem tanımı geçersiz: {p!r}. Beklenen: {{'start': 'YYYY-MM-DD', 'end': 'YYYY-MM-DD'}}")
        p_start = str(p.get("start") or default_start)[:10]
        p_end = str(p["end"])[:10]
        if p_start > p_end:
            raise UnsupportedAnalysisError(f"Dönem başlangıcı bitişten sonra: {p_start} > {p_end}")
        out.append({"label": f"{p_start}..{p_end}", "start": p_start, "end": p_end})
    return out


def _permutation_p_value(a: list[float], b: list[float], n_perm: int = 10000, seed: int = 0) -> float | None:
    """Two-sided permutation test on the difference of means (deterministic seed)."""
    if len(a) < 2 or len(b) < 2:
        return None
    pooled = np.asarray(a + b, dtype=float)
    observed = abs(float(np.mean(a)) - float(np.mean(b)))
    rng = np.random.default_rng(seed)
    n_a = len(a)
    hits = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        if abs(float(perm[:n_a].mean()) - float(perm[n_a:].mean())) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def _compare_periods(
    period_results: list[dict[str, Any]],
    event_rows: list[dict[str, Any]],
    horizons: list[int],
) -> list[dict[str, Any]]:
    """Compare the first period (reference) with each later period, per horizon, from separately computed values."""
    if len(period_results) < 2:
        return []
    by_date = {ev["event_date"]: ev for ev in event_rows}
    ref = period_results[0]
    comparisons: list[dict[str, Any]] = []
    for other in period_results[1:]:
        per_h: dict[str, Any] = {}
        for h in horizons:
            hs = str(h)
            a = [by_date[d]["horizons"][hs]["return_pct"] for d in ref["event_dates"] if by_date[d]["horizons"][hs]["return_pct"] is not None]
            b = [by_date[d]["horizons"][hs]["return_pct"] for d in other["event_dates"] if by_date[d]["horizons"][hs]["return_pct"] is not None]
            mean_a = ref["horizons_summary"][hs]["mean_return_pct"]
            mean_b = other["horizons_summary"][hs]["mean_return_pct"]
            if mean_a is None or mean_b is None:
                direction = "NOT_COMPARABLE"
                diff = None
            else:
                diff = round(mean_b - mean_a, 2)
                direction = "LOWER" if diff < 0 else ("HIGHER" if diff > 0 else "EQUAL")
            p = _permutation_p_value(a, b)
            per_h[hs] = {
                "reference_mean_return_pct": mean_a,
                "comparison_mean_return_pct": mean_b,
                "mean_difference_pp": diff,
                "direction_of_mean": direction,
                "permutation_p_value_two_sided": round(p, 4) if p is not None else None,
                "statistically_significant": bool(p is not None and p < 0.05 and min(len(a), len(b)) >= 10),
                "n_reference": len(a),
                "n_comparison": len(b),
            }
        comparisons.append({
            "reference_period": ref["label"],
            "comparison_period": other["label"],
            "by_horizon": per_h,
            "interpretation_rule": (
                "'Zayıfladı' yalnızca karşılaştırma dönemi ortalaması referanstan düşükse (direction_of_mean=LOWER) söylenebilir; "
                "istatistiksel olarak anlamlı değilse 'anlamlı bir zayıflama gösterilemedi' denmelidir. EQUAL ise değişim yoktur."
            ),
        })
    return comparisons


def detect_divergence_events(
    f: pd.DataFrame,
    start: str,
    *,
    indicator: str = "rsi",
    direction: str = "bearish",
    price_basis: str = "close",
    pivot_left: int = 5,
    pivot_right: int = 5,
    min_peak_separation: int = 5,
    max_peak_separation: int = 60,
    price_tolerance_pct: float = 0.0,
    min_indicator_diff: float = 2.0,
    min_first_indicator: float | None = 50.0,
    horizons: list[int] = (20,),
) -> dict[str, Any]:
    """Algorithmically detect bearish (negative) or bullish (positive) indicator divergences without look-ahead."""
    ind_key = indicator.strip().lower()
    dir_key = direction.strip().lower()
    basis_key = price_basis.strip().lower()
    if ind_key not in {"rsi", "macd", "macd_hist"}:
        raise UnsupportedAnalysisError(f"Uyumsuzluk için desteklenmeyen gösterge: {indicator}")
    if dir_key not in {"bearish", "bullish", "negative", "positive"}:
        raise UnsupportedAnalysisError(f"Desteklenmeyen uyumsuzluk yönü: {direction}")
    is_bearish = dir_key in {"bearish", "negative"}
    if basis_key not in {"close", "high", "low"}:
        raise UnsupportedAnalysisError(f"Desteklenmeyen fiyat bazı: {price_basis}")
    if pivot_left < 1 or pivot_right < 1:
        raise ValueError("pivot_left and pivot_right must be >= 1")
    norm_horizons = sorted({int(h) for h in horizons if int(h) > 0})
    if not norm_horizons:
        norm_horizons = [20]

    price_s = f[basis_key]
    ind_s = f[ind_key]

    # Causal local pivot detection: pivot at index i is confirmed at index i + pivot_right
    pivot_indices: list[int] = []
    for i in range(pivot_left, len(f) - pivot_right):
        if str(f.session_date.iloc[i]) < start:
            continue
        win = price_s.iloc[i - pivot_left : i + pivot_right + 1]
        if win.isna().any() or pd.isna(ind_s.iloc[i]):
            continue
        val = float(price_s.iloc[i])
        if is_bearish:
            is_ext = (val == float(win.max())) and (val > float(price_s.iloc[i - 1]))
        else:
            is_ext = (val == float(win.min())) and (val < float(price_s.iloc[i - 1]))
        if not is_ext:
            continue
        if pivot_indices and (i - pivot_indices[-1]) <= pivot_right and val == float(price_s.iloc[pivot_indices[-1]]):
            continue
        pivot_indices.append(i)

    candidates: list[dict[str, Any]] = []
    divergence_peak2_map: dict[int, dict[str, Any]] = {}
    tol = max(0.0, float(price_tolerance_pct)) / 100.0

    for idx_b, p2 in enumerate(pivot_indices):
        matched = None
        for p1 in reversed(pivot_indices[:idx_b]):
            sep = p2 - p1
            if sep < min_peak_separation:
                continue
            if sep > max_peak_separation:
                break
            between = price_s.iloc[p1 + 1 : p2]
            pr1, pr2 = float(price_s.iloc[p1]), float(price_s.iloc[p2])
            if not between.empty:
                if is_bearish and float(between.max()) > max(pr1, pr2):
                    continue
                if (not is_bearish) and float(between.min()) < min(pr1, pr2):
                    continue
            iv1, iv2 = float(ind_s.iloc[p1]), float(ind_s.iloc[p2])
            if is_bearish:
                price_ok = pr2 >= pr1 * (1.0 - tol)
                ind_ok = (iv1 - iv2) >= min_indicator_diff
                first_ok = (min_first_indicator is None) or (iv1 >= float(min_first_indicator))
            else:
                price_ok = pr2 <= pr1 * (1.0 + tol)
                ind_ok = (iv2 - iv1) >= min_indicator_diff
                first_ok = (min_first_indicator is None) or (iv1 <= float(min_first_indicator))
            if price_ok and ind_ok and first_ok:
                matched = (p1, p2, pr1, pr2, iv1, iv2, sep)
                break
        if matched is not None:
            p1, p2, pr1, pr2, iv1, iv2, sep = matched
            conf_idx = p2 + pivot_right
            fwd_peak: dict[str, dict[str, Any]] = {}
            fwd_conf: dict[str, dict[str, Any]] = {}
            for h in norm_horizons:
                hs = str(h)
                if p2 + h < len(f):
                    r_p = float(f.close.iloc[p2 + h] / f.close.iloc[p2] - 1.0) * 100.0
                    fwd_peak[hs] = {
                        "target_date": str(f.session_date.iloc[p2 + h]),
                        "return_pct": round(r_p, 2),
                    }
                else:
                    fwd_peak[hs] = {"target_date": None, "return_pct": None}
                if conf_idx + h < len(f):
                    r_c = float(f.close.iloc[conf_idx + h] / f.close.iloc[conf_idx] - 1.0) * 100.0
                    fwd_conf[hs] = {
                        "target_date": str(f.session_date.iloc[conf_idx + h]),
                        "return_pct": round(r_c, 2),
                    }
                else:
                    fwd_conf[hs] = {"target_date": None, "return_pct": None}
            item = {
                "peak1_date": str(f.session_date.iloc[p1]),
                "peak1_price": round(pr1, 4),
                "peak1_indicator": round(iv1, 2),
                "peak2_date": str(f.session_date.iloc[p2]),
                "peak2_price": round(pr2, 4),
                "peak2_indicator": round(iv2, 2),
                "confirmed_at": str(f.session_date.iloc[conf_idx]),
                "bars_between_peaks": sep,
                "price_change_pct": round((pr2 / pr1 - 1.0) * 100.0, 2),
                "indicator_change": round(iv2 - iv1, 2),
                "forward_returns_from_peak": fwd_peak,
                "forward_returns_from_confirmation": fwd_conf,
            }
            candidates.append(item)
            divergence_peak2_map[p2] = item

    # Inspect the top 5 extreme pivots in the window (general, stock- and date-agnostic)
    ranked_pivots = sorted(
        pivot_indices,
        key=lambda i: float(price_s.iloc[i]),
        reverse=is_bearish,
    )[:5]
    major_peaks: list[dict[str, Any]] = []
    for p in ranked_pivots:
        pos = pivot_indices.index(p)
        prior_p = pivot_indices[pos - 1] if pos > 0 else None
        pr = float(price_s.iloc[p])
        iv = float(ind_s.iloc[p])
        # Check intra-impulse indicator extreme in the 10 bars preceding p
        imp_start = max(0, p - 10)
        imp_slice = ind_s.iloc[imp_start:p]
        imp_info = None
        if not imp_slice.dropna().empty:
            imp_idx = int(imp_slice.idxmax() if is_bearish else imp_slice.idxmin())
            imp_val = float(ind_s.iloc[imp_idx])
            imp_price = float(price_s.iloc[imp_idx])
            imp_info = {
                "date": str(f.session_date.iloc[imp_idx]),
                "price": round(imp_price, 4),
                "indicator": round(imp_val, 2),
                "bars_before_peak": p - imp_idx,
                "indicator_diff_to_peak": round(iv - imp_val, 2),
            }
        is_div = p in divergence_peak2_map
        if is_div:
            reason = "qualifies_under_defined_pivot_and_threshold_rules"
        elif prior_p is None:
            reason = "no_prior_pivot_in_window"
        else:
            p_pr, p_iv = float(price_s.iloc[prior_p]), float(ind_s.iloc[prior_p])
            if is_bearish and pr < p_pr * (1.0 - tol):
                reason = "price_made_lower_high_vs_prior_pivot"
            elif (not is_bearish) and pr > p_pr * (1.0 + tol):
                reason = "price_made_higher_low_vs_prior_pivot"
            elif is_bearish and iv >= p_iv:
                reason = "indicator_also_made_higher_high_vs_prior_pivot"
            elif (not is_bearish) and iv <= p_iv:
                reason = "indicator_also_made_lower_low_vs_prior_pivot"
            elif (p - prior_p) > max_peak_separation:
                reason = "exceeds_max_peak_separation"
            else:
                reason = "indicator_difference_below_threshold"
        major_peaks.append({
            "date": str(f.session_date.iloc[p]),
            "price": round(pr, 4),
            "high": round(float(f.high.iloc[p]), 4),
            "close": round(float(f.close.iloc[p]), 4),
            "indicator": round(iv, 2),
            "confirmed_at": str(f.session_date.iloc[p + pivot_right]),
            "prior_pivot_date": str(f.session_date.iloc[prior_p]) if prior_p is not None else None,
            "prior_pivot_price": round(float(price_s.iloc[prior_p]), 4) if prior_p is not None else None,
            "prior_pivot_indicator": round(float(ind_s.iloc[prior_p]), 2) if prior_p is not None else None,
            "intra_impulse_indicator_extreme": imp_info,
            "is_divergence_candidate": is_div,
            "status_reason": reason,
        })

    in_window = [int(i) for i in f.index[f.session_date >= start]]
    horizons_summary: dict[str, dict[str, Any]] = {}
    any_sig = False
    for h in norm_horizons:
        hs = str(h)
        peak_rets = [c["forward_returns_from_peak"][hs]["return_pct"] for c in candidates if c["forward_returns_from_peak"][hs]["return_pct"] is not None]
        conf_rets = [c["forward_returns_from_confirmation"][hs]["return_pct"] for c in candidates if c["forward_returns_from_confirmation"][hs]["return_pct"] is not None]
        # Bearish divergence "expected direction" is negative forward return; bullish is positive
        hits_peak = sum(1 for r in peak_rets if (r < 0 if is_bearish else r > 0))
        hits_conf = sum(1 for r in conf_rets if (r < 0 if is_bearish else r > 0))

        base_rets = [float(f.close.iloc[idx + h] / f.close.iloc[idx] - 1.0) * 100.0 for idx in in_window if idx + h < len(f)]
        base_n = len(base_rets)
        base_hits = sum(1 for r in base_rets if (r < 0 if is_bearish else r > 0))
        base_rate = (base_hits / base_n) if base_n else None
        conf_rate = (hits_conf / len(conf_rets)) if conf_rets else None
        p_two = _binom_two_sided_p(hits_conf, len(conf_rets), base_rate) if (conf_rets and base_rate is not None) else None
        sig = bool(len(conf_rets) >= 10 and conf_rate is not None and base_rate is not None and conf_rate > base_rate and p_two is not None and p_two < 0.05)
        if sig:
            any_sig = True

        horizons_summary[hs] = {
            "completed_from_peak": len(peak_rets),
            "mean_return_from_peak_pct": round(sum(peak_rets) / len(peak_rets), 2) if peak_rets else None,
            "direction_hits_from_peak": hits_peak,
            "completed_from_confirmation": len(conf_rets),
            "mean_return_from_confirmation_pct": round(sum(conf_rets) / len(conf_rets), 2) if conf_rets else None,
            "direction_hits_from_confirmation": hits_conf,
            "hit_rate_from_confirmation_pct": round(conf_rate * 100.0, 2) if conf_rate is not None else None,
            "unconditional_base_direction_rate_pct": round(base_rate * 100.0, 2) if base_rate is not None else None,
            "unconditional_mean_return_pct": round(sum(base_rets) / base_n, 2) if base_n else None,
            "binomial_p_value_two_sided": round(p_two, 4) if p_two is not None else None,
            "small_sample": len(conf_rets) < 30,
            "statistically_significant": sig,
        }

    recommended_action = "TECHNICAL_REVERSAL_CANDIDATE" if any_sig else ("INVESTIGATE" if len(candidates) < 10 else "WATCH")
    return {
        "analysis_type": "indicator_divergence",
        "definition": {
            "indicator": ind_key,
            "direction": "bearish" if is_bearish else "bullish",
            "price_basis": basis_key,
            "pivot_left_bars": pivot_left,
            "pivot_right_bars": pivot_right,
            "min_peak_separation_bars": min_peak_separation,
            "max_peak_separation_bars": max_peak_separation,
            "price_tolerance_pct": price_tolerance_pct,
            "min_indicator_diff": min_indicator_diff,
            "min_first_indicator": min_first_indicator,
            "horizons": norm_horizons,
            "causal_confirmation": f"peak_index + {pivot_right} trading sessions (no look-ahead)",
        },
        "total_pivots_detected": len(pivot_indices),
        "candidate_count": len(candidates),
        "candidates": candidates,
        "major_peaks": major_peaks,
        "horizons_summary": horizons_summary,
        "statistically_significant": any_sig,
        "recommended_action": recommended_action,
    }
