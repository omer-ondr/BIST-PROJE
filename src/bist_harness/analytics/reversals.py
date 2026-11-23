import pandas as pd

from .indicators import indicator_frame, result
from .support_resistance import level_events, pivots


def events_from_frame(f, tolerance):
    dates = f.session_date
    events = level_events(f, tolerance)

    def emit(mask, kind):
        for i in f.index[mask.fillna(False)]:
            events.append(dict(kind=kind, event_date=dates[i], known_at=dates[i]))

    for band, name in [(f.bb_lower, "lower"), (f.sma, "middle"), (f.bb_upper, "upper")]:
        emit((f.low <= band) & (band <= f.high), "bollinger_"+name+"_touch")
    slope = f.kama.diff()
    for value, name in [(slope, "kama_slope"), (f.close-f.kama, "kama_cross"),
                        (f.supertrend_dir, "supertrend_flip"), (f.tenkan-f.kijun, "tenkan_kijun")]:
        emit((value > 0) & (value.shift() <= 0), name+"_up")
        emit((value < 0) & (value.shift() >= 0), name+"_down")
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
                events.append(dict(kind=kind, event_date=dates[i-2], known_at=dates[i]))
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
        if row.session_date in trough_confirmations and row.volume > 1.5*row.volume_baseline:
            groups.append("confirmed_rsi_trough_high_volume")
        if row.supertrend_dir == -1 and row.close < row.cloud_bottom:
            groups.append("bearish_below_cloud")
        returns = {str(h): float(f.close[i+h]/row.close-1) if i+h < len(f) else None
                   for h in (1, 3, 5, 10)}
        rose = bool((f.close.iloc[i+1:i+6] > row.close).any()) if returns["5"] is not None else None
        cases.append(dict(date=row.session_date, groups=groups, returns=returns, rose_within_5=rose))
    return cases


def summarize(cases):
    summary = {}
    for group in ("all", "confirmed_rsi_trough_high_volume", "bearish_below_cloud"):
        selected = [c for c in cases if group in c["groups"]]
        eligible = [c for c in selected if c["rose_within_5"] is not None]
        successes = sum(c["rose_within_5"] for c in eligible)
        horizons = {}
        for h in ("1", "3", "5", "10"):
            values = [c["returns"][h] for c in selected if c["returns"][h] is not None]
            horizons[h] = dict(n=len(values), excluded=len(selected)-len(values),
                               mean_return=sum(values)/len(values) if values else None)
        summary[group] = dict(touches=len(selected), successes=successes, failures=len(eligible)-successes,
                              excluded_5=len(selected)-len(eligible), small_sample=len(eligible)<30,
                              horizons=horizons)
    return summary
