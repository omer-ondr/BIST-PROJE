import json

import numpy as np
import pandas as pd

from bist_harness.schemas import ToolResult


def result(name, payload, config, series):
    return ToolResult(tool_name=name, arguments=config, payload=payload, status="SUCCESS",
                      source_ids=series.attrs.get("source_ids", []), warnings=series.attrs.get("warnings", []))


def price_frame(series, config):
    basis = config.get("basis", "provider")
    if basis not in {"provider", "adjusted"}:
        raise ValueError("unknown price basis")
    if "ticker" in series and series.ticker.nunique() != 1:
        raise ValueError("one ticker required")
    prefix = "adjusted_" if basis == "adjusted" else ""
    fields = ["high", "low", "close"]
    f = series[["session_date", *(prefix + k for k in fields), "volume"]].copy()
    f.columns = ["session_date", *fields, "volume"]
    f = f.reset_index(drop=True)
    if f.empty or f.session_date.duplicated().any() or not f.session_date.is_monotonic_increasing:
        raise ValueError("expected unique chronological bars")
    if not np.isfinite(f[fields + ["volume"]]).all().all() or (f[fields] <= 0).any().any():
        raise ValueError("invalid price or volume")
    return f


def wilder(s, n):
    out = pd.Series(np.nan, index=s.index)
    clean = s.dropna()
    if len(clean) >= n:
        seed = clean.index[n-1]
        seeded = pd.concat([pd.Series([clean.iloc[:n].mean()], index=[seed]), clean.iloc[n:]])
        out.loc[seeded.index] = seeded.ewm(alpha=1/n, adjust=False).mean()
    return out


def indicator_frame(series, config):
    f = price_frame(series, config)
    c, h, l = f.close, f.high, f.low
    f["sma"] = c.rolling(20).mean()
    f["ema"] = c.ewm(span=20, adjust=False, min_periods=20).mean()
    std = c.rolling(20).std(ddof=0)
    f["bb_upper"], f["bb_lower"] = f.sma + 2*std, f.sma - 2*std
    d = c.diff()
    up, down = wilder(d.clip(lower=0), 14), wilder(-d.clip(upper=0), 14)
    f["rsi"] = (100 * up / (up + down)).mask((up + down) == 0, 50)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    f["atr"] = wilder(tr, 14)
    f["macd"] = c.ewm(span=12, adjust=False, min_periods=12).mean() - c.ewm(span=26, adjust=False, min_periods=26).mean()
    f["macd_signal"] = f.macd.ewm(span=9, adjust=False, min_periods=9).mean()
    f["macd_hist"] = f.macd - f.macd_signal
    noise = d.abs().rolling(10).sum()
    er = (c.diff(10).abs() / noise).mask(noise == 0, 0)
    smoothing = (er * (2/3 - 2/31) + 2/31)**2
    kama = np.full(len(f), np.nan)
    if len(f) >= 10:
        kama[9] = c.iloc[:10].mean()
    for i in range(10, len(f)):
        kama[i] = kama[i-1] + smoothing[i] * (c[i] - kama[i-1])
    f["kama"] = kama
    def midpoint(n):
        return (h.rolling(n).max() + l.rolling(n).min()) / 2
    f["tenkan"], f["kijun"] = midpoint(9), midpoint(26)
    f["cloud_a"] = ((f.tenkan + f.kijun)/2).shift(26)
    f["cloud_b"] = midpoint(52).shift(26)
    f["cloud_top"] = f[["cloud_a","cloud_b"]].max(axis=1, skipna=False)
    f["cloud_bottom"] = f[["cloud_a","cloud_b"]].min(axis=1, skipna=False)
    width = 3*wilder(tr, 10)
    upper, lower = ((h+l)/2 + width).to_numpy(copy=True), ((h+l)/2 - width).to_numpy(copy=True)
    trend = np.full(len(f), np.nan)
    for i in range(9, len(f)):
        if i == 9:
            trend[i] = -1
            continue
        if c[i-1] <= upper[i-1]:
            upper[i] = min(upper[i], upper[i-1])
        if c[i-1] >= lower[i-1]:
            lower[i] = max(lower[i], lower[i-1])
        trend[i] = (1 if c[i] > upper[i] else -1) if trend[i-1] < 0 else (-1 if c[i] < lower[i] else 1)
    f["supertrend_dir"] = trend
    f["supertrend"] = np.where(trend == 1, lower, upper)
    f["volume_baseline"] = f.volume.shift().rolling(20).mean()
    return f


def calculate_indicators(series: pd.DataFrame, config: dict) -> ToolResult:
    f = indicator_frame(series, config)
    return result("calculate_indicators", json.loads(f.to_json(orient="records")), config, series)
