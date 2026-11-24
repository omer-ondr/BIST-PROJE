import hashlib
import json
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

from ..data.calendar import session_dates
from ..data.manifest import load_snapshot
from ..data.market import get_index_history, get_stock_history
from ..schemas import BacktestResult
from .engine import simulate
from .metrics import performance
from .strategies import signals


@lru_cache(maxsize=32)
def _history(symbol, since, stop, index):
    res = (get_index_history if index else get_stock_history)(symbol,since,stop)
    if res.status != "SUCCESS":
        return None, None, [str(res.payload)]
    frame, manifest = load_snapshot(Path(res.payload["manifest"]))
    if not index:
        frame = frame[frame.tradable]
    return frame.set_index("session_date"), manifest["sha256"], list(res.warnings)


def _buy_hold(opens, closes, rate):
    # Identical start/end dates for all assets; no substitution of later quotes.
    first, last = opens.iloc[0], closes.iloc[-1]
    if first.isna().any() or last.isna().any():
        return None
    return float((last/first*(1-rate)/(1+rate)).mean()-1)


def run_backtest(strategy_spec: dict, universe: list[str], start: str, end: str) -> BacktestResult:
    return _run(strategy_spec, universe, start, end, start)


def _run(spec, universe, start, end, history_start, snapshot_end=None):
    variant = spec["variant"]
    cost = float(spec.get("cost_bps",10))
    initial = float(spec.get("initial_cash",100000))
    if not universe or len(set(universe)) != len(universe):
        raise ValueError("expected unique portfolio members")
    since = (date.fromisoformat(history_start)-timedelta(days=60)).isoformat()
    stop = (date.fromisoformat(end)+timedelta(days=1)).isoformat()
    source_stop = (date.fromisoformat(snapshot_end or end)+timedelta(days=1)).isoformat()
    dates = session_dates(since,stop)
    opens = pd.DataFrame(index=dates)
    closes = opens.copy()
    sources, warnings = {}, {}
    market_index = spec.get("benchmark","XU100.IS")
    sector_index = spec.get("sector_index","XTCRT.IS")
    for symbol in [*universe,market_index,sector_index]:
        index = symbol in (market_index,sector_index)
        f, digest, notices = _history(symbol,since,source_stop,index)
        warnings[symbol] = notices
        if f is None and not index:
            raise ValueError(f"{symbol}: {notices}")
        sources[symbol] = digest
        opens[symbol] = f.open if f is not None else float("nan")
        closes[symbol] = f.close if f is not None else float("nan")
    signals_all, valid = signals(closes[universe],variant,spec.get("evidence",[]))
    o,c,s = opens.loc[start:end], closes.loc[start:end], signals_all.loc[start:end]
    if o.empty:
        raise ValueError("period has no sessions")
    trades, curve = simulate(o[universe],c[universe],s,initial,cost)
    m = performance([initial,*(p["equity"] for p in curve)],trades)
    count = int(valid.loc[start:end].sum().sum())
    m.update(covered_symbol_sessions=count, possible_symbol_sessions=len(s)*len(universe),
             signal_count=int(s.sum().sum()), pending_at_end=len(curve[-1]["pending_after_close"]))
    for key,symbols in [("buy_hold",universe),("market",[market_index]),("sector",[sector_index])]:
        value = _buy_hold(o[symbols],c[symbols],cost/10000)
        m[key+"_return"] = value
        m[key+"_difference"] = m["total_return"]-value if value is not None and count else None
    return BacktestResult(metrics=m,events=trades,positions=curve,
                          cost_config=dict(variant=variant, per_leg_bps=cost, initial_cash=initial,
                                           universe=universe, sources=sources, warnings=warnings,
                                           evidence_ids=sorted({r["source_id"] for r in spec.get("evidence",[])})),
                          period=(start+"T00:00:00+03:00",end+"T23:59:59+03:00"),
                          benchmark_ids=["equal_weight_buy_hold",market_index,sector_index])


def run_suite(config_path, output):
    raw = Path(config_path).read_bytes()
    cfg = yaml.safe_load(raw)
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    start, end, universe = cfg["start"],cfg["end"],cfg["universe"]
    folds = [d for d in cfg["evaluation_starts"] if start<d<=end]
    if folds != sorted(set(folds)):
        raise ValueError("folds must be chronological and unique")
    summary = dict(config_sha256=hashlib.sha256(raw).hexdigest(), full={}, sensitivity={}, walk_forward={})
    for variant in cfg["variants"]:
        spec = dict(cfg,variant=variant)
        full = _run(spec,universe,start,end,start)
        (output/f"{variant}.json").write_text(full.model_dump_json(indent=2),encoding="utf-8")
        summary["full"][variant] = full.metrics
        summary["sensitivity"][variant] = {}
        for bps in cfg["sensitivity_bps"]:
            r = full if bps==cfg["cost_bps"] else _run(dict(spec,cost_bps=bps),universe,start,end,start)
            summary["sensitivity"][variant][str(bps)] = r.metrics["total_return"] if r.metrics["covered_symbol_sessions"] else None
        summary["walk_forward"][variant] = []
        for i,day in enumerate(folds):
            last = (date.fromisoformat(folds[i+1])-timedelta(days=1)).isoformat() if i+1<len(folds) else end
            r = _run(spec,universe,day,last,start,end)
            summary["walk_forward"][variant].append(dict(history_start=start,evaluation_start=day,
                                                         evaluation_end=last,metrics=r.metrics))
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    return summary
