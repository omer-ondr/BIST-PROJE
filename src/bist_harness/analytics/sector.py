import pandas as pd


def rolling_returns(prices, horizon):
    # Require every XIST close in the window for every peer.
    valid = prices.notna().rolling(horizon+1).sum().eq(horizon+1).all(axis=1)
    return prices.pct_change(horizon, fill_method=None).where(valid, axis=0)


def gaps(returns, basis):
    if basis == "inclusive":
        return returns.sub(returns.median(axis=1), axis=0)
    if basis != "peers":
        raise ValueError("median_basis must be peers or inclusive")
    return pd.DataFrame({k: returns[k] - returns.drop(columns=k).median(axis=1) for k in returns})


def rank(prices, horizon, basis):
    return 100 * gaps(rolling_returns(prices, horizon), basis)


def sector_study(prices, start, cfg, small):
    basis, horizon = cfg["median_basis"], cfg["horizon"]
    if prices.shape[1] < (3 if basis == "peers" else 2):
        return {"warnings":["INSUFFICIENT_PEERS"], "ranking":[], "history":{}}
    trailing = rolling_returns(prices, horizon)
    gap = 100*gaps(trailing, basis)
    sector = trailing.median(axis=1)
    latest = gap.iloc[-1].dropna().sort_values()
    warnings = [] if len(latest) else ["INCOMPLETE_LATEST_WINDOW"]
    ranking = [dict(ticker=k, gap_pp=float(v), return_pct=float(100*trailing[k].iloc[-1]),
                    reference_pct=float(100*trailing[k].iloc[-1]-v)) for k,v in latest.items()]
    # Event days can overlap. Evaluate the most lagging stock(s) each day.
    signal = gap.eq(gap.min(axis=1), axis=0) & gap.le(-cfg["min_gap_pp"])
    signal = signal.mul(sector.gt(cfg["min_sector_return"]), axis=0)
    signal.loc[signal.index < start] = False
    history = {}
    for h in cfg["forward_sessions"]:
        forward = 100*gaps(rolling_returns(prices,h).shift(-h), basis)
        events = []
        for k in prices:
            for day in signal.index[signal[k]]:
                val = forward.at[day,k]
                events.append(dict(date=day, ticker=k, gap_pp=float(gap.at[day,k]),
                                   forward_excess_pp=None if pd.isna(val) else float(val)))
        completed = [e for e in events if e["forward_excess_pp"] is not None]
        failures = [e for e in completed if e["forward_excess_pp"] < -e["gap_pp"]]
        n = len(completed)
        history[str(h)] = dict(events=len(events), completed=n, excluded=len(events)-n,
                               hits=n-len(failures), hit_rate=(n-len(failures))/n if n else None,
                               small_sample=n<small, false_positive_count=len(failures),
                               failure_examples=failures[:3])
    return dict(ranking=ranking, history=history, latest_qualifies=bool(signal.iloc[-1].any()), warnings=warnings,
                state="INVESTIGATE", assessment="Structural and temporary lag require independent fundamental and macro evidence.")


def rank_sector_relative_strength(sector, as_of, horizon, members, median_basis):
    from .research import run_research
    response = run_research("sector", dict(sector=sector, as_of=as_of, horizon=horizon,
                                           members=members, median_basis=median_basis))
    return response.model_copy(update={"tool_name": "rank_sector_relative_strength"})
