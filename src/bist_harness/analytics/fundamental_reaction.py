import pandas as pd

from ..data.alignment import first_session_open
from ..data.fundamentals import calculate_fundamental_change


def returns_after_open(closes, entry, day, horizon):
    if day not in closes.index or pd.isna(entry) or entry <= 0:
        return None
    i = closes.index.get_loc(day)
    window = closes.iloc[i:i+horizon]
    if len(window) != horizon or window.isna().any():
        return None
    return float(window.iloc[-1]/entry-1)


def reaction_study(publications, prices, ticker, benchmarks, horizons, small):
    rows = []
    stamps = sorted({r["published_at"] for r in publications})
    for stamp in stamps:
        records = [r for r in publications if r["published_at"] == stamp]
        available_so_far = [r for r in publications if r["published_at"] <= stamp]
        day = first_session_open(stamp)
        changes = {}
        for metric in sorted({r["metric"] for r in records}):
            observations = [r for r in records if r["metric"] == metric]
            periods = sorted({r["period"] for r in observations})
            if len(periods) < 2:
                all_obs = [r for r in available_so_far if r["metric"] == metric]
                latest_by_period = {}
                for obs in sorted(all_obs, key=lambda x: (x["period"], x["published_at"])):
                    latest_by_period[obs["period"]] = obs
                all_periods = sorted(latest_by_period)
                if len(all_periods) >= 2:
                    periods = all_periods[-2:]
                    observations = [latest_by_period[p] for p in periods]
            diff = calculate_fundamental_change(observations, periods)
            changes[metric] = diff.payload if diff.status == "SUCCESS" else None
        results = {}
        for h in horizons:
            ret = {}
            for symbol in [ticker,*benchmarks]:
                f = prices[symbol]
                ret[symbol] = returns_after_open(f.close, f.open.get(day), day, h)
            abnormal = {k:ret[ticker]-ret[k] if ret[ticker] is not None and ret[k] is not None else None
                        for k in benchmarks}
            results[str(h)] = dict(returns=ret, abnormal=abnormal)
        margin, debt = changes.get("ebitda_margin"), changes.get("net_debt_ebitda")
        improved = (margin["change"] > 0 and debt["change"] < 0) if margin and debt else None
        rows.append(dict(published_at=stamp, source=records[0]["source_url"], first_open=day,
                         improved=improved, changes=changes, horizons=results))
    comparison = {}
    for label, flag in [("improving", True), ("other", False)]:
        group = [r for r in rows if r["improved"] is flag]
        comparison[label] = {}
        for h in horizons:
            values = [r["horizons"][str(h)]["abnormal"][benchmarks[0]] for r in group]
            valid = [v for v in values if v is not None]
            comparison[label][str(h)] = dict(n=len(valid), mean_excess=sum(valid)/len(valid) if valid else None,
                                             nonpositive=sum(v <= 0 for v in valid))
    warnings = ["PILOT_DISCLOSURES_ONLY"]
    if not all(any(r["improved"] is flag for r in rows) for flag in (True, False)):
        warnings.append("IMPROVEMENT_COMPARISON_UNAVAILABLE")
    incomplete_20 = sum(1 for r in rows if r["horizons"].get("20", {}).get("returns", {}).get(ticker) is None)
    return dict(disclosures=len(rows), events=rows, incomplete_20_count=incomplete_20,
                small_sample=len(rows)<small, comparison=comparison, warnings=warnings)
