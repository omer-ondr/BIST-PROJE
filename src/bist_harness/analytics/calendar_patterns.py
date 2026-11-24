import pandas as pd


def weekday_study(close, opens, start, split, cost_bps, small):
    f = pd.DataFrame(dict(close=close, open=opens, daily=close.pct_change(fill_method=None)))
    f.index = pd.to_datetime(f.index)
    weeks = []
    for _, week in f.groupby(f.index.to_period("W-FRI")):
        if week.index.day_of_week.tolist() != [0,1,2,3,4] or week.isna().any().any():
            continue
        monday, friday = week.index[[0,-1]].strftime("%Y-%m-%d")
        if monday < start or monday < split <= friday:
            continue
        daily = week.daily
        r = week.close.iloc[-1]/week.open.iloc[3]
        fee = cost_bps/10000
        weeks.append(dict(date=friday, signal=bool((daily.iloc[:3]<0).all()),
                          both_up=bool((daily.iloc[3:]>0).all()), gross=float(r-1),
                          net=float(r*(1-fee)/(1+fee)-1)))
    def stats(items):
        signals = [x for x in items if x["signal"]]
        def agg(rows,key,method):
            return float(getattr(pd.Series([x[key] for x in rows]),method)()) if rows else None
        failures = [w["date"] for w in signals if not w["both_up"]]
        return dict(weeks=len(items), signals=len(signals), occurrences=len(signals)-len(failures),
                    failure_count=len(failures), failure_examples=failures[:3], small_sample=len(signals)<small,
                    mean_gross=agg(signals,"gross","mean"), median_gross=agg(signals,"gross","median"),
                    mean_net=agg(signals,"net","mean"), median_net=agg(signals,"net","median"),
                    unconditional_mean_net=agg(items,"net","mean"), unconditional_median_net=agg(items,"net","median"))
    return dict(in_sample=stats([w for w in weeks if w["date"]<split]),
                out_of_sample=stats([w for w in weeks if w["date"]>=split]),
                warnings=["SINGLE_PRESPECIFIED_PATTERN", "MULTIPLE_TESTING_IF_EXTENDED"])
