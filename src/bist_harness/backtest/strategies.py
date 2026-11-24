import pandas as pd

from ..analytics.sector import rolling_returns
from ..data.alignment import instant


def signals(close, variant, evidence):
    """Fixed rules. Values outside evidence coverage are unavailable."""
    variants = ["S-A","S-B","S-C","S-D","S-E"]
    level = variants.index(variant)
    average = close.rolling(20).mean()
    coverage = average.notna()
    signal = close.gt(average)
    if level:
        trailing = rolling_returns(close, 20)
        median = trailing.median(axis=1)
        coverage &= trailing.notna()
        signal &= trailing.lt(median, axis=0).mul(median.gt(0), axis=0)
    for layer in ("fundamental","macro","context")[:max(0,level-1)]:
        known = pd.DataFrame(False,index=close.index,columns=close.columns)
        passed = known.copy()
        # Daily decisions use Istanbul end-of-day. The next open is the earliest fill.
        rows = sorted((r for r in evidence if r["layer"] == layer),
                      key=lambda r:instant(r["available_at"]))
        for row in rows:
            if not row["source_id"] or type(row["passes"]) is not bool:
                raise ValueError("expected sourced boolean evidence")
            if layer == "context" and row.get("verified") is not True:
                raise ValueError("context must be verified before use")
            symbol = row["ticker"]
            columns = list(close.columns) if symbol=="*" else [symbol]
            if symbol!="*" and symbol not in close:
                continue
            after = [instant(d)>=instant(row["available_at"]) for d in close.index]
            # Each release supersedes previous versions, including after expiry.
            known.loc[after,columns] = False
            passed.loc[after,columns] = False
            eligible = [ok and d<=row["expires_on"] for d,ok in zip(close.index,after)]
            known.loc[eligible,columns] = True
            passed.loc[eligible,columns] = row["passes"]
        coverage &= known
        signal &= passed
    return signal & coverage, coverage
