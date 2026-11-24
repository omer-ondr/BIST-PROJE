import math

import numpy as np


def performance(equity, trades):
    values = np.asarray(equity, dtype=float)
    if not len(values) or np.any(values <= 0) or not np.isfinite(values).all():
        raise ValueError("equity must be positive and finite")
    daily = np.diff(values)/values[:-1]
    std = daily.std(ddof=1) if len(daily)>1 else 0
    return dict(total_return=float(values[-1]/values[0]-1),
                max_drawdown=float((values/np.maximum.accumulate(values)-1).min()),
                sharpe=float(math.sqrt(252)*daily.mean()/std) if std>0 else None,
                trades=len(trades), wins=sum(t["pnl"]>0 for t in trades),
                win_rate=sum(t["pnl"]>0 for t in trades)/len(trades) if trades else None,
                fees=sum(t["fees"] for t in trades))
