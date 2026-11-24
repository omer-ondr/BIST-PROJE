import math

import pandas as pd


def simulate(opens, closes, signals, initial_cash, cost_bps):
    """Next eligible open to same-day close, with fixed equal cash reservations."""
    if not (math.isfinite(initial_cash) and initial_cash>0 and 0<=cost_bps<10000):
        raise ValueError("invalid cash or per-leg cost")
    if not all(f.index.equals(opens.index) and f.columns.equals(opens.columns)
               for f in (closes, signals)):
        raise ValueError("unaligned prices or signals")
    if not opens.index.is_unique or not opens.index.is_monotonic_increasing:
        raise ValueError("sessions must be unique and ordered")
    cash, rate = float(initial_cash), cost_bps/10000
    pending, trades, curve = {}, [], []
    for day in opens.index:
        budgets = cash/len(pending) if pending else 0.
        entries, proceeds = 0., 0.
        for ticker, signal_day in list(pending.items()):
            entry = opens.at[day,ticker]
            if pd.isna(entry):
                continue
            exit_price = closes.at[day,ticker]
            if not all(math.isfinite(x) and x>0 for x in (entry, exit_price)):
                raise ValueError(f"unpriceable execution: {ticker} {day}")
            units = budgets/(entry*(1+rate))
            net_exit = units*exit_price*(1-rate)
            entries += budgets
            proceeds += net_exit
            trades.append(dict(ticker=ticker, session=day, signal_date=signal_day,
                               entry=float(entry), exit=float(exit_price), units=units, budget=budgets,
                               pnl=net_exit-budgets, fees=units*(entry+exit_price)*rate))
            del pending[ticker]
        free = max(0., cash-entries)
        cash = free+proceeds
        for ticker in signals.columns[signals.loc[day].fillna(False)]:
            pending.setdefault(ticker, day)
        curve.append(dict(session=day, equity=cash, cash_after_entries=free,
                          pending_after_close=dict(pending)))
    return trades, curve
