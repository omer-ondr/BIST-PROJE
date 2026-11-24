import pandas as pd
import pytest

from bist_harness.backtest.engine import simulate
from bist_harness.backtest.metrics import performance
from bist_harness.backtest.strategies import signals


def inputs():
    dates = ["2025-01-02","2025-01-03","2025-01-06"]
    opens = pd.DataFrame({"A":[1,10,20],"B":[2,20,40]},index=dates)
    return opens, opens.copy(), opens.lt(0)


def test_signal_executes_next_session():
    o,c,s = inputs()
    s.iloc[0,0] = True
    c.iloc[1,0] = 12
    trades, curve = simulate(o,c,s,100,0)
    assert len(trades) == 1
    assert trades[0]["entry"] == 10 and trades[0]["signal_date"] == s.index[0]
    assert curve[-1]["equity"] == pytest.approx(120)


def test_costs_both_sides():
    o,c,s = inputs()
    s.iloc[0,0] = True
    t,curve = simulate(o,c,s,100,100)
    assert curve[-1]["equity"] == pytest.approx(100*.99/1.01)
    assert t[0]["fees"] == pytest.approx(2/1.01)


def test_capital_not_reused():
    o,c,s = inputs()
    s.iloc[0] = True
    trades,curve = simulate(o,c,s,100,10)
    assert [t["budget"] for t in trades] == [50,50]
    assert curve[1]["cash_after_entries"] == pytest.approx(0)


def test_missing_open_delays_execution():
    o,c,s = inputs()
    s.iloc[0,0] = True
    o.iloc[1,0] = float("nan")
    trades,_ = simulate(o,c,s,100,0)
    assert trades[0]["session"] == s.index[2]


def test_drawdown_known_curve():
    m = performance([100,120,90,110],[])
    assert m["max_drawdown"] == pytest.approx(-.25)
    assert m["total_return"] == pytest.approx(.10)


def test_future_context_not_used():
    idx = pd.bdate_range("2024-01-01",periods=25).strftime("%Y-%m-%d")
    close = pd.DataFrame({"A":range(100,125),"B":range(100,150,2),"C":range(100,175,3)}, index=idx)
    evidence = [dict(layer=layer,ticker="A",available_at=idx[-1],expires_on=idx[-1],passes=True,verified=True,source_id="fixture")
                for layer in ("fundamental","macro","context")]
    s,coverage = signals(close,"S-E",evidence)
    assert not s.iloc[:-1].any().any()
    assert s.iloc[-1]["A"] and coverage.iloc[-1]["A"]
    evidence[-1]["verified"] = False
    with pytest.raises(ValueError, match="verified"):
        signals(close,"S-E",evidence)
