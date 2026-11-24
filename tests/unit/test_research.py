import pandas as pd
import pytest

from bist_harness.analytics.sector import rank, sector_study
from bist_harness.analytics.fundamental_reaction import returns_after_open
from bist_harness.analytics.calendar_patterns import weekday_study


def test_target_excluded_from_peers():
    frame = pd.DataFrame({"A":[100,105], "B":[100,110], "C":[100,120]})
    assert rank(frame, 1, "peers").iloc[-1]["A"] == pytest.approx(-10)


def test_single_member_sector_warns():
    report = sector_study(pd.DataFrame({"A":[10,11]}, index=["a","b"]), "a",
                          dict(horizon=1, median_basis="peers"), 30)
    assert "INSUFFICIENT_PEERS" in report["warnings"]


def test_forward_return_unavailable_at_end():
    dates = ["2025-01-03","2025-01-06"]
    close = pd.Series([100., 110.], index=dates)
    assert returns_after_open(close, 100., dates[-1], 2) is None


def test_event_horizons_use_sessions():
    dates = ["2025-01-03","2025-01-06"]
    close = pd.Series([105., 110.], index=dates)
    assert returns_after_open(close, 100., dates[0], 2) == pytest.approx(.10)


def test_weekday_baseline_and_cost():
    dates = pd.bdate_range("2025-01-03", periods=6).strftime("%Y-%m-%d")
    close = pd.Series([100,99,98,97,100,101], index=dates)
    opens = close.copy()
    opens.iloc[-2] = 98
    r = weekday_study(close, opens, dates[1], "2026-01-01", 10, 30)["in_sample"]
    assert r["occurrences"] == r["signals"] == 1
    assert r["mean_net"] == pytest.approx(101*.999/(98*1.001)-1)
