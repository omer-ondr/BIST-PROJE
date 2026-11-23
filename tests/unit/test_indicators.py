import numpy as np
import pandas as pd
import pytest

from bist_harness.analytics.indicators import indicator_frame


def bars(n=110):
    c = np.arange(1., n + 1) + 10
    return pd.DataFrame(dict(session_date=pd.bdate_range("2024-01-01", periods=n).strftime("%Y-%m-%d"),
                             high=c+1, low=c-1, close=c, volume=100.))


def test_known_indicator_values():
    f = indicator_frame(bars(), {})
    assert f.sma.iloc[19] == 20.5
    assert f.atr.iloc[13] == 2
    assert f.rsi.iloc[14] == 100
    assert f.bb_upper.iloc[19] == pytest.approx(20.5 + 2 * np.sqrt(33.25))


def test_prefix_invariance():
    b = bars()
    pd.testing.assert_frame_equal(indicator_frame(b[:85], {}), indicator_frame(b, {})[:85])


def test_ichimoku_no_future_read():
    f = indicator_frame(bars(), {})
    assert f.cloud_b.iloc[:77].isna().all()
    assert f.cloud_b.iloc[77] == (11 + 62) / 2
