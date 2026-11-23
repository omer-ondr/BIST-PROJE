import json

from bist_harness.data.calendar import session_dates
from bist_harness.data.manifest import load_snapshot, save_snapshot
from bist_harness.data.market import normalize_history

import pandas as pd
import pytest


def bars():
    return pd.DataFrame({
        "Open": [100., 51.], "High": [104., 53.], "Low": [98., 50.],
        "Close": [102., 52.], "Adj Close": [51., 52.],
        "Volume": [1000, 2000], "Dividends": [0., 0.], "Stock Splits": [0., 2.],
    }, index=pd.to_datetime(["2025-01-02", "2025-01-06"]))


def normalize(frame=None):
    return normalize_history(bars() if frame is None else frame, "FROTO.IS",
                             "2025-01-02", "2025-01-07", currency="TRY")


def test_split_adjustment_consistent():
    rows, warnings = normalize()
    assert rows.iloc[0].adjusted_open == 50.
    assert rows.iloc[0].adjusted_close == 51.
    assert rows.iloc[0].close == 102.
    assert rows.iloc[1].adjusted_close == 52.
    assert rows.iloc[1].stock_splits == 2.


def test_missing_session_not_tradable():
    rows, warnings = normalize()
    assert rows.session_date.tolist() == ["2025-01-02", "2025-01-06"]
    assert "MISSING_SESSION:2025-01-03" in warnings


def test_duplicate_bar_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        normalize(pd.concat([bars(), bars().iloc[:1]]))


def test_empty_provider_placeholder_counts_as_missing_session():
    frame = bars()
    frame.loc[frame.index[0], ["Open", "High", "Low", "Close", "Adj Close"]] = float("nan")
    frame.loc[frame.index[0], "Volume"] = 0
    rows, warnings = normalize(frame)
    assert rows.session_date.tolist() == ["2025-01-06"]
    assert "MISSING_SESSION:2025-01-02" in warnings


@pytest.mark.parametrize("column,value", [("High", 1), ("Close", float("nan")),
                                         ("Volume", -1), ("Adj Close", 0)])
def test_broken_bar_rejected(column, value):
    frame = bars()
    frame.loc[frame.index[0], column] = value
    with pytest.raises(ValueError):
        normalize(frame)


def test_zero_volume_not_tradable():
    frame = bars()
    frame.loc[frame.index[0], "Volume"] = 0
    rows, _ = normalize(frame)
    assert not rows.iloc[0].tradable


def test_off_session_rejected():
    frame = bars()
    frame.index = pd.to_datetime(["2025-01-01", "2025-01-06"])
    with pytest.raises(ValueError, match="session"):
        normalize_history(frame, "FROTO.IS", "2025-01-01", "2025-01-07", currency="TRY")


def test_calendar_holidays_and_half_day():
    assert session_dates("2025-01-01", "2025-01-04") == ["2025-01-02", "2025-01-03"]
    assert session_dates("2026-03-19", "2026-03-24") == ["2026-03-19", "2026-03-23"]


def test_snapshot_roundtrip_and_integrity(tmp_path):
    rows, _ = normalize()
    manifest = save_snapshot(tmp_path, rows, {"ticker": "FROTO.IS"})
    loaded, metadata = load_snapshot(manifest)
    pd.testing.assert_frame_equal(loaded, rows)
    assert metadata["metadata"]["ticker"] == "FROTO.IS"
    payload = manifest.parent / json.loads(manifest.read_text())["file"]
    payload.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="hash"):
        load_snapshot(manifest)
