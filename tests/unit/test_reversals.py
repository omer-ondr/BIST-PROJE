import pandas as pd

from bist_harness.analytics.support_resistance import find_support_resistance
from bist_harness.analytics.reversals import detect_reversal_events
from bist_harness.analytics.reversals import bollinger_cases, summarize


def test_pivot_known_only_after_confirmation():
    frame = pd.DataFrame(dict(session_date=[f"2025-01-0{i}" for i in range(1, 7)],
                              close=[8,7,4,6,7,6], high=[9,8,5,7,8,7],
                              low=[7,6,3,5,6,5], volume=[10]*6))
    level = find_support_resistance(frame, 0.01).payload[0]
    assert level["event_date"] == "2025-01-03"
    assert level["known_at"] == "2025-01-05"
    assert find_support_resistance(frame[:4], 0.01).payload == []
    events = detect_reversal_events(frame, {}).payload
    assert detect_reversal_events(frame[:5], {}).payload == [
        e for e in events if e["known_at"] <= "2025-01-05"]


def test_rise_within_window_and_unfinished_outcome():
    dates = pd.bdate_range("2025-01-02", periods=6).strftime("%Y-%m-%d")
    frame = pd.DataFrame(dict(session_date=dates, close=[10,11,9,8,8,7],
                              volume=100, volume_baseline=100, supertrend_dir=1, cloud_bottom=5))
    events = [dict(kind="bollinger_lower_touch", known_at=d) for d in dates[:2]]
    stats = summarize(bollinger_cases(frame, events, dates[0]))["all"]
    assert (stats["successes"], stats["failures"], stats["excluded_5"]) == (1, 0, 1)
    assert round(stats["horizons"]["5"]["mean_return"], 2) == -0.30
