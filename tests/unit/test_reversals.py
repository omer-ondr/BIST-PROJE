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


def test_conditional_events_cluster_consecutive_and_compare_base_rate():
    from bist_harness.analytics.reversals import analyze_conditional_events

    dates = pd.bdate_range("2025-01-02", periods=30).strftime("%Y-%m-%d")
    close = [20.0] * 30
    # Two consecutive qualifying days (idx 2, 3): 10d close rises to 24.0, 20d drops to 18.0
    close[2] = 19.0
    close[3] = 18.8
    close[12] = 24.0
    close[22] = 18.0
    frame = pd.DataFrame(dict(
        session_date=dates,
        close=close,
        low=[c - 0.5 for c in close],
        high=[c + 0.5 for c in close],
        bb_lower=[19.5 if i in (2, 3) else 15.0 for i in range(30)],
        rsi=[28.0 if i in (2, 3) else 55.0 for i in range(30)],
        volume=[100] * 30,
        volume_baseline=[100] * 30,
    ))
    res = analyze_conditional_events(
        frame,
        [],
        dates[0],
        conditions=["bollinger_lower_touch", {"kind": "rsi_lte", "threshold": 30}],
        horizons=[10, 20],
        cluster_consecutive=True,
    )
    assert res["raw_qualifying_days"] == 2
    assert res["clustered_event_count"] == 1
    ev = res["events"][0]
    assert ev["event_date"] == dates[2]
    assert ev["cluster_days"] == 2
    assert ev["horizons"]["10"]["upward_reversal"] is True
    assert ev["horizons"]["20"]["upward_reversal"] is False
    assert res["horizons_summary"]["10"]["unconditional_base_n"] > 0
    assert res["statistically_significant"] is False
    assert res["recommended_action"] != "TECHNICAL_REVERSAL_CANDIDATE"


def test_detect_divergence_events_causal_confirmation():
    from bist_harness.analytics.reversals import detect_divergence_events

    dates = pd.bdate_range("2025-01-02", periods=45).strftime("%Y-%m-%d")
    # Build two clean peaks: idx 6 (price 100, RSI 75) and idx 16 (price 105, RSI 65)
    close = [80.0] * 45
    rsi = [50.0] * 45
    for i, v in enumerate([82, 85, 88, 92, 95, 98, 100, 96, 92, 89, 87, 90, 94, 98, 101, 103, 105, 100, 95, 91, 88]):
        close[i] = float(v)
    rsi[6] = 75.0
    rsi[16] = 65.0
    close[36] = 90.0  # 20 bars after peak 16
    close[39] = 85.0  # 20 bars after confirmation 19 (pivot_right=3)
    frame = pd.DataFrame(dict(
        session_date=dates,
        close=close,
        high=[c + 1.0 for c in close],
        low=[c - 1.0 for c in close],
        rsi=rsi,
    ))
    res = detect_divergence_events(
        frame,
        dates[0],
        indicator="rsi",
        direction="bearish",
        pivot_left=3,
        pivot_right=3,
        min_peak_separation=5,
        max_peak_separation=30,
        min_indicator_diff=2.0,
        horizons=[20],
    )
    assert res["candidate_count"] == 1
    cand = res["candidates"][0]
    assert cand["peak1_date"] == dates[6]
    assert cand["peak2_date"] == dates[16]
    assert cand["confirmed_at"] == dates[19]
    assert cand["indicator_change"] == -10.0
    assert cand["forward_returns_from_peak"]["20"]["return_pct"] < 0
    assert cand["forward_returns_from_confirmation"]["20"]["return_pct"] < 0


def test_unsupported_analysis_returns_error():
    from bist_harness.mcp.server import call_tool

    res = call_tool(
        "detect_reversal_events",
        {"ticker": "KRDMD.IS", "start": "2024-01-01", "as_of": "2026-09-10", "event_type": "elliott_wave"},
    )
    assert res.status == "ERROR"
    assert "UNSUPPORTED_ANALYSIS" in res.warnings
    assert res.payload["supported"] is False
