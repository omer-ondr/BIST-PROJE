from bist_harness.data.alignment import select_available, first_session_open
from bist_harness.data.fundamentals import get_fundamental_metrics, calculate_fundamental_change
from bist_harness.data.macro import get_macro_context


def snapshot(time):
    return get_fundamental_metrics("TUPRS", "2025-07-01", "2025-07-31", time)


def test_future_disclosure_excluded():
    assert snapshot("2025-07-29T18:33:38+03:00").payload == []
    rows = snapshot("2025-07-29T18:33:39+03:00").payload
    assert max(r["value"] for r in rows) == 545630257000


def test_revision_not_backfilled():
    original = snapshot("2025-07-30").payload[0]
    revised = dict(original, available_at="2025-08-03T12:00:00+03:00",
                   published_at="2025-08-03T12:00:00+03:00", value=1)
    assert select_available([revised, original], "2025-08-02") == [original]
    assert select_available([revised, original], "2025-08-03") == [revised]


def test_after_close_next_session():
    assert first_session_open("2025-07-29T18:33:39+03:00") == "2025-07-30"
    assert first_session_open("2025-07-29T08:00:00+03:00") == "2025-07-29"


def test_incompatible_accounting_flagged():
    rows = [r for r in snapshot("2025-07-30").payload if r["metric"] == "total_assets"]
    periods = sorted(r["period"] for r in rows)
    assert calculate_fundamental_change(rows, periods).payload["change"] == 15781528000
    rows[0]["basis"] = "unknown"
    assert calculate_fundamental_change(rows, periods).status == "ERROR"


def test_macro_release_cutoff():
    args = (["USD_TRY_BUY", "CBRT_POLICY_RATE"], "2025-07-24", "2025-07-29")
    before = get_macro_context(*args, "2025-07-29T15:29:59+03:00")
    after = get_macro_context(*args, "2025-07-29T15:30:00+03:00")
    assert [row["value"] for row in before.payload] == [43]
    assert {row["value"] for row in after.payload} == {40.493, 43}
