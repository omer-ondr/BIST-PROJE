import pytest

from bist_harness.data.window import provider_window


def test_exam_includes_last_day():
    assert provider_window("2024-01-01", "2026-09-10", "2026-09-10") == (
        "2024-01-01", "2026-09-11")


def test_earlier_training_period_keeps_its_own_end():
    assert provider_window("2024-01-01", "2025-12-31", "2026-09-10")[1] == "2026-01-01"


def test_future_end_rejected_for_another_analysis_date():
    with pytest.raises(ValueError):
        provider_window("2025-01-01", "2025-08-02", "2025-08-01")
