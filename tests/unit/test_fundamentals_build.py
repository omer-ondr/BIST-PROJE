from datetime import date

import pytest

from bist_harness.data import fundamentals_build as fb

pytestmark = pytest.mark.skipif(not (fb.RAW / "isyatirim" / "BIMAS.json").exists(), reason="raw sources not present")


@pytest.fixture(scope="module")
def cpi():
    return fb.load_cpi()


def test_first_quarter_equals_year_to_date(cpi):
    cols = fb.load_statements("BIMAS", cpi)
    q = fb.quarterly("BIMAS", cols, cpi)
    assert q[(2026, 3)]["revenue"] == cols[(2026, 3)]["3C"]


def test_tms29_quarter_restates_previous_ytd(cpi):
    cols = fb.load_statements("BIMAS", cpi)
    q = fb.quarterly("BIMAS", cols, cpi)
    factor = cpi[(2026, 6)] / cpi[(2026, 3)]
    assert q[(2026, 6)]["revenue"] == pytest.approx(cols[(2026, 6)]["3C"] - cols[(2026, 3)]["3C"] * factor)


def test_non_tms29_quarter_is_plain_difference(cpi):
    cols = fb.load_statements("THYAO", cpi)
    q = fb.quarterly("THYAO", cols, cpi)
    assert q[(2026, 6)]["revenue"] == pytest.approx(cols[(2026, 6)]["3C"] - cols[(2026, 3)]["3C"])


def test_year_end_balance_sheet_back_in_own_purchasing_power(cpi):
    # catalog value from BIM's 2025 annual report (thousand TRY); the raw source shows it in September 2026 money
    q = fb.quarterly("BIMAS", fb.load_statements("BIMAS", cpi), cpi)
    assert q[(2025, 12)]["end"] == date(2025, 12, 31)
    total = fb.load_statements("BIMAS", cpi)[(2025, 12)]["2ODB"]
    assert total / 1000 == pytest.approx(338093384, rel=5e-4)


def test_fiscal_year_shift():
    assert fb.period_end("MAVI", 2025, 12) == date(2026, 1, 31)
    assert fb.period_end("MAVI", 2026, 3) == date(2026, 4, 30)
    assert fb.period_end("BIMAS", 2026, 3) == date(2026, 3, 31)


def test_kap_match_takes_first_report_after_period_end():
    from datetime import datetime
    reports = {"BIMAS": [{"published": datetime(2026, 3, 1, 18, 0), "disclosureIndex": 1},
                         {"published": datetime(2026, 5, 8, 18, 41), "disclosureIndex": 2},
                         {"published": datetime(2026, 5, 9, 9, 0), "disclosureIndex": 3}]}
    assert fb.kap_match("BIMAS", date(2026, 3, 31), reports)["disclosureIndex"] == 2
    assert fb.kap_match("BIMAS", date(2026, 9, 30), reports) is None
