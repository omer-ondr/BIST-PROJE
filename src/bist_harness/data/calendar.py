"""Daily XIST session labels; not an intraday execution calendar."""

from datetime import date, timedelta

import exchange_calendars as xcals


def session_dates(start: str, end: str) -> list[str]:
    """Return Istanbul session dates in [start, end); half-days are sessions."""
    first, stop = date.fromisoformat(start), date.fromisoformat(end)
    if first >= stop:
        raise ValueError("start must precede exclusive end")
    calendar = xcals.get_calendar("XIST", start=first - timedelta(days=7),
                                  end=stop + timedelta(days=7))
    return calendar.sessions_in_range(first, stop - timedelta(days=1)).strftime("%Y-%m-%d").tolist()
