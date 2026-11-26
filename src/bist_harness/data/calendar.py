"""Daily XIST session labels; not an intraday execution calendar."""

from datetime import date, timedelta
from functools import lru_cache

import exchange_calendars as xcals


@lru_cache(maxsize=256)
def _cached_sessions(start: str, end: str) -> tuple[str, ...]:
    first, stop = date.fromisoformat(start), date.fromisoformat(end)
    if first >= stop:
        raise ValueError("start must precede exclusive end")
    calendar = xcals.get_calendar("XIST", start=first - timedelta(days=7),
                                  end=stop + timedelta(days=7))
    return tuple(calendar.sessions_in_range(first, stop - timedelta(days=1)).strftime("%Y-%m-%d").tolist())


def session_dates(start: str, end: str) -> list[str]:
    """Return Istanbul session dates in [start, end); half-days are sessions."""
    return list(_cached_sessions(start, end))
