"""Convert inclusive exam dates into the provider's half-open daily interval."""

from datetime import date, timedelta


def provider_window(start: str, through: str, as_of: str) -> tuple[str, str]:
    first, last, cutoff = map(date.fromisoformat, (start, through, as_of))
    if first > last or last > cutoff:
        raise ValueError("requested period must end on or before the analysis date")
    return first.isoformat(), (last + timedelta(days=1)).isoformat()
