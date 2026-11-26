"""Point-in-time selection of dated releases and their revisions."""
import csv
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from importlib.resources import files
from zoneinfo import ZoneInfo

import exchange_calendars as xcals

from bist_harness.schemas import ToolResult

IST = ZoneInfo("Europe/Istanbul")


def instant(text: str) -> datetime:
    if len(text) == 10:
        stamp = datetime.combine(date.fromisoformat(text), time.max, IST)
    else:
        stamp = datetime.fromisoformat(text)
        if stamp.tzinfo is None:
            raise ValueError("timestamp requires a timezone")
    return stamp.astimezone(timezone.utc)


def catalog():
    with files(__package__).joinpath("publications.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            amount = Decimal(row["value_reported"]) * int(row["scale"])
            row["value"] = int(amount) if amount == amount.to_integral() else float(amount)
            row["available_at"] = instant(row["published_at"]).isoformat()
            yield row


def select_available(records, as_of):
    cutoff = instant(as_of)
    latest = {}
    for row in records:
        published, available = instant(row["published_at"]), instant(row["available_at"])
        if available < published:
            raise ValueError("availability precedes publication")
        if available > cutoff:
            continue
        key = row["entity"], row["metric"], row["scope"], row["period"]
        rank = published, available
        if key not in latest or rank > latest[key][0]:
            latest[key] = rank, row
        elif rank == latest[key][0] and row != latest[key][1]:
            raise ValueError("conflicting release versions")
    return [latest[key][1] for key in sorted(latest)]


def first_session_open(published_at):
    stamp = instant(published_at)
    day = stamp.astimezone(IST).date()
    calendar = xcals.get_calendar("XIST", start=day-timedelta(days=7), end=day+timedelta(days=20))
    stop = min(day + timedelta(days=20), calendar.last_session.date())
    for session in calendar.sessions_in_range(day, stop):
        if calendar.session_open(session) >= stamp:
            return session.date().isoformat()
    raise ValueError("no session open in calendar window")


def query(name, arguments, rows, date_field):
    first, last = map(date.fromisoformat, (arguments["start"], arguments["end"]))
    if first > last:
        raise ValueError("start exceeds end")
    candidates = [row for row in rows if first <= (
        instant(row[date_field]).astimezone(IST).date() if date_field == "published_at"
        else date.fromisoformat(row[date_field])
    ) <= last]
    result = select_available(candidates, arguments["as_of"])
    return ToolResult(tool_name=name, arguments=arguments, payload=result,
                      source_ids=sorted({r["source_url"] for r in result}),
                      warnings=["PILOT_COVERAGE"] + ([] if result else ["NO_AVAILABLE_RECORD"]),
                      status="SUCCESS")
