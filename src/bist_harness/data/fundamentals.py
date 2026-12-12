from bist_harness.schemas import ToolResult
from .alignment import catalog, query


def get_fundamental_metrics(ticker, start, end, as_of):
    entity = ticker.upper().removesuffix(".IS")
    return query("get_fundamental_metrics", dict(ticker=entity, start=start, end=end, as_of=as_of),
                 (row for row in catalog() if row["entity"] == entity), "published_at")


def calculate_fundamental_change(records, periods):
    """Absolute change between two comparable observations, oldest first."""
    args = {"periods": list(periods)}
    rows = [r for r in records if r["period"] in periods]
    keys = {(r["entity"], r["metric"], r["scope"], r["unit"], r["basis"]) for r in rows}
    by_period = {r["period"]: r for r in rows}
    ok = (len(periods) == len(rows) == len(by_period) == 2 and periods[0] < periods[1]
          and len(keys) == 1 and all(r["basis"] not in ("", "unknown") for r in rows))
    return ToolResult(tool_name="calculate_fundamental_change", arguments=args,
                      payload={"change": by_period[periods[1]]["value"] - by_period[periods[0]]["value"],
                               "previous": by_period[periods[0]]["value"], "current": by_period[periods[1]]["value"],
                               "previous_period": periods[0], "current_period": periods[1],
                               "unit": rows[0]["unit"], "metric": rows[0]["metric"]} if ok else {},
                      source_ids=sorted({r["source_url"] for r in rows}),
                      warnings=[] if ok else ["INCOMPARABLE_OR_MISSING"], status="SUCCESS" if ok else "ERROR")
