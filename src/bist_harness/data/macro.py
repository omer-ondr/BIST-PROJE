from .alignment import catalog, query


def get_macro_context(series_ids, start, end, as_of):
    result = query("get_macro_context", dict(series_ids=series_ids, start=start, end=end, as_of=as_of),
                   (r for r in catalog() if r["entity"] == "MACRO" and r["metric"] in series_ids),
                   "period")
    for missing in sorted(set(series_ids) - {row["metric"] for row in result.payload}):
        result.warnings.append(f"NO_OBSERVATION:{missing}")
    return result
