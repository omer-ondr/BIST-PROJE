from ..data.alignment import IST, instant


def partition(rows):
    splits = {"train": [], "validation": [], "test": []}
    boundaries = {"train": "2025-12-31", "validation": "2026-06-30", "test": "2026-09-10"}
    owners, purged = {}, []
    for row in rows:
        day = instant(row["as_of"]).astimezone(IST).date().isoformat()
        group = next((name for name, end in boundaries.items() if day <= end), None)
        label_day = instant(row.get("label_end") or day).astimezone(IST).date().isoformat()
        if label_day < day:
            raise ValueError("label_end precedes the case")
        if day < "2025-01-01" or not group or label_day > boundaries[group]:
            purged.append(row)
            continue
        for key in ("case_id", "family_id"):
            if not row[key] or owners.setdefault((key, row[key]), group) != group:
                raise ValueError(f"missing or overlapping {key}")
        splits[group].append(dict(row, split=group))
    return splits, purged
