"""Extend the price snapshots of the 30-stock universe and XU100 to a new cutoff and compare the overlap.

    python scripts/extend_market_data.py --through 2026-11-30

Each series is fetched once from Yahoo (start 2023-07-01, end = cutoff + 1 day, exclusive) into data/market as a new
snapshot. Earlier cached requests keep pointing at their original snapshots, so earlier results are unchanged. The
script then compares close and adjusted close on every common session up to the old cutoff and reports any
difference (a split or dividend after the old cutoff makes the provider rewrite adjusted history).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, "src")
from bist_harness.data.manifest import load_snapshot  # noqa: E402
from bist_harness.data.market import MarketClient  # noqa: E402

OLD_END = "2026-09-11"


def old_snapshot(ticker: str, is_index: bool) -> Path | None:
    best = None
    for f in glob.glob("data/market/processed/*/manifest.json"):
        meta = json.loads(Path(f).read_text(encoding="utf-8"))["metadata"]
        if (meta.get("ticker") == ticker and bool(meta.get("is_index")) == is_index and meta.get("start") == "2023-07-01"
                and meta.get("end") == OLD_END and not meta.get("sliced_from_manifest")):
            if best is None or meta["retrieved_at"] > best[0]:
                best = (meta["retrieved_at"], Path(f))
    return best[1] if best else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--through", required=True)
    a = ap.parse_args()
    end = (date.fromisoformat(a.through) + timedelta(days=1)).isoformat()
    tickers = [(r["yahoo_symbol"], False) for r in csv.DictReader(open("configs/universe.csv", encoding="utf-8"))]
    tickers.append(("XU100.IS", True))
    report = []
    for ticker, is_index in tickers:
        res = MarketClient().history(ticker, "2023-07-01", end, is_index=is_index)
        row = {"ticker": ticker, "status": res.status, **{k: res.payload.get(k) for k in ("rows", "last_session", "sha256", "error")}}
        old = old_snapshot(ticker, is_index)
        if res.status == "SUCCESS" and old is not None:
            new, _ = load_snapshot(Path(res.payload["manifest"]))
            prev, _ = load_snapshot(old)
            m = prev.merge(new, on="session_date", suffixes=("_old", "_new"))
            for col in ("close", "adj_close"):
                rel = ((m[f"{col}_new"] - m[f"{col}_old"]).abs() / m[f"{col}_old"]).max()
                row[f"max_rel_diff_{col}"] = round(float(rel), 6)
            row["sessions_compared"] = len(m)
            row["old_rows"] = len(prev)
        report.append(row)
        print(json.dumps(row), flush=True)
    Path("data/market/extension_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
