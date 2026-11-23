"""Run the technical event audit against a hash-checked market snapshot."""
import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from bist_harness.data.calendar import session_dates
from bist_harness.data.manifest import load_snapshot
from bist_harness.data.market import get_stock_history
from .indicators import indicator_frame
from .reversals import events_from_frame, bollinger_cases, summarize


def run(ticker, start, as_of, output):
    first, last = date.fromisoformat(start), date.fromisoformat(as_of)
    if first > last:
        raise ValueError("start must precede or equal as-of")
    warm = (first-timedelta(days=184)).isoformat()
    end = (last+timedelta(days=1)).isoformat()
    source = get_stock_history(ticker, warm, end)
    if source.status != "SUCCESS":
        raise ValueError(source.payload["error"])
    bars, manifest = load_snapshot(Path(source.payload["manifest"]))
    # Reset warm-up after a missing or untradable session. Windows cannot bridge gaps.
    calendar = {d:i for i,d in enumerate(session_dates(warm, end))}
    bars = bars[bars.tradable].copy()
    if bars.empty:
        raise ValueError("no tradable sessions")
    blocks = bars.session_date.map(calendar).diff().ne(1).cumsum()
    events, cases = [], []
    for _, block in bars.groupby(blocks):
        f = indicator_frame(block, {})
        observed = events_from_frame(f, 0.01)
        events.extend(e for e in observed if e["event_date"] >= start)
        cases.extend(bollinger_cases(f, observed, start))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(events, columns=["kind","event_date","known_at","price","touches","pivots"]).to_parquet(
        output/"events.parquet", index=False)
    report = dict(ticker=ticker, start=start, as_of=as_of, warmup_start=warm,
                  source_sha256=manifest["sha256"], warnings=source.warnings, events=len(events),
                  summary=summarize(cases), cases=cases)
    (output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report
