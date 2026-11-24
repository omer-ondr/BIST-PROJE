"""Daily research entry point. Run from the repository root."""
import hashlib
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yaml

from bist_harness.schemas import ToolResult
from ..data.calendar import session_dates
from ..data.fundamentals import get_fundamental_metrics
from ..data.manifest import load_snapshot
from ..data.market import get_stock_history, get_index_history
from . import audit
from .calendar_patterns import weekday_study
from .fundamental_reaction import reaction_study
from .sector import sector_study


def run_research(scenario, request):
    args = dict(request)
    sources, warnings = [], []
    try:
        config = Path("configs/research.yaml").read_bytes()
        settings = yaml.safe_load(config)
        if scenario not in ("sector","calendar","technical","fundamental"):
            raise ValueError("unknown research scenario")
        unknown = set(args) - set(settings[scenario]) - {"start", "as_of"}
        if unknown:
            raise ValueError(f"unknown scenario parameters: {sorted(unknown)}")
        cfg = {**settings[scenario], **args}
        if any(type(h) is not int or h < 1 for h in cfg.get("forward_sessions", [])):
            raise ValueError("forward horizons must be positive trading-session counts")
        first = date.fromisoformat(cfg.get("start", settings["start"]))
        last = date.fromisoformat(cfg.get("as_of", settings["as_of"]))
        if first > last:
            raise ValueError("start exceeds analysis date")
        start, as_of = first.isoformat(), last.isoformat()
        args = {**cfg, "start": start, "as_of": as_of,
                "config_sha256": hashlib.sha256(config).hexdigest()}
        small = settings["small_sample"]
        if scenario == "technical":
            report = audit.run(cfg["ticker"], start, as_of, Path("data/technical")/f"{cfg['ticker']}_{start}_{as_of}")
            payload = {k:report[k] for k in ("events","summary")}
            payload["failure_examples"] = [c["date"] for c in report["cases"] if c["rose_within_5"] is False][:3]
            warnings.extend(report["warnings"])
            sources.append(report["source_sha256"])
        else:
            since = (first-timedelta(days=max(60, 3*cfg.get("horizon", 1)))).isoformat()
            end = (last+timedelta(days=1)).isoformat()
            sessions = session_dates(since, end)
            def prices(symbol, index=False):
                res = (get_index_history if index else get_stock_history)(symbol, since, end)
                if res.status != "SUCCESS":
                    raise ValueError(f"{symbol}: {res.payload['error']}")
                frame, manifest = load_snapshot(Path(res.payload["manifest"]))
                sources.append(manifest["sha256"])
                warnings.extend(f"{symbol}:{w}" for w in res.warnings)
                if not index:
                    frame = frame[frame.tradable]
                return frame.set_index("session_date")[["open","close"]].reindex(sessions)
            if scenario == "sector":
                members = cfg["members"]
                if not members or len(members) != len(set(members)) or cfg["horizon"] < 1:
                    raise ValueError("expected unique members and positive horizon")
                panel = pd.DataFrame({s:prices(s).close for s in members})
                payload = sector_study(panel, start, cfg, small)
            elif scenario == "calendar":
                frame = prices(cfg["ticker"])
                payload = weekday_study(frame.close, frame.open, start, cfg["split"], cfg["cost_bps_per_leg"], small)
            else:
                ticker = cfg["ticker"]
                benchmarks = [cfg["benchmark"], cfg["sector_benchmark"]]
                pubs = get_fundamental_metrics(ticker, start, as_of, as_of)
                sources.extend(pubs.source_ids)
                frames = {ticker:prices(ticker)}
                for benchmark in benchmarks:
                    try:
                        frames[benchmark] = prices(benchmark, True)
                    except ValueError as exc:
                        warnings.append(str(exc))
                        frames[benchmark] = pd.DataFrame(index=sessions, columns=["open","close"], dtype=float)
                payload = reaction_study(pubs.payload, frames, ticker, benchmarks, cfg["forward_sessions"], small)
            warnings.extend(payload.get("warnings", []))
        return ToolResult(tool_name="run_research", arguments={"scenario":scenario, **args},
                          payload=payload, warnings=warnings, source_ids=sources, status="SUCCESS")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return ToolResult(tool_name="run_research", arguments={"scenario":scenario, **args},
                          payload={"error":str(exc)}, warnings=warnings, source_ids=sources, status="ERROR")
