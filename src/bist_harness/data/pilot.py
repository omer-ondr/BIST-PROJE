"""Small sequential network audit with explicit partial-failure reporting."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .market import MarketClient
from .window import provider_window


def run_pilot(config_path: Path, output: Path, *, refresh: bool = False) -> bool:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    start, end = provider_window(config["start"], config["through"], config["as_of"])
    client = MarketClient(Path(config["cache_root"]))
    results = []
    for symbol in [*config["pilot_stocks"], config["benchmark"]]:
        result = client.history(symbol, start, end,
                                is_index=symbol == config["benchmark"], refresh=refresh)
        results.append(result.model_dump(mode="json"))
        print(f"{symbol}: {result.status} ({result.payload.get('rows', 0)} rows)", flush=True)
    report = {"run_at": datetime.now(timezone.utc).isoformat(), "config": config,
              "results": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return all(result["status"] == "SUCCESS" for result in results)


def sync_universe_history(
    universe_path: Path = Path("configs/universe.csv"),
    cache_root: Path = Path("data/market"),
    start: str = "2023-07-01",
    end: str = "2026-09-11",
    output: Path = Path("reports/universe_sync.json"),
    *,
    refresh: bool = False,
) -> dict:
    """Download and cache daily OHLCV snapshots for all 30 BIST universe stocks plus XU100."""
    with Path(universe_path).open(encoding="utf-8") as stream:
        symbols = [row["yahoo_symbol"] for row in csv.DictReader(stream) if row.get("yahoo_symbol")]
    client = MarketClient(Path(cache_root))
    results = []
    for symbol in [*symbols, "XU100.IS"]:
        is_index = symbol == "XU100.IS"
        res = client.history(symbol, start, end, is_index=is_index, refresh=refresh)
        results.append(res.model_dump(mode="json"))
        print(f"{symbol}: {res.status} ({res.payload.get('rows', 0)} rows)", flush=True)
    succeeded = [r["arguments"]["ticker"] for r in results if r["status"] == "SUCCESS"]
    failed = [{"ticker": r["arguments"]["ticker"], "error": r["payload"].get("error")} for r in results if r["status"] != "SUCCESS"]
    report = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "start": start,
        "end": end,
        "total": len(results),
        "succeeded_count": len(succeeded),
        "failed_count": len(failed),
        "failed": failed,
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
