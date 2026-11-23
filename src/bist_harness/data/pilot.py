"""Small sequential network audit with explicit partial-failure reporting."""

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
