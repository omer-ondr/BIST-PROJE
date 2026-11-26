from pathlib import Path

import yaml

from ..data.alignment import catalog, instant
from ..schemas import ToolResult

REGISTRY = Path("configs/approved_sources.yaml")


def get_news_events(topic: str, as_of: str, *, registry=REGISTRY) -> ToolResult:
    cutoff = instant(as_of)
    approved = yaml.safe_load(Path(registry).read_text(encoding="utf-8"))["kap_disclosures"]
    keyword = topic.lower().strip().removesuffix(".is")
    sectors = {
        "TUPRS": "energy", "AKBNK": "banking", "BIMAS": "retail",
        "MGROS": "retail", "MAVI": "retail", "EREGL": "steel",
        "ASELS": "defense", "THYAO": "airlines", "FROTO": "automotive",
    }
    events = {}
    for row in catalog():
        url = row["source_url"]
        tags = [row["entity"].lower(), sectors.get(row["entity"], ""), "financial_report"]
        if url not in approved or keyword not in tags or instant(row["available_at"]) > cutoff:
            continue
        events[url] = dict(ticker=row["entity"], event_type="financial_report",
                           topics=tags, published_at=row["published_at"],
                           available_at=row["available_at"], source_url=url)
    results = sorted(events.values(), key=lambda r: instant(r["available_at"]))
    return ToolResult(tool_name="get_news_events", arguments=dict(topic=topic, as_of=as_of),
                      payload=results, source_ids=[r["source_url"] for r in results],
                      status="SUCCESS", warnings=["PILOT_COVERAGE"] +
                      ([] if results else ["NO_AVAILABLE_RECORD"]))
