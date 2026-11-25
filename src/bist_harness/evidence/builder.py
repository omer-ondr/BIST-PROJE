import hashlib
import json

from ..data.alignment import instant
from ..schemas import AnalysisRequest, EvidenceBundle, EvidenceItem, ToolResult
from .quality import INELIGIBLE


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def build_evidence_bundle(results: list[ToolResult], request: AnalysisRequest) -> EvidenceBundle:
    observed = {}
    committed = []
    for result in results:
        run = digest(result.model_dump(mode="json"))
        records = result.payload if isinstance(result.payload, list) else [result.payload]
        for record in records or [None]:
            flags = set(result.warnings)
            row = record if isinstance(record, dict) else {}
            allowed = {ticker.upper().removesuffix(".IS") for ticker in request.tickers}
            ticker = row.get("ticker") or row.get("entity") or result.arguments.get("ticker")
            if allowed and ticker and ticker != "MACRO" and ticker.upper().removesuffix(".IS") not in allowed:
                flags.add("WRONG_TICKER")
            if result.status == "ERROR":
                flags.add("TOOL_ERROR")
            if not records:
                flags.add("NO_AVAILABLE_RECORD")
            elif result.tool_name not in {"get_fx_bulletin", "get_news_events", "get_macro_context",
                                          "get_fundamental_metrics", "get_speech_features"}:
                flags.add("UNSUPPORTED_RESULT")
            if result.tool_name == "get_speech_features":
                flags.add("UNVERIFIED_COMMENTARY")
            if any("NOT_POINT_IN_TIME" in w for w in flags):
                flags.add("NOT_POINT_IN_TIME")
            source = row.get("source_url") or row.get("url")
            sources = [source] if source and source in result.source_ids else []
            times = [instant(row[k]) for k in ("published_at", "available_at") if row.get(k)]
            if records and not times:
                flags.add("TIME_UNKNOWN")
            if records and not sources:
                flags.add("MISSING_SOURCE")
            if result.arguments.get("as_of"):
                times.append(instant(result.arguments["as_of"]))
            stamp = max(times, default=request.as_of)
            key = digest([request.analysis_id, run, row])
            if key in observed:
                continue
            observed[key] = EvidenceItem(evidence_id=key, kind=result.tool_name, value=row,
                unit=row.get("unit", ""), as_of=stamp, source_ids=sources,
                tool_run_id=run, quality_flags=sorted(flags))
            if stamp <= request.as_of and not flags.intersection(INELIGIBLE):
                committed.append(key)
    return EvidenceBundle(analysis_id=request.analysis_id, as_of=request.as_of,
                          observed=list(observed.values()), committed_ids=committed,
                          data_version=digest([request.model_dump(mode="json"), list(observed)]))
