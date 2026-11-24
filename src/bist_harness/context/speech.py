import json
import math
import re
from pathlib import Path

import yaml

from ..data.alignment import instant
from ..schemas import ToolResult
from .news import REGISTRY

TOPICS = {"inflation": ("enflasyon", "inflation"), "interest_rate": ("faiz", "interest rate"),
          "exchange_rate": ("döviz", "exchange rate"), "earnings": ("kârlılık", "earnings")}


def transcribe_clip(audio, offset_seconds=0.0, language="tr", model="tiny"):
    """Transcribe a local, pre-trimmed clip. Segment times refer to the original video."""
    from faster_whisper import WhisperModel

    if not math.isfinite(offset_seconds) or offset_seconds < 0:
        raise ValueError("expected a nonnegative clip offset")
    recognizer = WhisperModel(model, device="cpu", compute_type="int8")
    segments, _ = recognizer.transcribe(str(audio), language=language, beam_size=1)
    return [dict(start=s.start + offset_seconds, end=s.end + offset_seconds,
                 text=s.text.strip(), avg_logprob=s.avg_logprob) for s in segments]


def get_speech_features(source_id: str, as_of: str, *, registry=REGISTRY) -> ToolResult:
    cutoff = instant(as_of)
    sources = yaml.safe_load(Path(registry).read_text(encoding="utf-8"))["approved_speech"]
    matches = [s for s in sources if s["source_id"] == source_id]
    if len(matches) > 1:
        raise ValueError("duplicate speech source")
    items, urls, warnings = [], [], []
    if matches and instant(matches[0]["published_at"]) <= cutoff:
        source = matches[0]
        segments = source.get("segments")
        if segments is None:
            path = Path(registry).parent / source["segments_file"]
            segments = json.loads(path.read_text(encoding="utf-8"))
        for seg in segments:
            start, end, score = seg["start"], seg["end"], seg["avg_logprob"]
            if not all(math.isfinite(v) for v in (start, end, score)) or not 0 <= start < end:
                raise ValueError("invalid transcript segment times or quality score")
            text = seg["text"].strip()
            folded = text.lower().replace("i\u0307", "i")
            topics = [k for k, words in TOPICS.items() if any(w in folded for w in words)]
            uncertain = any(w in folded for w in ("bilir", "olası", "belki", "could", "may ", "might"))
            numeric = bool(re.search(r"\d|yüzde|percent", folded))
            low = score < -1 or not text
            if low and "LOW_TRANSCRIPT_QUALITY" not in warnings:
                warnings.append("LOW_TRANSCRIPT_QUALITY")
            items.append(dict(source_id=source_id, url=source["url"], speaker=source["speaker"],
                              published_at=source["published_at"], language=source["language"],
                              start=start, end=end, untrusted_text=text, topics=topics,
                              stance="tentative" if uncertain else "unspecified", uncertain=uncertain,
                              avg_logprob=score, low_quality=low,
                              claim_status="requires_verification" if numeric else "commentary",
                              eligible_for_numeric_evidence=False))
        urls = [source["url"]]
    return ToolResult(tool_name="get_speech_features", arguments=dict(source_id=source_id, as_of=as_of),
                      payload=items, source_ids=urls, status="SUCCESS",
                      warnings=warnings if items else ["NO_AVAILABLE_RECORD"])
