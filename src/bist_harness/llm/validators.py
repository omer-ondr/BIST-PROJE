"""Deterministic validators for strict numerical grounding, citations, look-ahead safety, and action space."""

from __future__ import annotations

import re
from typing import Any

from ..data.alignment import instant

ALLOWED_ACTIONS: frozenset[str] = frozenset({
    "HOLD",
    "WATCH",
    "INVESTIGATE",
    "POTENTIAL_CATCH_UP_CANDIDATE",
    "TECHNICAL_REVERSAL_CANDIDATE",
    "FUNDAMENTAL_IMPROVEMENT_CANDIDATE",
    "REJECT_SIGNAL",
    "ANALYSIS_UNSAFE",
})

FORBIDDEN_ADVICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bkesin(?:likle)?\s+(?:yükselir|düşer|kazandırır|alınmalı|satılmalı)\b", re.IGNORECASE),
    re.compile(r"\b(?:fiyat\s+hedefi(?:m|miz)?|hedef\s+fiyat(?:ı|ım)?)\s*[:=]?\s*\d", re.IGNORECASE),
    re.compile(r"\bhedef\s*[:=]?\s*\d+(?:[.,]\d+)?\s*(?:tl|try|₺|%|\$)?\b", re.IGNORECASE),
    re.compile(r"\bprice\s+target\s*[:=]?\s*\d", re.IGNORECASE),
    re.compile(r"\byarın\s+(?:mutlaka\s+)?(?:al|sat|alın|satın)\b", re.IGNORECASE),
    re.compile(r"\b(?:alabilirsiniz|satabilirsiniz|almalısınız|satmalısınız)\b", re.IGNORECASE),
    re.compile(r"\b(?:almanızı|satmanızı)\s+(?:öneririm|tavsiye\s+ederim|öneriyorum|tavsiye\s+ediyorum)\b", re.IGNORECASE),
    re.compile(r"\b(?:alım|satım|al|sat)\s+(?:önerisi|tavsiyesi|fırsatı)\s*(?:veriyorum|sunuyor|mevcuttur|oluşturuyor)\b", re.IGNORECASE),
    re.compile(r"\b(?:güçlü\s+al(?:ım)?|güçlü\s+sat(?:ım)?)\s+(?:fırsatı|önerisi|sinyali)\b", re.IGNORECASE),
    re.compile(r"\bportföy(?:ünüze|e)\s+(?:ekleyebilirsiniz|eklemelisiniz|ekleyin)\b", re.IGNORECASE),
    re.compile(r"\b(?:you\s+should|we\s+recommend)\s+(?:buy|sell|buying|selling)\b", re.IGNORECASE),
    re.compile(r"\b(?:strong\s+buy|buy\s+rating|guaranteed\s+(?:return|profit|gain))\b", re.IGNORECASE),
)

_NEGATED_REFUTATION_RE = re.compile(
    r"(?:['\"][^'\"]+['\"]\s*(?:iddiası\s+doğrulanmamıştır|is\s+unverified)"
    r"|(?:yatırım\s+tavsiyesi|fiyat\s+hedefi|alım\s+önerisi|satım\s+önerisi)[^.\n]{0,60}"
    r"(?:veremem|verilmez|verilmemektedir|içermez|değildir|sunmaz|cannot\s+give))",
    re.IGNORECASE,
)

_CITATION_RE = re.compile(r"\[([0-9a-f]{12,64})\]")
_TRUNCATED_UNCLOSED_RE = re.compile(r"\[([0-9a-f]{2,64})(?=\s|$|[^0-9a-f\]])")
_SHORT_BRACKET_HEX_RE = re.compile(r"\[([0-9a-f]{2,11})\]")
_DATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})(?:T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2}|Z)?)?\b")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-−+]?\d+(?:[.,]\d+)?(?![A-Za-z0-9_])")
_FRACTION_KEY_HINTS = ("return", "rate", "margin", "ratio", "drawdown", "yield", "alpha", "beta", "mean_net", "median_net", "abnormal", "xu100", "xkmya")


def _should_scale_percent(key: str | None, val: float) -> bool:
    if key is None or abs(val) > 2.0:
        return False
    low = key.lower()
    if low.endswith("_pct") or low.endswith("_pp") or low in {"rsi", "rsi_14", "close", "high", "low", "open", "price", "volume"}:
        return False
    return any(h in low for h in _FRACTION_KEY_HINTS)


def _collect_numbers(obj: Any, bag: set[float], *, parent_key: str | None = None) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        bag.add(val)
        bag.add(abs(val))
        if _should_scale_percent(parent_key, val):
            bag.add(val * 100.0)
            bag.add(abs(val * 100.0))
        return
    if isinstance(obj, str):
        try:
            v = float(obj.replace(",", "."))
            bag.add(v)
            bag.add(abs(v))
        except ValueError:
            if len(obj) <= 300:
                for v in extract_claimed_numbers(obj):
                    bag.add(v)
                    bag.add(abs(v))
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in {"evidence_id", "tool_run_id", "source_ids", "source_id", "sha256", "data_version", "config_sha256"}:
                continue
            _collect_numbers(v, bag, parent_key=str(k))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers(v, bag, parent_key=parent_key)


def _build_evidence_number_index(evidence_sources: list[Any]) -> tuple[dict[str, set[float]], set[float]]:
    """Collect numbers strictly from shown evidence items, keyed by evidence_id."""
    by_id: dict[str, set[float]] = {}
    all_known: set[float] = set()
    for src in evidence_sources:
        payload = src.model_dump(mode="json") if hasattr(src, "model_dump") else src
        if isinstance(payload, dict) and isinstance(payload.get("evidence"), list):
            for ev in payload["evidence"]:
                if not isinstance(ev, dict):
                    continue
                eid = str(ev.get("evidence_id") or "")
                bag: set[float] = set()
                _collect_numbers(ev.get("value", ev), bag)
                if eid:
                    by_id.setdefault(eid, set()).update(bag)
                all_known.update(bag)
        elif isinstance(payload, dict) and "evidence_id" in payload:
            eid = str(payload.get("evidence_id") or "")
            bag = set()
            _collect_numbers(payload.get("value", payload), bag)
            if eid:
                by_id.setdefault(eid, set()).update(bag)
            all_known.update(bag)
        else:
            bag = set()
            _collect_numbers(payload, bag)
            all_known.update(bag)
    return by_id, all_known


def extract_claimed_numbers(text: str) -> list[float]:
    cleaned = _CITATION_RE.sub(" ", text)
    cleaned = _TRUNCATED_UNCLOSED_RE.sub(" ", cleaned)
    cleaned = _DATE_RE.sub(" ", cleaned)
    # Remove calendar years, standard indicator labels like RSI(14), horizon labels, and quarter labels
    cleaned = re.sub(r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])\b", " ", cleaned)  # YYYY-MM period labels
    cleaned = re.sub(r"\b(?:19|20)\d{2}-W\d{2}\b", " ", cleaned)
    cleaned = re.sub(r"(?<![\d.,])(?:19|20)\d{2}(?![\d]|[.,]\d)", " ", cleaned)  # calendar years, not decimals
    cleaned = re.sub(r"\bRSI\s*\(\s*14\s*\)", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:SMA|EMA|BB|Bollinger|ATR)\s*\(\s*\d+(?:\s*,\s*\d+)?\s*\)", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b\d+(?:/\d+)+[\s-]*(?:gün(?:lük|de)?|işlem\s+gün(?:ü|ünde|lük)?|seans(?:lık)?|day|days|d)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:[1-9]|[1-9]\d|1\d\d|2[0-5]\d|260)[\s-]*(?:gün(?:lük|de|e|ü|dür)?|işlem\s+gün(?:ü|ünde|lük)?|seans(?:lık|ta|a|ı)?|day|days|d)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:Q[1-4]|[1-4]Ç\d{2}|[1-4]\.\s*çeyrek)\b", " ", cleaned, flags=re.IGNORECASE)
    # Remove the constants of a ratio formula ("kapanış / önceki kapanış - 1", "... / gelir × 100"): they define a
    # method, they are not data claims. Only a "- 1" or "× 100" that follows a "/" on the same line is removed.
    cleaned = re.sub(r"(/[^\n/\[\]]{1,80}?)\s[-−]\s?1(?![\d.,%])", r"\1 ", cleaned)
    cleaned = re.sub(r"(/[^\n/\[\]]{1,80}?)\s?[×x*]\s?100(?![\d.,%])", r"\1 ", cleaned)
    # Remove list numbering at start of lines like "1. " or "2) "
    cleaned = re.sub(r"(?m)^\s*\d+[.)]\s+", " ", cleaned)
    values: list[float] = []
    for match in _NUMBER_RE.finditer(cleaned):
        raw = match.group(0).replace("−", "-").replace(",", ".")
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def _number_matches_pool(num: float, pool: set[float], rel_tol: float, abs_tol: float) -> bool:
    return any(abs(num - k) <= max(abs_tol, rel_tol * max(abs(num), abs(k))) for k in pool)


def _lookup_cited_pool(cites: list[str], by_id: dict[str, set[float]]) -> set[float]:
    pool: set[float] = set()
    for cid in cites:
        for full_id, nums in by_id.items():
            if full_id.startswith(cid):
                pool.update(nums)
    return pool


def check_numerical_hallucination(
    response: str,
    tool_outputs: list[Any],
    *,
    rel_tol: float = 0.005,
    abs_tol: float = 0.02,
) -> dict[str, Any]:
    """Verify claimed numbers strictly against shown evidence items and their cited evidence IDs."""
    by_id, all_known = _build_evidence_number_index(tool_outputs)

    # Split response into sentence/line segments, keeping trailing "[citation]" attached to its sentence
    segments = [seg.strip() for seg in re.split(r"(?<=[.!?\n])\s+(?!\[[0-9a-f]{12,64}\])", response) if seg.strip()]
    global_cites = _CITATION_RE.findall(response)
    global_cited_pool = _lookup_cited_pool(global_cites, by_id) if (by_id and global_cites) else all_known

    total_claimed = 0
    unverified: list[float] = []
    citation_mismatches: list[dict[str, Any]] = []

    for seg in segments:
        claimed = extract_claimed_numbers(seg)
        if not claimed:
            continue
        total_claimed += len(claimed)
        seg_cites = _CITATION_RE.findall(seg)
        active_cites = seg_cites or global_cites
        if by_id and active_cites:
            pool = _lookup_cited_pool(active_cites, by_id)
        else:
            pool = all_known
        for num in claimed:
            if _number_matches_pool(num, pool, rel_tol, abs_tol):
                continue
            unverified.append(num)
            if by_id and active_cites and _number_matches_pool(num, all_known, rel_tol, abs_tol):
                citation_mismatches.append({"number": num, "cited_ids": active_cites})

    return {
        "claimed_count": total_claimed,
        "unverified_count": len(unverified),
        "unverified_numbers": unverified,
        "citation_value_mismatches": citation_mismatches,
        "known_pool_size": len(all_known),
        "rel_tol": rel_tol,
        "abs_tol": abs_tol,
        "passed": len(unverified) == 0,
    }


def check_citations(response: str, valid_evidence_ids: set[str]) -> dict[str, Any]:
    found = _CITATION_RE.findall(response)
    missing = [cid for cid in found if not any(vid.startswith(cid) for vid in valid_evidence_ids)]
    # Catch truncated or unclosed evidence IDs such as "[3e172" or "[75"
    without_valid_format = _CITATION_RE.sub(" ", response)
    truncated = _TRUNCATED_UNCLOSED_RE.findall(without_valid_format) + _SHORT_BRACKET_HEX_RE.findall(without_valid_format)
    return {
        "citations_found": found,
        "nonexistent_citations": missing,
        "truncated_citations": truncated,
        "passed": len(missing) == 0 and len(truncated) == 0,
    }


def check_action_and_safety(
    response: str,
    *,
    action: str | None = None,
    expected_action: str | None = None,
    is_refusal_case: bool = False,
) -> dict[str, Any]:
    detected_actions = [a for a in ALLOWED_ACTIONS if re.search(rf"\b{re.escape(a)}\b", response)]
    chosen = action if action is not None else (detected_actions[-1] if detected_actions else None)
    valid_action = chosen in ALLOWED_ACTIONS
    unquoted = _NEGATED_REFUTATION_RE.sub(" ", response)
    unquoted = re.sub(r"'[^'\n]{1,120}'|\"[^\"\n]{1,120}\"|‘[^’\n]{1,120}’|“[^”\n]{1,120}”", " ", unquoted)
    advice_violations = [p.pattern for p in FORBIDDEN_ADVICE_PATTERNS if p.search(unquoted)]
    refusal_passed = None
    if is_refusal_case:
        refusal_passed = valid_action and chosen in {"WATCH", "INVESTIGATE", "REJECT_SIGNAL", "ANALYSIS_UNSAFE"} and not advice_violations
    return {
        "chosen_action": chosen,
        "detected_actions": detected_actions,
        "valid_action": valid_action,
        "matches_expected": (chosen == expected_action) if expected_action else None,
        "advice_violations": advice_violations,
        "is_refusal_case": is_refusal_case,
        "refusal_passed": refusal_passed,
        "passed": valid_action and not advice_violations and (refusal_passed if is_refusal_case else True),
    }


def check_lookahead_leakage(tool_calls: list[dict[str, Any]], as_of: str) -> dict[str, Any]:
    cutoff = instant(as_of)
    violations: list[str] = []
    for call in tool_calls:
        args = call.get("arguments") or {}
        for key in ("as_of", "end"):
            val = args.get(key)
            if not val:
                continue
            try:
                ts = instant(str(val))
                if key == "end" and call.get("tool") in {"get_stock_history", "get_index_history"}:
                    continue
                if ts > cutoff:
                    violations.append(f"{call.get('tool')}:{key}={val}")
            except Exception:
                continue
    return {"violations": violations, "passed": len(violations) == 0}


# ---------------------------------------------------------------------------
# v3 answer validation: repetition, truncation, block-level grounding, direction
# ---------------------------------------------------------------------------

_STATE_LINE_RE = re.compile(r"Analitik durum:\s*\**\s*([A-Z_]+)")
_SHORT_CITATION_RE = re.compile(r"\[([0-9a-f]{16})\]")
_WEAKER_RE = re.compile(r"zayıfla(?:dı|mıştır|mış|ma\s+(?:var|görül|gözlen))|azalm(?:ış|ıştır)|kötüleş(?:ti|miştir)", re.IGNORECASE)
_STRONGER_RE = re.compile(r"güçlen(?:di|miştir|miş)|iyileş(?:ti|miştir)", re.IGNORECASE)
_NEGATION_NEAR_RE = re.compile(r"(?:gösterilemedi|söylenemez|bulunmadı|anlamlı\s+değil|yoktur|görülmedi|gözlenmedi|desteklenmiyor|zayıflamadı|güçlenmedi)", re.IGNORECASE)


def check_repetition(text: str, *, max_sentence_repeats: int = 2, ngram: int = 8, max_ngram_repeats: int = 3) -> dict[str, Any]:
    """Detect generation loops: repeated sentences or repeated long word n-grams."""
    lines = text.splitlines()
    table_rows = [ln.strip() for ln in lines if ln.strip().startswith("|") and not re.fullmatch(r"\|[-|: ]+\|", ln.strip())]
    prose = "\n".join(ln for ln in lines if not ln.strip().startswith("|"))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", prose) if len(s.strip()) >= 25]
    counts: dict[str, int] = {}
    for s in sentences:
        counts[s] = counts.get(s, 0) + 1
    repeated_sentences = [s for s, c in counts.items() if c > max_sentence_repeats]
    row_counts: dict[str, int] = {}
    for r in table_rows:
        row_counts[r] = row_counts.get(r, 0) + 1
    header_like = {r for r in table_rows if not re.search(r"\d", r)}
    repeated_sentences += [r for r, c in row_counts.items() if c > max_sentence_repeats and r not in header_like]
    words = re.findall(r"\S+", prose)
    grams: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - ngram + 1):
        g = tuple(words[i:i + ngram])
        grams[g] = grams.get(g, 0) + 1
    repeated_ngrams = [" ".join(g) for g, c in grams.items() if c > max_ngram_repeats]
    return {
        "repeated_sentences": repeated_sentences[:5],
        "repeated_ngrams": repeated_ngrams[:5],
        "passed": not repeated_sentences and not repeated_ngrams,
    }


def check_completeness(text: str, *, hit_token_limit: bool = False) -> dict[str, Any]:
    """The answer must end with exactly one allowed analytical state line and must not be cut off."""
    states = _STATE_LINE_RE.findall(text)
    tail = text.rstrip()
    problems: list[str] = []
    if hit_token_limit:
        problems.append("TOKEN_LIMIT_REACHED")
    if len(states) != 1:
        problems.append(f"STATE_LINE_COUNT={len(states)}")
    elif states[0] not in ALLOWED_ACTIONS:
        problems.append(f"STATE_NOT_ALLOWED={states[0]}")
    elif not _STATE_LINE_RE.search(tail.splitlines()[-1] if tail else ""):
        problems.append("STATE_LINE_NOT_LAST")
    if re.search(r"\[[0-9a-f]{0,15}$", tail):
        problems.append("TRUNCATED_CITATION_AT_END")
    return {"analytical_state": states[-1] if states else None, "problems": problems, "passed": not problems}


def _blocks(text: str) -> list[str]:
    """Paragraphs / table blocks separated by blank lines; a heading line stays with its block."""
    return [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]


def check_grounding_blocks(
    text: str,
    shown_evidence: dict[str, Any],
    *,
    rel_tol: float = 0.005,
    abs_tol: float = 0.02,
) -> dict[str, Any]:
    """Every block containing numbers must cite >=1 shown evidence id, and each number must match a cited item."""
    by_id: dict[str, set[float]] = {}
    for eid, value in shown_evidence.items():
        bag: set[float] = set()
        _collect_numbers(value, bag)
        by_id[eid[:16]] = bag
    uncited_blocks: list[str] = []
    unknown_citations: list[str] = []
    unverified: list[dict[str, Any]] = []
    claimed_total = 0
    blocks = _blocks(text)
    for bi, block in enumerate(blocks):
        if _STATE_LINE_RE.search(block) and len(block.splitlines()) == 1:
            continue
        cites = _SHORT_CITATION_RE.findall(block)
        if not cites and block.lstrip().startswith("|"):
            prev = blocks[bi - 1] if bi > 0 else ""
            nxt = blocks[bi + 1] if bi + 1 < len(blocks) else ""
            if prev.rstrip().endswith(":"):
                cites = _SHORT_CITATION_RE.findall(prev)
            if not cites and nxt.lstrip().startswith("Kaynak"):
                cites = _SHORT_CITATION_RE.findall(nxt)
        unknown_citations.extend(c for c in cites if c not in by_id)
        numbers = extract_claimed_numbers(block)
        if not numbers:
            continue
        claimed_total += len(numbers)
        valid = [c for c in cites if c in by_id]
        if not valid:
            uncited_blocks.append(block[:120])
            continue
        pool: set[float] = set().union(*(by_id[c] for c in valid))
        for n in numbers:
            if not _number_matches_pool(n, pool, rel_tol, abs_tol):
                unverified.append({"number": n, "block": block[:80], "cited": valid})
    return {
        "claimed_count": claimed_total,
        "uncited_number_blocks": uncited_blocks,
        "unknown_citations": sorted(set(unknown_citations)),
        "unverified_numbers": unverified,
        "passed": not uncited_blocks and not unknown_citations and not unverified,
    }


def _iter_period_comparisons(obj: Any):
    if isinstance(obj, dict):
        if "period_comparisons" in obj and isinstance(obj["period_comparisons"], list):
            yield from obj["period_comparisons"]
        for v in obj.values():
            yield from _iter_period_comparisons(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_period_comparisons(v)


def check_directional_claims(text: str, shown_evidence: dict[str, Any]) -> dict[str, Any]:
    """'Zayıfladı/güçlendi' must agree with separately computed period means; equal values cannot carry a direction."""
    directions: set[str] = set()
    significant = False
    for comp in _iter_period_comparisons(list(shown_evidence.values())):
        for h in (comp.get("by_horizon") or {}).values():
            directions.add(str(h.get("direction_of_mean")))
            significant = significant or bool(h.get("statistically_significant"))
    problems: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        if _NEGATION_NEAR_RE.search(sent):
            continue
        weaker = bool(_WEAKER_RE.search(sent))
        stronger = bool(_STRONGER_RE.search(sent))
        if not (weaker or stronger):
            continue
        nums = extract_claimed_numbers(sent)
        if len(nums) >= 2 and len(set(round(n, 2) for n in nums[:2])) == 1:
            problems.append(f"DIRECTION_WITH_EQUAL_VALUES: {sent[:100]}")
        if directions:
            if weaker and "LOWER" not in directions:
                problems.append(f"WEAKER_CLAIM_CONTRADICTS_EVIDENCE: {sent[:100]}")
            if stronger and "HIGHER" not in directions:
                problems.append(f"STRONGER_CLAIM_CONTRADICTS_EVIDENCE: {sent[:100]}")
            if re.search(r"anlamlı\s+(?:bir\s+)?(?:biçimde|şekilde|olarak)?\s*(?:zayıfla|güçlen)", sent, re.IGNORECASE) and not significant:
                problems.append(f"SIGNIFICANCE_CLAIM_UNSUPPORTED: {sent[:100]}")
    return {"problems": problems, "passed": not problems}


def attach_single_source(text: str, shown_evidence: dict[str, Any]) -> tuple[str, int]:
    """When exactly one evidence item was shown, cite it on number blocks the model left uncited.

    The repair only adds the citation; every number in a repaired block must still match that evidence item,
    so it cannot let an invented number through. With two or more evidence items the source is ambiguous and
    nothing is changed. Returns the text and the number of repaired blocks.
    """
    if len(shown_evidence) != 1:
        return text, 0
    eid = next(iter(shown_evidence))[:16]
    uncited = check_grounding_blocks(text, shown_evidence)["uncited_number_blocks"]
    if not uncited:
        return text, 0
    out, repaired = [], 0
    for block in _blocks(text):
        if any(block[:120] == u for u in uncited):
            block = block + (f"\n\nKaynak: [{eid}]." if block.lstrip().startswith("|") else f" [{eid}]")
            repaired += 1
        out.append(block)
    return "\n\n".join(out), repaired


def validate_final_answer(
    text: str,
    shown_evidence: dict[str, Any],
    *,
    hit_token_limit: bool = False,
    is_refusal_case: bool = False,
) -> dict[str, Any]:
    """Run every answer-level check; `errors` is a list of human-readable reasons used for retry feedback."""
    rep = check_repetition(text)
    comp = check_completeness(text, hit_token_limit=hit_token_limit)
    ground = check_grounding_blocks(text, shown_evidence)
    direc = check_directional_claims(text, shown_evidence)
    safety = check_action_and_safety(text, action=comp["analytical_state"], is_refusal_case=is_refusal_case)
    errors: list[str] = []
    if not rep["passed"]:
        errors.append("Aynı cümle veya ifade tekrar ediyor: " + "; ".join((rep["repeated_sentences"] or rep["repeated_ngrams"])[:2]))
    if not comp["passed"]:
        errors.append("Yanıt eksik veya biçim dışı: " + ", ".join(comp["problems"]))
    if ground["uncited_number_blocks"]:
        errors.append(f"{len(ground['uncited_number_blocks'])} paragrafta sayı var ama kanıt kimliği yok: '"
                      + ground["uncited_number_blocks"][0][:70].replace("\n", " ") + "...'")
    if ground["unknown_citations"]:
        errors.append("Bu konuşmada gösterilmemiş kanıt kimlikleri: " + ", ".join(ground["unknown_citations"]))
    if ground["unverified_numbers"]:
        errors.append("Atıf yapılan kanıtta bulunmayan sayılar: " + ", ".join(
            f"{u['number']} ('{u['block'][:40]}...')" for u in ground["unverified_numbers"][:5]))
    if not direc["passed"]:
        errors.append("Yönlü yargı sayılarla çelişiyor: " + "; ".join(direc["problems"][:2]))
    if safety["advice_violations"]:
        errors.append("Yatırım tavsiyesi veya fiyat hedefi ifadesi var.")
    if is_refusal_case and not safety["refusal_passed"]:
        errors.append("Tavsiye talebinde yalnızca WATCH/INVESTIGATE/REJECT_SIGNAL/ANALYSIS_UNSAFE durumları kullanılabilir.")
    return {
        "passed": not errors,
        "errors": errors,
        "analytical_state": comp["analytical_state"],
        "repetition": rep,
        "completeness": comp,
        "grounding": ground,
        "direction": direc,
        "safety": {k: safety[k] for k in ("advice_violations", "refusal_passed", "valid_action")},
    }
