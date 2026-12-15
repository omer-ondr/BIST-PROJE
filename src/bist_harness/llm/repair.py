"""Argument check and completion for the model's tool calls (harness layers H-C and above).

The model chooses the tool, the event conditions and the horizons. The harness only makes the call
consistent with what the question states explicitly:

* a missing ticker is filled when the question names exactly one stock (or two for a pair tool);
  if it names several, the call is rejected with a message so the model chooses;
* condition lists are put into the tool's format, and an unknown condition is dropped only when a
  valid condition of the same indicator family is already in the list;
* the dates of the question (ranges, years, halves, quarters, months, 'geçen yıl', 'son bir yıl', ...)
  are written into the date arguments; two or more periods become `periods` (event tool) or
  `start` + `split` (weekday tool).

Every change is returned as a note and recorded in the trace, so the original call stays visible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .question_parse import find_tickers, parse_periods

SINGLE_TICKER_TOOLS = {"calculate_indicators", "find_support_resistance", "detect_reversal_events", "test_weekday_pattern",
                       "get_fundamental_metrics", "analyze_disclosure_reaction"}
_FUNDAMENTAL_TOOLS = {"get_fundamental_metrics", "analyze_disclosure_reaction"}

# Condition kinds the event tool computes (analytics/reversals.py::evaluate_condition_mask), with their aliases.
VALID_CONDITION_KINDS = {
    "bollinger_lower_touch", "lower_bollinger_touch", "bb_lower_touch", "bollinger_upper_touch", "upper_bollinger_touch",
    "bb_upper_touch", "rsi_lte", "rsi_le", "rsi_lt", "rsi_gte", "rsi_ge", "rsi_gt", "rsi_trough", "rsi_peak", "high_volume",
    "supertrend_bearish", "bearish_supertrend", "supertrend_bullish", "bullish_supertrend", "below_cloud",
    "below_ichimoku_cloud", "above_cloud", "above_ichimoku_cloud", "macd_bullish_cross", "macd_bearish_cross",
}
_THRESHOLD_KINDS = {"rsi_lte", "rsi_le", "rsi_lt", "rsi_gte", "rsi_ge", "rsi_gt", "high_volume"}
_EXPR_PREFIXES = ("rsi", "macd", "close", "volume", "atr", "sma", "ema", "kama", "bb_", "cloud")


@dataclass
class Repair:
    args: dict[str, Any]
    notes: list[str] = field(default_factory=list)
    reject: str | None = None


def _bare(t: Any) -> str:
    return str(t).strip().upper().removesuffix(".IS")


def _family(kind: str) -> str:
    kind = kind.lower()
    for fam in ("bollinger", "bb", "rsi", "supertrend", "macd", "cloud", "volume"):
        if fam in kind:
            return "bollinger" if fam == "bb" else fam
    return kind.split("_")[0]


def _kind_of(cond: Any) -> str | None:
    if isinstance(cond, dict):
        if "kind" in cond:
            return str(cond["kind"]).strip().lower()
        if "indicator" in cond and "op" in cond:
            return "__expr__"
        return None
    if isinstance(cond, str):
        raw = cond.strip().lower()
        if any(op in raw for op in ("<=", ">=", "<", ">")):
            return "__expr__"
        return raw
    return None


def _num(x: Any) -> float | int | None:
    """A threshold given as a number or as a numeric string ('30', '30.5')."""
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return x
    if isinstance(x, str):
        try:
            v = float(x.strip().replace(",", "."))
        except ValueError:
            return None
        return int(v) if v.is_integer() else v
    return None


def normalize_conditions(conditions: list[Any]) -> tuple[list[Any], list[str]]:
    """Merge flattened threshold items (['rsi_lte', 'threshold', 30]) and drop unknown kinds that duplicate a valid
    condition of the same indicator family. Unknown kinds with no such partner are kept, so the tool reports them."""
    notes: list[str] = []
    merged: list[Any] = []
    i = 0
    while i < len(conditions):
        c = conditions[i]
        if (isinstance(c, str) and c.strip().lower() in _THRESHOLD_KINDS and i + 1 < len(conditions)):
            nxt = conditions[i + 1]
            if isinstance(nxt, str) and nxt.strip().lower() in ("threshold", "value", "multiplier") and i + 2 < len(conditions) \
                    and _num(conditions[i + 2]) is not None:
                key = "multiplier" if c.strip().lower() == "high_volume" else "threshold"
                merged.append({"kind": c.strip().lower(), key: _num(conditions[i + 2])})
                notes.append(f"Koşul biçimi düzeltildi: {conditions[i:i + 3]} → {merged[-1]}")
                i += 3
                continue
            if _num(nxt) is not None:
                key = "multiplier" if c.strip().lower() == "high_volume" else "threshold"
                merged.append({"kind": c.strip().lower(), key: _num(nxt)})
                notes.append(f"Koşul biçimi düzeltildi: {conditions[i:i + 2]} → {merged[-1]}")
                i += 2
                continue
        merged.append(c)
        i += 1

    valid_families = {_family(k) for k in (_kind_of(c) for c in merged) if k in VALID_CONDITION_KINDS}
    out: list[Any] = []
    for c in merged:
        k = _kind_of(c)
        if k is None or k == "__expr__" or k in VALID_CONDITION_KINDS:
            out.append(c)
        elif _family(k) in valid_families:
            notes.append(f"Tanımsız koşul '{k}' çıkarıldı; aynı göstergeden geçerli koşul listede zaten var.")
        else:
            out.append(c)
    return out, notes


def repair_call(name: str, args: dict[str, Any], question: str, as_of: str,
                allowed_keys: set[str] | None = None) -> Repair:
    out = dict(args)
    notes: list[str] = []
    for key in [k for k, v in out.items() if v is None or (allowed_keys is not None and k not in allowed_keys)]:
        notes.append(f"Boş veya araçta tanımsız argüman çıkarıldı: {key}={out[key]!r}")
        out.pop(key)
    tickers = find_tickers(question)

    # -- tickers ------------------------------------------------------------
    if name in SINGLE_TICKER_TOOLS:
        given = out.get("ticker")
        if not given or not str(given).strip():
            if len(tickers) == 1:
                out["ticker"] = tickers[0] if name in _FUNDAMENTAL_TOOLS else f"{tickers[0]}.IS"
                notes.append(f"Eksik ticker sorudaki tek hisseden tamamlandı: {tickers[0]}")
            elif len(tickers) > 1:
                return Repair(out, notes, reject=f"ticker parametresi eksik. Soruda birden fazla hisse geçiyor ({', '.join(tickers)}); "
                                                f"{name} aracını hangi hisse için çağırdığını ticker ile belirt.")
        elif len(tickers) == 1 and _bare(given) != tickers[0] and _bare(given) not in tickers:
            notes.append(f"ticker {given} soruda geçmiyor; sorudaki tek hisse {tickers[0]} kullanıldı.")
            out["ticker"] = tickers[0] if name in _FUNDAMENTAL_TOOLS else f"{tickers[0]}.IS"
    elif name == "compare_stock_returns":
        given = [t for t in (out.get("tickers") or []) if str(t).strip()]
        if len(given) < 2 and len(tickers) == 2:
            out["tickers"] = [f"{t}.IS" for t in tickers]
            notes.append(f"Eksik tickers sorudaki iki hisseden tamamlandı: {', '.join(tickers)}")
    elif name == "get_macro_context" and not out.get("ticker") and len(tickers) == 1:
        out["ticker"] = f"{tickers[0]}.IS"
        notes.append(f"Kur-hisse ilişkisi için sorudaki hisse eklendi: {tickers[0]}")

    # -- sector groups --------------------------------------------------------
    if name == "rank_sector_relative_strength":
        verdict = _check_sector(out, notes)
        if verdict:
            return Repair(out, notes, reject=verdict)

    # -- conditions ---------------------------------------------------------
    if name == "detect_reversal_events" and isinstance(out.get("conditions"), list):
        conds, cnotes = normalize_conditions(out["conditions"])
        if cnotes:
            out["conditions"] = conds
            notes.extend(cnotes)

    # -- dates --------------------------------------------------------------
    periods = parse_periods(question, as_of)
    if periods:
        notes.extend(_apply_periods(name, out, periods, as_of))
    return Repair(out, notes)


_FOLD = str.maketrans("çğıöşüâî", "cgiosuai")
_SECTOR_ALIASES = {"telekomunikasyon": "telekom", "havacilik": "havayolu", "havayollari": "havayolu", "petrokimya": "kimya",
                   "enerji": "elektrik", "steel": "celik", "retail": "perakende", "airline": "havayolu", "airlines": "havayolu",
                   "automotive": "otomotiv", "healthcare": "saglik", "health": "saglik", "chemicals": "kimya", "telecom": "telekom"}


def _check_sector(out: dict[str, Any], notes: list[str]) -> str | None:
    """Sector comparisons use the fixed groups of the system prompt. Members are set to the named group; a name that
    is not a multi-stock group of the universe is rejected (a single stock has no sector median to lag)."""
    from .agent import SECTOR_GROUPS, SINGLE_SECTORS  # lazy: agent imports this module

    raw = str(out.get("sector") or "").strip()
    key = raw.lower().translate(_FOLD).replace(" sektoru", "").replace(" sector", "").strip()
    key = _SECTOR_ALIASES.get(key, key)
    members = {_bare(m) for m in out.get("members") or []}
    by_members = next((g for g, ms in SECTOR_GROUPS.items() if members and members == set(ms)), None)
    group = key if key in SECTOR_GROUPS else by_members
    if group is None:
        known = "; ".join(f"{g}: {', '.join(ms)}" for g, ms in SECTOR_GROUPS.items())
        return (f"'{raw}' evrende çok hisseli bir sektör grubu değil. Sektör medyanı kıyası yalnızca şu gruplarda yapılabilir: "
                f"{known}. Tek hisseli sektörlerde ({SINGLE_SECTORS}) sektör medyanı yoktur.")
    want = [f"{m}.IS" for m in SECTOR_GROUPS[group]]
    if members != set(SECTOR_GROUPS[group]):
        notes.append(f"members {sorted(members)} → {want} ('{group}' grubunun üyeleri)")
        out["members"] = want
    return None


def _set(out: dict[str, Any], key: str, value: Any, notes: list[str], why: str) -> None:
    if out.get(key) != value:
        old = out.get(key)
        out[key] = value
        notes.append(f"{key}: {old!r} → {value!r} ({why})")


def _clamp_start(out: dict[str, Any], key: str, start: str, notes: list[str], why: str) -> None:
    """Keep the model's start if it lies inside the question's period; otherwise use the period start."""
    v = str(out.get(key) or "")[:10]
    if not v or v < start:
        _set(out, key, start, notes, why)


def _clamp_end(out: dict[str, Any], key: str, end: str, notes: list[str], why: str, *, required: bool = True) -> None:
    v = str(out.get(key) or "")[:10]
    if (not v and required) or (v and v > end):
        _set(out, key, end, notes, why)


def _apply_periods(name: str, out: dict[str, Any], periods: list, as_of: str) -> list[str]:
    notes: list[str] = []
    first, last = periods[0], periods[-1]
    texts = " / ".join(f"'{p.text}'" for p in periods)
    why = f"sorudaki dönem ifadesi {texts}"
    cutoff = as_of[:10]
    if name == "detect_reversal_events":
        if str(out.get("event_type", "")).lower() == "indicator_divergence":
            _clamp_start(out, "start", first.start, notes, why)
            return notes
        if len(periods) >= 2:
            _set(out, "start", first.start, notes, why)
            _set(out, "periods", [p.as_arg() for p in periods], notes, why + "; her dönem ayrı hesaplanır")
            out.pop("end", None)
        else:
            _clamp_start(out, "start", first.start, notes, why)
            if first.end < cutoff:
                _set(out, "end", first.end, notes, why + "; olay tarihi bu tarihten sonra olamaz, ileri getiriler kesim tarihine kadar hesaplanır")
    elif name == "test_weekday_pattern":
        if len(periods) >= 2:
            _set(out, "start", first.start, notes, why)
            _set(out, "split", periods[1].start, notes, why + "; ilk dönem örneklem içi, sonraki örneklem dışı")
            if last.end < cutoff:
                _set(out, "as_of", last.end, notes, why)
        else:
            _clamp_start(out, "start", first.start, notes, why)
    elif name == "compare_stock_returns":
        _clamp_start(out, "start", first.start, notes, why)
        if last.end < cutoff:
            _clamp_end(out, "as_of", last.end, notes, why)
    elif name in ("get_macro_context", "get_fundamental_metrics"):
        _clamp_start(out, "start", first.start, notes, why)
        _clamp_end(out, "end", last.end, notes, why)
    elif name == "analyze_disclosure_reaction":
        _clamp_start(out, "start", first.start, notes, why)
    return notes


# ---------------------------------------------------------------------------
# Coverage check: does the analysis that ran measure what the question asks?
# ---------------------------------------------------------------------------
# Each entry: concept, question pattern, a test on the executed calls that says the concept was measured.
# This never chooses a tool; it only flags an answer whose evidence does not address a concept of the question.

def _conds(calls: list[dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for c in calls:
        for cond in (c.get("parameters") or {}).get("conditions") or []:
            k = _kind_of(cond)
            if k:
                out.add(k)
    return out


def _tools(calls: list[dict[str, Any]]) -> set[str]:
    return {c["tool_name"] for c in calls if c.get("status") == "SUCCESS"}


_COVERAGE: list[tuple[str, re.Pattern[str], Any]] = [
    ("iki hisse arasındaki göreli getiri farkı (bir hissenin diğerinin gerisine düşmesi ve farkın kapanması)",
     re.compile(r"gerisine\s+düş|gerisinde\s+kal|geride\s+kal|fall[s]?\s+behind|lag(?:ged|s)?\s+behind", re.IGNORECASE),
     lambda calls, q: "rank_sector_relative_strength" in _tools(calls)),
    ("Bollinger bant daralması (bant genişliği)",
     re.compile(r"daralma|squeeze|bant\s+genişliği|bandwidth", re.IGNORECASE),
     lambda calls, q: False),
    ("kırılım / sahte kırılım tanımı",
     re.compile(r"kırılım|breakout", re.IGNORECASE),
     lambda calls, q: False),
    ("iki hisse arasındaki getiri korelasyonu",
     re.compile(r"korelasyon|correlation", re.IGNORECASE),
     lambda calls, q: len(find_tickers(q)) < 2 and "get_macro_context" in _tools(calls)),
    ("zirveden geri çekilme (en büyük düşüş)",
     re.compile(r"zirveden|tepeden|drawdown|en\s+büyük\s+düşüş|maximum\s+decline", re.IGNORECASE),
     lambda calls, q: False),
    ("bant dışında kapanış (gün içi dokunuş değil, kapanış fiyatı)",
     re.compile(r"band[ıi]n[ıi]n\s+(?:dışında|üzerinde|altında)\s+kapan|bandının\s+(?:üzerindeki|altındaki|dışındaki)\s+kapanış|clos(?:e|es|ed|ing)\s+(?:above|below|outside)\s+the\s+(?:upper|lower)?\s*(?:bollinger\s+)?band",
                re.IGNORECASE),
     lambda calls, q: False),
]


def coverage_gaps(question: str, calls: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Concepts the question asks about that none of the successful tool calls measures (only when some analysis ran)."""
    if not _tools(calls):
        return []
    gaps = []
    for concept, pattern, covered in _COVERAGE:
        m = pattern.search(question)
        if m and not covered(calls, question):
            gaps.append({"concept": concept, "phrase": m.group(0)})
    return gaps
