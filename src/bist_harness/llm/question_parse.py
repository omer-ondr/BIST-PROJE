"""Deterministic reading of what a question states explicitly: the tickers it names and its time expressions.

The harness uses this only to check and complete the *arguments* of the tool calls the model chose
(see ``repair.py``); it never selects a tool, a condition or a horizon. Every function is pure and
works for any question, not for particular wordings.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta

UNIVERSE = ("ASELS", "TUPRS", "BIMAS", "THYAO", "AKBNK", "KCHOL", "EREGL", "TCELL", "CCOLA", "MGROS", "SASA",
            "TRALT", "FROTO", "ENKAI", "PGSUS", "MPARK", "EKGYO", "GUBRF", "TURSG", "ENJSA", "TTKOM", "OYAKC",
            "AKSEN", "ISMEN", "ARCLK", "ECILC", "MAVI", "PETKM", "TOASO", "KRDMD")

_TICKER_RE = re.compile(r"(?<![A-Za-zÇĞİÖŞÜçğıöşü])(" + "|".join(UNIVERSE) + r")(?:\.IS)?(?![A-Za-zÇĞİÖŞÜçğıöşü])")


def find_tickers(question: str) -> list[str]:
    """Universe tickers named in the question, in order of first appearance (suffixes like 'SASA'da' allowed)."""
    seen: list[str] = []
    for m in _TICKER_RE.finditer(question):
        if m.group(1) not in seen:
            seen.append(m.group(1))
    return seen


@dataclass(frozen=True)
class Period:
    start: str  # YYYY-MM-DD
    end: str    # YYYY-MM-DD, clipped to the analysis cutoff
    text: str   # the words of the question it was read from

    def as_arg(self) -> dict[str, str]:
        return {"start": self.start, "end": self.end}


_MONTHS = {
    "ocak": 1, "şubat": 2, "subat": 2, "mart": 3, "nisan": 4, "mayıs": 5, "mayis": 5, "haziran": 6, "temmuz": 7,
    "ağustos": 8, "agustos": 8, "eylül": 9, "eylul": 9, "ekim": 10, "kasım": 11, "kasim": 11, "aralık": 12, "aralik": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}
_NUMBER_WORDS = {"bir": 1, "iki": 2, "üç": 3, "uc": 3, "dört": 4, "dort": 4, "beş": 5, "bes": 5, "altı": 6, "alti": 6,
                 "yedi": 7, "sekiz": 8, "dokuz": 9, "on": 10, "on iki": 12, "one": 1, "two": 2, "three": 3, "six": 6,
                 "twelve": 12}
_QUARTER_WORDS = {"ilk": 1, "birinci": 1, "1.": 1, "ikinci": 2, "2.": 2, "üçüncü": 3, "ucuncu": 3, "3.": 3,
                  "dördüncü": 4, "dorduncu": 4, "4.": 4, "son": 4, "first": 1, "second": 2, "third": 3, "fourth": 4,
                  "last": 4, "final": 4}

_D = r"(\d{1,2})[./](\d{1,2})[./](\d{4})"
_SEP = r"\s*(?:[–—-]|ile|to|and|until|ve)\s*"
_YEAR = r"(20\d\d)"
_SUFFIX = r"(?:['’]?(?:[a-zçğıöşü]{1,4}))?"  # 2026'da, 2025'te, 2026'nın, 2025 (no suffix)
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("range", re.compile(_D + _SEP + _D, re.IGNORECASE)),
    ("half", re.compile(_YEAR + _SUFFIX + r"\s+(ilk|ikinci|birinci|son)\s+yarı", re.IGNORECASE)),
    ("half_en", re.compile(r"(first|second)\s+half\s+of\s+" + _YEAR, re.IGNORECASE)),
    ("quarter", re.compile(_YEAR + _SUFFIX + r"\s+(ilk|birinci|ikinci|üçüncü|ucuncu|dördüncü|dorduncu|son|[1-4]\.)\s+çeyre", re.IGNORECASE)),
    ("quarter_q", re.compile(r"\bQ([1-4])\s*[- ]?\s*" + _YEAR + r"|" + _YEAR + r"\s*[- ]?\s*Q([1-4])\b", re.IGNORECASE)),
    ("quarter_en", re.compile(r"(first|second|third|fourth|last|final)\s+quarter\s+of\s+" + _YEAR, re.IGNORECASE)),
    ("month", re.compile(r"(?<![a-zçğıöşü])(" + _MONTH_NAMES + r")\s+" + _YEAR, re.IGNORECASE)),
    ("year_range", re.compile(_YEAR + r"\s*[–—-]\s*" + _YEAR + r"(?![-./]?\d)")),
    ("last_n_months", re.compile(r"(?:son|geçen|last|past)\s+(\d{1,2}|" + "|".join(_NUMBER_WORDS) + r")\s+(ay|months?)[a-zçğıöşü]*", re.IGNORECASE)),
    ("last_year_rolling", re.compile(r"(?:son|geçen|last|past)\s+(?:bir|1|one)\s+(?:yıl|sene|year)[a-zçğıöşü]*|son\s+12\s+ay[a-zçğıöşü]*"
                                     r"|(?:over|in|during)\s+the\s+(?:last|past)\s+year", re.IGNORECASE)),
    ("prev_year", re.compile(r"geçen\s+(?:yıl|sene)[a-zçğıöşü]*|last\s+year|previous\s+year|önceki\s+yıl[a-zçğıöşü]*", re.IGNORECASE)),
    ("this_year", re.compile(r"\bbu\s+(?:yıl|sene)|this\s+year", re.IGNORECASE)),
    ("year", re.compile(r"(?<![\d./-])" + _YEAR + r"(?![\d]|[./-]\d)")),
]


def _iso(y: int, m: int, d: int) -> str:
    return date(y, m, d).isoformat()


def _month_end(y: int, m: int) -> str:
    return _iso(y, m, calendar.monthrange(y, m)[1])


def _minus_months(d: date, months: int) -> date:
    y, m = divmod(d.year * 12 + (d.month - 1) - months, 12)
    return date(y, m + 1, min(d.day, calendar.monthrange(y, m + 1)[1]))


def _number(word: str) -> int:
    word = word.lower()
    return int(word) if word.isdigit() else _NUMBER_WORDS[word]


def parse_periods(question: str, as_of: str) -> list[Period]:
    """Time periods the question states, oldest first, each clipped to the cutoff `as_of`.

    Explicit day ranges, years, year ranges, halves, quarters, months and relative phrases
    ('geçen yıl', 'son bir yıl', 'son 6 ay', 'bu yıl') are read. Single dates that do not form a
    range (e.g. 'Bugün 10.09.2026') are not periods. Periods that start after the cutoff are dropped.
    """
    cutoff = date.fromisoformat(as_of[:10])
    taken = [False] * len(question)
    found: list[tuple[int, Period]] = []

    def add(pos: int, start: str, end: str, text: str) -> None:
        if start > cutoff.isoformat():
            return
        end = min(end, cutoff.isoformat())
        found.append((pos, Period(start, end, text)))

    for kind, pattern in _PATTERNS:
        for m in pattern.finditer(question):
            if any(taken[m.start():m.end()]):
                continue
            g = m.groups()
            try:
                if kind == "range":
                    s, e = _iso(int(g[2]), int(g[1]), int(g[0])), _iso(int(g[5]), int(g[4]), int(g[3]))
                    if s > e:
                        continue
                    add(m.start(), s, e, m.group(0))
                elif kind in ("half", "half_en"):
                    y, which = (int(g[0]), g[1].lower()) if kind == "half" else (int(g[1]), g[0].lower())
                    first = which in ("ilk", "birinci", "first")
                    add(m.start(), _iso(y, 1 if first else 7, 1), _iso(y, 6, 30) if first else _iso(y, 12, 31), m.group(0))
                elif kind in ("quarter", "quarter_en"):
                    y, q = (int(g[0]), _QUARTER_WORDS[g[1].lower()]) if kind == "quarter" else (int(g[1]), _QUARTER_WORDS[g[0].lower()])
                    add(m.start(), _iso(y, 3 * q - 2, 1), _month_end(y, 3 * q), m.group(0))
                elif kind == "quarter_q":
                    q, y = (int(g[0]), int(g[1])) if g[0] else (int(g[3]), int(g[2]))
                    add(m.start(), _iso(y, 3 * q - 2, 1), _month_end(y, 3 * q), m.group(0))
                elif kind == "month":
                    mo, y = _MONTHS[g[0].lower()], int(g[1])
                    add(m.start(), _iso(y, mo, 1), _month_end(y, mo), m.group(0))
                elif kind == "year_range":
                    y1, y2 = int(g[0]), int(g[1])
                    if y1 > y2:
                        continue
                    add(m.start(), _iso(y1, 1, 1), _iso(y2, 12, 31), m.group(0))
                elif kind == "last_n_months":
                    n = _number(g[0])
                    add(m.start(), (_minus_months(cutoff, n) + timedelta(days=1)).isoformat(), cutoff.isoformat(), m.group(0))
                elif kind == "last_year_rolling":
                    add(m.start(), (_minus_months(cutoff, 12) + timedelta(days=1)).isoformat(), cutoff.isoformat(), m.group(0))
                elif kind == "prev_year":
                    y = cutoff.year - 1
                    add(m.start(), _iso(y, 1, 1), _iso(y, 12, 31), m.group(0))
                elif kind == "this_year":
                    add(m.start(), _iso(cutoff.year, 1, 1), cutoff.isoformat(), m.group(0))
                elif kind == "year":
                    y = int(g[0])
                    add(m.start(), _iso(y, 1, 1), _iso(y, 12, 31), m.group(0))
            except (ValueError, KeyError):
                continue
            for i in range(m.start(), m.end()):
                taken[i] = True

    periods: list[Period] = []
    for _, p in sorted(found, key=lambda x: (x[1].start, x[1].end, x[0])):
        if all((q.start, q.end) != (p.start, p.end) for q in periods):
            periods.append(p)
    return periods


_SINGLE_DATE_RE = re.compile(r"(?<![\d.])" + _D + r"(?![\d])")


def dates_after_cutoff(question: str, as_of: str) -> list[str]:
    """Calendar dates written in the question (GG.AA.YYYY) that fall after the analysis cutoff."""
    out = []
    for m in _SINGLE_DATE_RE.finditer(question):
        try:
            d = _iso(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            continue
        if d > as_of[:10] and d not in out:
            out.append(d)
    return out
