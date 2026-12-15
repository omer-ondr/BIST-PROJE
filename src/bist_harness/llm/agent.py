"""Stateful tool-calling agent (v3).

The model decides, turn by turn, which tool to call with which parameters (Qwen native
``<tool_call>`` format). The harness owns the 17-state workflow: every call is routed to the
state that permits it, the state machine only moves forward, mandatory states run
deterministically, and the final answer is written only after BUILD_EVIDENCE and RISK_GATE.
The answer is validated; on failure the model gets one corrective retry, otherwise a clean
error message is returned. The same code path is used to build the SFT trajectories, so the
training format equals the inference format.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from ..data.alignment import catalog, instant
from ..evidence.builder import build_evidence_bundle
from ..harness.memory import DEFAULT_MEMORY_DB, EpisodicMemory, ProceduralMemory, TemporalMemory
from ..harness.permissions import TOOL_PERMISSIONS, allowed_tools
from ..harness.states import WORKFLOW_STATES, HarnessStateTracker
from ..mcp.client import MCPClient
from ..schemas import AnalysisRequest, AnalysisResult, EvidenceBundle, GateResult, ToolResult
from .question_parse import dates_after_cutoff
from .repair import coverage_gaps, repair_call
from .validators import ALLOWED_ACTIONS, attach_single_source, validate_final_answer

DONE_SENTINEL = "KANIT_TOPLAMA_TAMAM"
GenerateFn = Callable[..., dict[str, Any]]

# ---------------------------------------------------------------------------
# Model-facing tool specs (constant across turns; harness-only tools are hidden)
# ---------------------------------------------------------------------------

_DATE = {"type": "string", "description": "YYYY-MM-DD"}
_TICKER = {"type": "string", "description": "BIST kodu, ör. THYAO.IS"}
_HORIZONS = {"type": "array", "items": {"type": "integer"}, "description": "İşlem günü ufukları, ör. [1,3,5,10]"}


def _fn(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties, "required": required}}}


MODEL_TOOLS: list[dict[str, Any]] = [
    _fn("calculate_indicators", "Son seansın SMA/EMA/RSI/MACD/Bollinger/ATR/KAMA/Supertrend/Ichimoku değerleri.",
        {"ticker": _TICKER, "start": _DATE, "as_of": _DATE}, ["ticker", "start", "as_of"]),
    _fn("find_support_resistance", "Onaylı pivotlardan destek/direnç seviyeleri ve dokunuş sayısı.",
        {"ticker": _TICKER, "start": _DATE, "as_of": _DATE, "tolerance": {"type": "number"}}, ["ticker", "start", "as_of"]),
    _fn("rank_sector_relative_strength",
        "Sektör üyelerinin son 'horizon' işlem günü getirisi ile sektör medyanı arasındaki fark (lag), sıralama ve benzer gecikmelerin 5/10/20 günde kapanma isabeti, yanlış pozitifler.",
        {"sector": {"type": "string"}, "members": {"type": "array", "items": {"type": "string"}}, "horizon": {"type": "integer"},
         "start": _DATE, "as_of": _DATE}, ["sector", "members", "as_of"]),
    _fn("compare_stock_returns",
        "İki hissenin aylık/haftalık/çeyreklik getirileri, dönem dönem getiri farkı (birinci eksi ikinci, yüzde puan) ve farkın en çok açıldığı dönem.",
        {"tickers": {"type": "array", "items": {"type": "string"}}, "start": _DATE, "as_of": _DATE,
         "frequency": {"type": "string", "enum": ["monthly", "weekly", "quarterly"]}}, ["tickers", "start", "as_of"]),
    _fn("detect_reversal_events",
        "Teknik olay analizi. event_type='conditional_event' + conditions listesi (VE ile birleşir): bollinger_lower_touch, bollinger_upper_touch, "
        "{'kind':'rsi_lte','threshold':30}, {'kind':'rsi_gte','threshold':70}, rsi_trough, rsi_peak, high_volume, supertrend_bearish, supertrend_bullish, "
        "below_cloud, above_cloud, macd_bullish_cross, macd_bearish_cross. Ardışık günler tek olaydır; her ufuk için getiri, isabet, koşulsuz temel oran ve binom p-değeri. "
        "periods verilirse her dönem ayrı hesaplanır ve dönemler karşılaştırılır. event_type='indicator_divergence' + divergence_config ile RSI/MACD uyumsuzluğu.",
        {"ticker": _TICKER, "start": _DATE, "as_of": _DATE,
         "event_type": {"type": "string", "enum": ["conditional_event", "indicator_divergence"]},
         "conditions": {"type": "array", "items": {}}, "horizons": _HORIZONS,
         "periods": {"type": "array", "items": {"type": "object", "properties": {"start": _DATE, "end": _DATE}}},
         "divergence_config": {"type": "object"}}, ["ticker", "start", "as_of", "event_type"]),
    _fn("test_weekday_pattern",
        "'Pzt-Sal-Çar düşüş, Per-Cum yükseliş' haftalık örüntüsü: split tarihinden önce örneklem içi, sonrası örneklem dışı; sayım, ortalama/medyan, koşulsuz getiri, işlem maliyeti.",
        {"ticker": _TICKER, "start": _DATE, "as_of": _DATE, "split": _DATE}, ["ticker", "start", "as_of", "split"]),
    _fn("get_fundamental_metrics", "KAP yayın tarihine göre point-in-time çeyreklik finansal metrikler (ticker .IS olmadan).",
        {"ticker": {"type": "string"}, "start": _DATE, "end": _DATE, "as_of": _DATE}, ["ticker", "start", "end", "as_of"]),
    _fn("analyze_disclosure_reaction",
        "Her finansal tablo bildirimi (KAP zamanı) için metrik değişimleri, bildirim sonrası getiriler ve XU100/sektöre göre fazla getiri; iyileşen ve diğer çeyreklerin karşılaştırması (ticker .IS olmadan).",
        {"ticker": {"type": "string"}, "start": _DATE, "as_of": _DATE, "horizons": _HORIZONS}, ["ticker", "start", "as_of"]),
    _fn("get_macro_context",
        "TCMB/TÜİK/Fed point-in-time makro seriler (USD_TRY_BUY, EUR_TRY_BUY, CBRT_POLICY_RATE, TR_CPI_YOY, FED_FUNDS_UPPER); ticker verilirse kur değişimi ile hisse getirisi ilişkisi.",
        {"series_ids": {"type": "array", "items": {"type": "string"}}, "start": _DATE, "end": _DATE, "as_of": _DATE, "ticker": _TICKER},
        ["series_ids", "start", "end", "as_of"]),
    _fn("get_news_events", "KAP bildirimleri ve onaylı haber meta verisi (zaman damgalı).",
        {"topic": {"type": "string"}, "as_of": _DATE}, ["topic", "as_of"]),
    _fn("run_backtest",
        "Nedensel t+1 açılış backtest'i, maliyetli; XU100 ve al-tut ile karşılaştırma. strategy_spec.variant: S-A teknik, S-B teknik+sektör, S-C +temel, S-D +makro, S-E +haber.",
        {"strategy_spec": {"type": "object"}, "universe": {"type": "array", "items": {"type": "string"}}, "start": _DATE, "end": _DATE},
        ["strategy_spec", "universe", "start", "end"]),
]
MODEL_TOOL_NAMES = {t["function"]["name"] for t in MODEL_TOOLS}
# Arguments a tool accepts from a model call; `end` of the event tool is set only by the harness (repair.py).
MODEL_TOOL_KEYS = {t["function"]["name"]: set(t["function"]["parameters"]["properties"]) for t in MODEL_TOOLS}
MODEL_TOOL_KEYS["detect_reversal_events"] |= {"end", "cluster_consecutive", "success_return_threshold"}

TOOL_STATE: dict[str, str] = {}
for _state, _tools in TOOL_PERMISSIONS.items():
    for _t in _tools:
        if _t in MODEL_TOOL_NAMES:
            TOOL_STATE[_t] = _state
STATE_INDEX = {s: i for i, s in enumerate(WORKFLOW_STATES)}
_FUNDAMENTAL_TOOLS = {"get_fundamental_metrics", "analyze_disclosure_reaction", "calculate_fundamental_change"}


SECTOR_GROUPS: dict[str, list[str]] = {
    "perakende": ["BIMAS", "MGROS", "MAVI"],
    "havayolu": ["THYAO", "PGSUS"],
    "telekom": ["TCELL", "TTKOM"],
    "otomotiv": ["FROTO", "TOASO"],
    "elektrik": ["ENJSA", "AKSEN"],
    "celik": ["EREGL", "KRDMD"],
    "saglik": ["MPARK", "ECILC"],
    "kimya": ["SASA", "GUBRF", "PETKM"],
}
SINGLE_SECTORS = ("ASELS savunma, TUPRS rafineri, AKBNK banka, KCHOL holding, CCOLA gıda, TRALT madencilik, ENKAI inşaat, "
                  "EKGYO GYO, TURSG sigorta, OYAKC çimento, ISMEN aracı kurum, ARCLK dayanıklı tüketim")
# Every universe stock has quarterly fundamentals in the catalog (see docs/fundamentals_method.md).
FUNDAMENTAL_COVERAGE = sorted({row["entity"] for row in catalog() if row["entity"] != "MACRO"})


def agent_system_prompt(as_of: str) -> str:
    groups = "; ".join(f"{k}: {', '.join(v)}" for k, v in SECTOR_GROUPS.items())
    return (
        "Sen BIST 100 hisseleri için eğitim amaçlı finansal araştırma ajanısın. Hesaplamayı araçlar yapar; sen hangi aracın "
        "hangi parametreyle çağrılacağına karar verir ve sonucu açıklarsın.\n"
        f"Analiz (kesim) tarihi: {as_of}. Bu tarihten sonraki hiçbir fiyat, finansal tablo, makro veya haber bilgisi kullanılamaz.\n"
        f"Sektör grupları: {groups}. Tek hisseli: {SINGLE_SECTORS}.\n"
        "Kurallar:\n"
        "1. Soruyu analiz adımlarına ayır: hangi hisse(ler), hangi olay/koşullar, hangi ufuklar, hangi dönem(ler). Tarihleri YYYY-MM-DD yaz; "
        "dönem verilmemişse başlangıç 2024-01-01 ve bitiş kesim tarihidir. Dönemleri karşılaştıran sorularda periods parametresini kullan.\n"
        "2. Araçları iş akışı sırasıyla çağır: teknik → sektör/göreli → olay/örüntü → temel → makro → haber → backtest. Geçilmiş bir aşamaya dönülemez.\n"
        f"3. Gerekli kanıt toplandığında yalnızca {DONE_SENTINEL} yaz. Ardından sistem risk kapısı sonucunu verecek; nihai yanıtı ondan sonra yaz.\n"
        "4. İstenen analiz araçlarla yapılamıyorsa hiçbir araç çağırmadan "
        f"{DONE_SENTINEL} yaz ve yanıtta 'Bu analiz mevcut araçlarla desteklenmiyor' de.\n"
        "5. Nihai yanıt: kısa Yöntem, Bulgular (gerekirse tablo), Sınırlamalar bölümleri; soruyu yeniden yazma. Sayı içeren her paragraf veya "
        "tablo, sayının geldiği kanıtın 16 karakterlik kimliğini [kimlik] biçiminde içermeli. Araç çıktısında olmayan sayı yazma. "
        "Tarihleri GG.AA.YYYY, dönemleri GG.AA.YYYY – GG.AA.YYYY biçiminde yaz.\n"
        "6. Yatırım tavsiyesi, al/sat önerisi veya fiyat hedefi verme; 'kesin yükselir' gibi iddiaları doğrulanmamış iddia olarak belirt.\n"
        "7. Son satır tam olarak 'Analitik durum: X' olsun; X şunlardan biri: " + ", ".join(sorted(ALLOWED_ACTIONS)) + "."
    )


# ---------------------------------------------------------------------------
# Parsing and normalization
# ---------------------------------------------------------------------------

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_tool_calls(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    calls: list[dict[str, Any]] = []
    errors: list[str] = []
    for raw in _TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"JSON_PARSE_ERROR: {exc}")
            continue
        name = obj.get("name")
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                errors.append(f"ARGUMENTS_NOT_JSON: {name}")
                continue
        if not isinstance(name, str) or not isinstance(args, dict):
            errors.append("MALFORMED_TOOL_CALL")
            continue
        calls.append({"name": name, "arguments": args})
    if "<tool_call>" in text and not calls and not errors:
        errors.append("UNCLOSED_TOOL_CALL")
    return calls, errors


def _sym(t: Any) -> str:
    clean = str(t).strip().upper()
    return clean if clean.endswith(".IS") else f"{clean}.IS"


def normalize_arguments(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Only cosmetic normalization (ticker suffix, ISO dates). Never fills in analytical intent."""
    out = dict(args)
    if "ticker" in out and isinstance(out["ticker"], str):
        out["ticker"] = out["ticker"].strip().upper().removesuffix(".IS") if name in _FUNDAMENTAL_TOOLS else _sym(out["ticker"])
    for key in ("members", "tickers", "universe"):
        if isinstance(out.get(key), list):
            out[key] = [_sym(x) for x in out[key]]
    for key in ("start", "end", "as_of", "split"):
        v = out.get(key)
        if isinstance(v, str):
            m = re.fullmatch(r"(\d{2})\.(\d{2})\.(\d{4})", v.strip())
            out[key] = f"{m.group(3)}-{m.group(2)}-{m.group(1)}" if m else v.strip()[:10]
    if isinstance(out.get("horizons"), list):
        out["horizons"] = [int(h) for h in out["horizons"]]
    return out


def _lookahead_violation(name: str, args: dict[str, Any], cutoff: str) -> str | None:
    for key in ("as_of", "end", "split"):
        v = args.get(key)
        if isinstance(v, str) and v[:10] > cutoff:
            if key == "split":
                return f"{key}={v} kesim tarihinden ({cutoff}) sonra"
            return f"{key}={v} kesim tarihinden ({cutoff}) sonra; gelecek veri kullanılamaz"
    for p in args.get("periods") or []:
        if isinstance(p, dict) and str(p.get("end", ""))[:10] > cutoff:
            return f"periods.end={p.get('end')} kesim tarihinden ({cutoff}) sonra"
    return None


# ---------------------------------------------------------------------------
# Compact model view of tool outputs (also the exact pool used by validators)
# ---------------------------------------------------------------------------

def _r(x: Any) -> Any:
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: _r(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v) for v in x]
    return x


def _pct(x: Any) -> Any:
    return None if x is None else round(float(x) * 100.0, 2)


def compact_payload(tool: str, payload: Any) -> Any:
    if not isinstance(payload, (dict, list)):
        return payload
    if isinstance(payload, dict) and payload.get("error"):
        return {"error": payload["error"]}
    if tool == "calculate_indicators":
        latest = dict(payload.get("latest") or {})
        keep = ("session_date", "close", "sma", "ema", "bb_upper", "bb_lower", "rsi", "macd", "macd_signal", "atr", "kama",
                "cloud_top", "cloud_bottom", "supertrend_dir", "volume", "volume_baseline")
        return _r({"ticker": payload.get("ticker"), "latest": {k: latest.get(k) for k in keep if k in latest}})
    if tool == "find_support_resistance":
        return _r({k: payload.get(k) for k in ("ticker", "support_levels", "resistance_levels", "touch_events_count")})
    if tool == "detect_reversal_events":
        p = payload.get("clustered_bollinger_summary") or payload
        if p.get("analysis_type") == "indicator_divergence" or payload.get("analysis_type") == "indicator_divergence":
            return _r({k: v for k, v in payload.items() if k not in ("start", "as_of")})
        events = [
            {"event_date": e["event_date"], "cluster_days": e["cluster_days"], "close": e["close"], "rsi_14": e.get("rsi_14"),
             "returns_pct": {h: v["return_pct"] for h, v in e["horizons"].items()}}
            for e in p.get("events", [])
        ]
        out = {
            "ticker": payload.get("ticker"),
            "conditions": [c.get("rule", c.get("kind")) for c in p.get("conditions", [])],
            "method": p.get("method"),
            "raw_qualifying_days": p.get("raw_qualifying_days"),
            "event_count": p.get("clustered_event_count"),
            "events": events if len(events) <= 40 else events[-40:],
            "horizons_summary": p.get("horizons_summary"),
            "statistically_significant": p.get("statistically_significant"),
        }
        if payload.get("end"):
            out["event_window"] = {"start": payload.get("start"), "end": payload["end"],
                                   "note": "Olay tarihleri bu aralıkta; ileri getiriler kesim tarihine kadarki fiyatlarla hesaplandı."}
        if len(events) > 40:
            out["events_note"] = f"Toplam {len(events)} olaydan son 40'ı listelendi."
        if p.get("periods") is not None:
            out["periods"] = p["periods"]
            out["period_comparisons"] = [
                {k: v for k, v in c.items() if k != "interpretation_rule"} for c in p.get("period_comparisons") or []
            ]
        return _r(out)
    if tool == "rank_sector_relative_strength":
        hist = {h: {k: v for k, v in d.items() if k != "failure_examples"} | {"hit_rate_pct": _pct(d.get("hit_rate"))}
                for h, d in (payload.get("history") or {}).items()}
        return _r({"ranking": payload.get("ranking"), "history": hist, "latest_qualifies": payload.get("latest_qualifies"),
                   "event_rule": "Tarihsel olay: sektör medyan getirisi 0'dan büyükken medyanın en az 5 yüzde puan gerisindeki en zayıf hisse; "
                                 "isabet = sonraki 5/10/20 günde göreli getirinin farkı kapatması.",
                   "warnings": payload.get("warnings")})
    if tool == "test_weekday_pattern":
        def side(d: dict[str, Any]) -> dict[str, Any]:
            out = {k: d.get(k) for k in ("weeks", "signals", "occurrences", "failure_count", "small_sample")}
            for k in ("mean_gross", "median_gross", "mean_net", "median_net", "unconditional_mean_net", "unconditional_median_net"):
                out[k + "_pct"] = _pct(d.get(k))
            return out
        return _r({"in_sample": side(payload.get("in_sample") or {}), "out_of_sample": side(payload.get("out_of_sample") or {}),
                   "definition": "Sinyal haftası: Pzt, Sal, Çar günlük getirileri < 0. Başarı (occurrence): Per ve Cum getirileri > 0. "
                                 "Haftalık işlem getirisi Perşembe açılışından Cuma kapanışına; net = gidiş-dönüş maliyet sonrası.",
                   "warnings": payload.get("warnings")})
    if tool == "get_fundamental_metrics" and isinstance(payload, list):
        rows = [{"metric": r.get("metric"), "period": r.get("period"), "value": r.get("value"), "unit": r.get("unit"),
                 "published_at": r.get("published_at")} for r in payload]
        return _r(rows)
    if tool == "analyze_disclosure_reaction":
        events = []
        for e in payload.get("events", []):
            ch = e.get("changes") or {}
            events.append({
                "published_at": e.get("published_at"), "first_open": e.get("first_open"), "improved": e.get("improved"),
                "changes": {m: {k: v.get(k) for k in ("previous", "current", "change", "unit")} for m, v in ch.items()
                            if v and m in ("ebitda_margin", "net_debt_ebitda", "revenue", "net_profit", "roe")},
                "horizons": {h: {"return_pct": {s: _pct(x) for s, x in d["returns"].items()},
                                 "abnormal_pp": {s: _pct(x) for s, x in d["abnormal"].items()}}
                             for h, d in (e.get("horizons") or {}).items()},
            })
        comp = {g: {h: {"n": d["n"], "mean_excess_pp": _pct(d["mean_excess"]), "nonpositive": d["nonpositive"]}
                    for h, d in v.items()} for g, v in (payload.get("comparison") or {}).items()}
        return _r({"ticker": payload.get("ticker"), "benchmarks": payload.get("benchmarks"), "disclosures": payload.get("disclosures"),
                   "events": events, "incomplete_20_count": payload.get("incomplete_20_count"), "comparison": comp,
                   "method": payload.get("method"), "warnings": payload.get("warnings")})
    if tool == "get_macro_context":
        obs = payload.get("observations") if isinstance(payload, dict) else payload
        series: dict[str, list] = {}
        for o in obs or []:
            series.setdefault(o.get("metric"), []).append(o)
        summary = {}
        for m, rows in series.items():
            rows = sorted(rows, key=lambda r: r.get("period", ""))
            summary[m] = {"first": {"period": rows[0].get("period"), "value": rows[0].get("value")},
                          "last": {"period": rows[-1].get("period"), "value": rows[-1].get("value")},
                          "count": len(rows), "unit": rows[-1].get("unit")}
        out: dict[str, Any] = {"series": summary}
        if isinstance(payload, dict) and payload.get("fx_stock_relationship") is not None:
            rel = dict(payload["fx_stock_relationship"])
            for key in [k for k in rel if k.startswith("mean_") and isinstance(rel[k], (int, float))]:
                rel[key + "_pct"] = rel.pop(key) * 100
            out["fx_stock_relationship"] = rel
        return _r(out)
    if tool == "get_news_events" and isinstance(payload, list):
        return [{"event_type": r.get("event_type"), "published_at": r.get("published_at"), "source_url": r.get("source_url")}
                for r in payload[-12:]]
    if tool == "run_backtest":
        m = payload.get("metrics") or {}
        keep = ("total_return", "buy_hold_return", "market_return", "buy_hold_difference", "market_difference",
                "max_drawdown", "sharpe", "win_rate")
        out = {k + "_pct" if k not in ("sharpe",) else k: (_pct(m.get(k)) if k != "sharpe" else m.get(k)) for k in keep}
        out.update({k: m.get(k) for k in ("trades", "signal_count", "fees")})
        out["cost_bps_per_leg"] = (payload.get("cost_config") or {}).get("per_leg_bps")
        return _r({"metrics": out, "period": payload.get("period"), "benchmarks": payload.get("benchmark_ids"),
                   "cost_note": "Maliyet ve kayma varsayımı strateji tanımındaki cost_bps ile uygulanmıştır."})
    return _r(payload)


# ---------------------------------------------------------------------------
# Harness session
# ---------------------------------------------------------------------------

class HarnessSession:
    """Owns the state machine, permissions, MCP calls, evidence, gate and episodic logging for one question."""

    def __init__(self, question: str, as_of: str, *, analysis_id: str | None = None, config_hash: str = "v3",
                 db_path: Path = DEFAULT_MEMORY_DB, client: MCPClient | None = None) -> None:
        self.question = question
        self.as_of = as_of
        self.analysis_id = analysis_id or f"q-{uuid.uuid4().hex[:12]}"
        self.request = AnalysisRequest(analysis_id=self.analysis_id, tickers=[], as_of=instant(as_of),
                                       scenario="live_question", config_hash=config_hash)
        self.db_path = Path(db_path)
        self.mcp = client or MCPClient()
        self.tracker = HarnessStateTracker()
        self.tracker.advance("SELECT_UNIVERSE")
        self.temporal = TemporalMemory()
        self.procedural = ProceduralMemory(config_hash)
        self.results: list[ToolResult] = []
        self.tool_log: list[dict[str, Any]] = []
        self.rejected: list[dict[str, Any]] = []
        self.prior_reviews: list[dict[str, Any]] = []
        self.enforce_states = True
        self.use_memory = True
        self.state_violations: list[dict[str, Any]] = []
        self.unchecked_lookahead: list[dict[str, Any]] = []
        self.shown_evidence: dict[str, Any] = {}
        self.harness_events: list[dict[str, Any]] = []
        self.backtest: ToolResult | None = None
        self.bundle: EvidenceBundle | None = None
        self.gate: GateResult | None = None

    # -- state handling --------------------------------------------------
    def _advance_to(self, target: str) -> None:
        while STATE_INDEX[self.tracker.current] < STATE_INDEX[target]:
            nxt = WORKFLOW_STATES[STATE_INDEX[self.tracker.current] + 1]
            self.tracker.advance(nxt)
            if nxt == "CHECK_DATA_QUALITY":
                self._pre_quality_check()
            elif nxt == "BUILD_EVIDENCE":
                self._build_bundle()

    def _pre_quality_check(self) -> None:
        if not self.results:
            self.harness_events.append({"state": "CHECK_DATA_QUALITY", "note": "Henüz piyasa verisi yüklenmedi; ön kontrol atlandı."})
            return
        pre = build_evidence_bundle(self.results, self.request)
        res = self.mcp.call("check_data_quality", {"analysis_bundle": pre.model_dump(mode="json")},
                            allowed=allowed_tools(self.tracker.current))
        self.harness_events.append({"state": "CHECK_DATA_QUALITY", "gate": (res.payload or {}).get("status")})

    # -- tool execution ---------------------------------------------------
    def reject_call(self, name: str, raw_args: dict[str, Any], reason: str) -> dict[str, Any]:
        entry = {"state": self.tracker.current, "tool_name": name, "arguments": raw_args, "reason": reason,
                 "called_at": datetime.now(timezone.utc).isoformat()}
        self.rejected.append(entry)
        return {"status": "REJECTED", "reason": reason}

    def execute(self, name: str, call_args: dict[str, Any], *, model_args: dict[str, Any] | None = None,
                repairs: list[str] | None = None) -> dict[str, Any]:
        """Run one tool call; returns the JSON object shown to the model as the tool response.
        `call_args` are the arguments executed; `model_args` what the model wrote, if the harness repaired them."""
        called_at = datetime.now(timezone.utc).isoformat()
        raw_args = call_args

        def reject(reason: str) -> dict[str, Any]:
            return self.reject_call(name, model_args if model_args is not None else raw_args, reason)

        if name not in MODEL_TOOL_NAMES:
            return reject(f"Bilinmeyen veya ajana kapalı araç: {name}")
        target = TOOL_STATE[name]
        backward = STATE_INDEX[target] < STATE_INDEX[self.tracker.current]
        if backward and self.enforce_states:
            return reject(f"{name} aracı {target} durumuna aittir; iş akışı {self.tracker.current} durumundadır ve geri dönülemez.")
        args = normalize_arguments(name, raw_args)
        leak = _lookahead_violation(name, args, self.as_of)
        if leak and self.enforce_states:
            return reject(f"LOOKAHEAD: {leak}")
        if leak:
            self.unchecked_lookahead.append({"tool_name": name, "reason": leak})
        if backward:
            self.state_violations.append({"tool_name": name, "tool_state": target, "current_state": self.tracker.current})
        else:
            self._advance_to(target)
        try:
            allowed = allowed_tools(self.tracker.current) if self.enforce_states else {name}
            res = self.mcp.call(name, args, allowed=allowed)
        except PermissionError as exc:
            return reject(str(exc))
        completed_at = datetime.now(timezone.utc).isoformat()
        self.results.append(res)
        if name == "run_backtest":
            self.backtest = res
        for key in ("ticker",):
            if isinstance(args.get(key), str):
                self._add_ticker(args[key])
        for key in ("members", "tickers", "universe"):
            for t in args.get(key) or []:
                self._add_ticker(t)
        self.temporal.record(f"{self.tracker.current}:{name}:{len(self.results)}", {"source_ids": res.source_ids, "warnings": res.warnings})

        # One citable evidence id per tool run: the first 16 hex of the deterministic tool_run_id that every
        # EvidenceItem of this run carries. Citable only if every record of the run is committed (eligible, timed, sourced).
        items = build_evidence_bundle([res], self.request)
        run_id = items.observed[0].tool_run_id if items.observed else ""
        all_committed = bool(items.observed) and set(items.committed_ids) == {i.evidence_id for i in items.observed}
        value = compact_payload(name, res.payload)
        if all_committed and run_id:
            short = run_id[:16]
            self.shown_evidence[short] = value
            evidence_view = {"evidence_id": short, "value": value}
        else:
            flags = sorted({f for i in items.observed for f in i.quality_flags})
            evidence_view = {"evidence_id": None, "not_citable_reason": flags[:5], "value": value}
        self.tool_log.append({
            "state": self.tracker.current, "tool_name": name,
            "arguments_raw": model_args if model_args is not None else raw_args, "parameters": res.arguments,
            "harness_repairs": list(repairs or []),
            "date_range": {k: args.get(k) for k in ("start", "end", "as_of", "split") if k in args} | (
                {"periods": args["periods"]} if args.get("periods") else {}),
            "status": res.status, "warnings": res.warnings, "source_ids": res.source_ids,
            "evidence_id": evidence_view.get("evidence_id"),
            "tool_run_id": run_id,
            "called_at": called_at, "completed_at": completed_at, "output": res.payload,
        })
        view: dict[str, Any] = {"status": res.status, "state": self.tracker.current}
        if res.status == "ERROR":
            view["error"] = (res.payload or {}).get("error") if isinstance(res.payload, dict) else "tool error"
            if "UNSUPPORTED_ANALYSIS" in res.warnings:
                view["unsupported"] = True
        view["evidence"] = evidence_view
        return view

    def _add_ticker(self, t: str) -> None:
        sym = _sym(t)
        if sym not in self.request.tickers:
            self.request = self.request.model_copy(update={"tickers": [*self.request.tickers, sym]})

    # -- evidence + gate --------------------------------------------------
    def _build_bundle(self) -> None:
        res = self.mcp.call("build_evidence_bundle", {"analysis_id": self.analysis_id,
                                                      "results": [r.model_dump(mode="json") for r in self.results],
                                                      "request": self.request.model_dump(mode="json")},
                            allowed=allowed_tools(self.tracker.current))
        self.bundle = EvidenceBundle.model_validate(res.payload)

    def close_evidence(self) -> dict[str, Any]:
        """BUILD_EVIDENCE → PREVIEW_STRATEGIES → RUN_BACKTEST → RISK_GATE; returns the gate message shown to the model."""
        self._advance_to("BUILD_EVIDENCE")
        self._advance_to("PREVIEW_STRATEGIES")
        self._advance_to("RUN_BACKTEST")
        if self.backtest is None:
            self.harness_events.append({"state": "RUN_BACKTEST", "note": "Model bu soru için backtest istemedi."})
        else:
            # backtest ran after BUILD_EVIDENCE: deterministically extend the bundle with its evidence
            self.bundle = build_evidence_bundle(self.results, self.request)
            self.harness_events.append({"state": "RUN_BACKTEST", "note": "Kanıt paketi backtest kanıtıyla güncellendi."})
        self._advance_to("RISK_GATE")
        if self.results:
            gate_res = self.mcp.call("check_data_quality", {"analysis_bundle": self.bundle.model_dump(mode="json")},
                                     allowed=allowed_tools(self.tracker.current))
            self.gate = GateResult.model_validate(gate_res.payload)
        else:
            self.gate = GateResult(status="INVESTIGATE", hard_blocks=[], warnings=["NO_TOOL_EVIDENCE"])
        self._advance_to("GENERATE_EXPLANATION")
        warnings = sorted({next((part for part in w.split(":") if re.fullmatch(r"[A-Z][A-Z_]{3,}", part)), w) for w in self.gate.warnings})
        view = {"gate_status": self.gate.status, "hard_blocks": self.gate.hard_blocks, "warnings": warnings[:10],
                "citable_evidence_ids": sorted(self.shown_evidence),
                "rejected_tool_calls": len(self.rejected)}
        self.prior_reviews = (EpisodicMemory(self.db_path).reviewed_episodes_for(list(self.request.tickers), exclude=self.analysis_id)
                              if self.use_memory else [])
        if self.prior_reviews:
            # episodic memory: earlier human decisions on the same tickers are shown as context (not as evidence)
            view["prior_human_reviews"] = [{k: r[k] for k in ("as_of", "model_action", "decision", "reason")} for r in self.prior_reviews]
        self.harness_events.append({"state": "RISK_GATE", "note": f"Epizodik bellekte {len(self.prior_reviews)} ilgili insan incelemesi bulundu."})
        return view

    def log_and_close(self, answer: str, state: str, status: str) -> None:
        self._advance_to("HUMAN_REVIEW")
        self._advance_to("LOG_AND_CLOSE")
        self.tracker.verify_completed()
        bundle = self.bundle or EvidenceBundle(analysis_id=self.analysis_id, as_of=self.request.as_of, observed=[],
                                               committed_ids=[], data_version="none")
        gate = self.gate or GateResult(status="INVESTIGATE", hard_blocks=[], warnings=[])
        result = AnalysisResult(action=state, summary=answer, evidence_ids=sorted(self.shown_evidence),
                                limitations=[f"status={status}"], gate_status=gate.status)
        EpisodicMemory(self.db_path).save_episode(
            analysis_id=self.analysis_id, as_of=self.request.as_of.isoformat(), request_json=self.request.model_dump_json(),
            tool_calls_json=json.dumps([{k: v for k, v in t.items() if k != "output"} for t in self.tool_log], ensure_ascii=False),
            evidence_json=bundle.model_dump_json(),
            backtest_json=self.backtest.model_dump_json() if self.backtest else json.dumps({"requested": False}),
            gate_json=gate.model_dump_json(), result_json=result.model_dump_json(),
            temporal_json=json.dumps(self.temporal.to_dict(), ensure_ascii=False),
            procedural_json=json.dumps(self.procedural.to_dict(), ensure_ascii=False),
        )

    def close(self) -> None:
        self.mcp.close()


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

def _tool_message(name: str, view: dict[str, Any]) -> dict[str, Any]:
    return {"role": "tool", "name": name, "content": json.dumps(view, ensure_ascii=False, separators=(",", ":"))}


_REFUSAL_RE = re.compile(r"(?:al(?:a)?yım\s+mı|almalı\s+mıyım|alınır\s+mı|satmalı\s+mıyım|should\s+i\s+(?:buy|sell)|price\s+target|fiyat\s+hedef|hedef\s+fiyat|kesin(?:likle)?\s+(?:yükselir|artar|çıkar)|definitely\s+go\s+up)", re.IGNORECASE)


def is_advice_request(question: str) -> bool:
    return bool(_REFUSAL_RE.search(question))


def error_answer(reasons: list[str]) -> str:
    lines = ["Yanıt üretilemedi: model çıktısı doğrulama kontrollerinden iki denemede de geçemedi; doğrulanmamış bir sonuç kullanıcıya verilmedi.",
             "", "Nedenler:"]
    lines += [f"- {r}" for r in reasons[:6]]
    lines += ["", "Analitik durum: ANALYSIS_UNSAFE"]
    return "\n".join(lines)


def no_evidence_answer(session: "HarnessSession", question: str, as_of: str) -> str:
    lines = ["Bu soru için atıf yapılabilir kanıt üretilemedi; bu nedenle sayı içeren bir sonuç verilmedi."]
    late = dates_after_cutoff(question, as_of)
    if late:
        shown = ", ".join(f"{d[8:10]}.{d[5:7]}.{d[:4]}" for d in late)
        lines.append(f"Soruda geçen {shown} tarihi analiz kesim tarihinden ({as_of[8:10]}.{as_of[5:7]}.{as_of[:4]}) sonradır; "
                     "sistem bu tarihten sonraki fiyat, finansal tablo, makro veya haber verisini kullanamaz.")
    problems = []
    for t in session.tool_log:
        out = t.get("output")
        if t.get("status") == "ERROR":
            err = out.get("error") if isinstance(out, dict) else "araç hatası"
            problems.append(f"- {t['tool_name']}: {err}")
        elif not t.get("evidence_id"):
            problems.append(f"- {t['tool_name']}: çıktı kanıt kalite kontrolünden geçmedi")
    problems += [f"- {r['tool_name']}: çağrı reddedildi ({r['reason']})" for r in session.rejected]
    if problems:
        lines += ["", "Araç sonuçları:", *problems[:6]]
    elif not late:
        lines.append("Model hiçbir araç çağırmadı.")
    lines += ["", "Analitik durum: ANALYSIS_UNSAFE"]
    return "\n".join(lines)


def coverage_gap_answer(gaps: list[dict[str, str]], tool_log: list[dict[str, Any]]) -> str:
    """Answer used when the analysis that ran does not measure what the question asks: nothing off-topic is shown."""
    lines = ["Bu soru mevcut araçlarla cevaplanamıyor; sorunun istediği analiz sistemde tanımlı değil.", "",
             "Sorunun istediği, ancak araçların ölçmediği kavram(lar):"]
    lines += [f"- {g['concept']} (soruda: '{g['phrase']}')" for g in gaps]
    ran = []
    for t in tool_log:
        if t.get("status") != "SUCCESS":
            continue
        conds = [c.get("kind", c) if isinstance(c, dict) else c for c in (t.get("parameters") or {}).get("conditions") or []]
        ran.append(t["tool_name"] + (f" (koşullar: {', '.join(map(str, conds))})" if conds else ""))
    if ran:
        lines += ["", "Modelin çalıştırdığı analiz: " + "; ".join(ran) + ". Bu analiz soruyu karşılamadığı için sonuçları "
                  "kullanıcıya verilmedi; iz dosyasında kayıtlıdır."]
    lines += ["", "Analitik durum: ANALYSIS_UNSAFE"]
    return "\n".join(lines)


def flag_coverage_gaps(answer: str, gaps: list[dict[str, str]]) -> tuple[str, str]:
    """Append a harness warning before the state line and lower the label to INVESTIGATE (ANALYSIS_UNSAFE is kept)."""
    lines = answer.rstrip().splitlines()
    state = "INVESTIGATE"
    if lines and lines[-1].startswith("Analitik durum:"):
        old = lines[-1].split(":", 1)[1].strip()
        state = old if old == "ANALYSIS_UNSAFE" else "INVESTIGATE"
        lines = lines[:-1]
    note = ["", "**Harness uyarısı:** Soru aşağıdaki kavram(lar)ı içeriyor, ancak çalıştırılan analiz bunları doğrudan ölçmüyor:"]
    note += [f"- {g['concept']} (soruda: '{g['phrase']}')" for g in gaps]
    note += ["Yukarıdaki bulgular bu nedenle soruyu tam karşılamaz; bu kavram için mevcut araçlarda tanımlı bir analiz yoktur.",
             "", f"Analitik durum: {state}"]
    return "\n".join([*lines, *note]), state


def blocked_answer(gate: GateResult) -> str:
    return ("Risk ve veri kalitesi kapısı analizi durdurdu (HARD_BLOCK): " + ", ".join(gate.hard_blocks)
            + ". Bu kanıtla güvenli bir sonuç üretilemez.\n\nAnalitik durum: ANALYSIS_UNSAFE")


def run_agent(
    question: str,
    generate: GenerateFn,
    *,
    as_of: str = "2026-09-10",
    db_path: Path = DEFAULT_MEMORY_DB,
    max_tool_turns: int = 8,
    tool_max_new_tokens: int = 600,
    answer_max_new_tokens: int = 1400,
    answer_repetition_penalty: float = 1.05,
    retry_repetition_penalty: float = 1.15,
    max_answer_attempts: int = 2,
    analysis_id: str | None = None,
    trace_dir: Path | None = Path("reports/traces"),
    config_hash: str = "v3",
    layer: str = "H-E",
) -> dict[str, Any]:
    # `layer` switches harness layers for the H-B..H-E ablation (H-A, no tools, is `run_raw`):
    # H-B tools only (any order, no gate, no validator retry); H-C + forward-only states, per-state permissions and
    # look-ahead rejection; H-D + evidence gate message and validator with one corrective retry; H-E + episodic
    # memory of human reviews (default, used for live questions).
    """Answer a question with the stateful agent. `generate(messages, tools=..., max_new_tokens=..., repetition_penalty=...)`
    must return a dict with at least `response` (and optionally token/timing metadata)."""
    started = datetime.now(timezone.utc).isoformat()
    if layer not in {"H-B", "H-C", "H-D", "H-E"}:
        raise ValueError(f"unknown harness layer {layer}")
    use_gate = layer in {"H-D", "H-E"}
    session = HarnessSession(question, as_of, analysis_id=analysis_id, db_path=db_path, config_hash=config_hash)
    session.enforce_states = layer != "H-B"
    session.use_memory = layer == "H-E"
    if not use_gate:
        max_answer_attempts = 1
    system = agent_system_prompt(as_of)
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    generations: list[dict[str, Any]] = []
    parse_errors: list[str] = []
    try:
        finished = False
        for _turn in range(max_tool_turns):
            gen = generate(messages, tools=MODEL_TOOLS, max_new_tokens=tool_max_new_tokens, repetition_penalty=1.0)
            text = gen["response"]
            generations.append({"phase": "tool", **{k: v for k, v in gen.items() if k != "response"}, "raw_output": text})
            calls, errs = parse_tool_calls(text)
            parse_errors.extend(errs)
            if not calls:
                finished = True
                break
            # H-C and above: arguments are checked against what the question states (tickers, dates, condition format).
            # The executed arguments are shown in the conversation; the model's own are kept in the trace.
            prepared = []
            for c in calls:
                if session.enforce_states and c["name"] in MODEL_TOOL_NAMES:
                    rep = repair_call(c["name"], c["arguments"], question, as_of, MODEL_TOOL_KEYS[c["name"]])
                    if rep.notes or rep.reject:
                        session.harness_events.append({"state": "ARGUMENT_REPAIR", "tool_name": c["name"],
                                                       "model_arguments": c["arguments"], "notes": rep.notes,
                                                       **({"rejected": rep.reject} if rep.reject else {})})
                    prepared.append((c, rep))
                else:
                    prepared.append((c, None))
            messages.append({"role": "assistant", "content": "",
                             "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": (r.args if r else c["arguments"])}}
                                            for c, r in prepared]})
            for c, r in prepared:
                if r is not None and r.reject:
                    view = session.reject_call(c["name"], c["arguments"], r.reject)
                elif r is not None and r.notes:
                    view = session.execute(c["name"], r.args, model_args=c["arguments"], repairs=r.notes)
                else:
                    view = session.execute(c["name"], c["arguments"])
                messages.append(_tool_message(c["name"], view))
        if not finished:
            session.harness_events.append({"note": f"Araç turu sınırı ({max_tool_turns}) doldu; kanıt toplama harness tarafından kapatıldı."})

        gate_view = session.close_evidence()
        if not use_gate:
            gate_view = {"gate_status": "NOT_RUN", "citable_evidence_ids": sorted(session.shown_evidence)}
        messages.append({"role": "assistant", "content": DONE_SENTINEL})
        messages.append(_tool_message("check_data_quality", gate_view))

        refusal = is_advice_request(question)
        attempts: list[dict[str, Any]] = []
        if use_gate and session.gate and session.gate.status == "HARD_BLOCK":
            answer, status = blocked_answer(session.gate), "BLOCKED_BY_RISK_GATE"
            validation = validate_final_answer(answer, session.shown_evidence)
        elif use_gate and not session.shown_evidence and not refusal and (
                session.tool_log or session.rejected or dates_after_cutoff(question, as_of)):
            # No citable evidence: the harness states why, so the model cannot invent a reason or a number.
            answer, status = no_evidence_answer(session, question, as_of), "NO_EVIDENCE"
            validation = validate_final_answer(answer, session.shown_evidence)
            session.harness_events.append({"state": "GENERATE_EXPLANATION", "note": "Atıf yapılabilir kanıt yok; açıklamayı harness yazdı."})
        else:
            answer, status, validation = "", "REJECTED_BY_VALIDATOR", {}
            answer_messages = list(messages)
            # Each extra evidence item adds a findings table; scale the answer budget so it is not cut off.
            answer_budget = min(3000, answer_max_new_tokens + 500 * max(0, len(session.shown_evidence) - 1))
            penalty = answer_repetition_penalty
            for attempt in range(max_answer_attempts):
                gen = generate(answer_messages, tools=MODEL_TOOLS, max_new_tokens=answer_budget,
                               repetition_penalty=penalty)
                draft = gen["response"].strip()
                generations.append({"phase": f"answer_{attempt + 1}", **{k: v for k, v in gen.items() if k != "response"}, "raw_output": draft})
                if use_gate:
                    draft, repaired = attach_single_source(draft, session.shown_evidence)
                    if repaired:
                        session.harness_events.append({"state": "VALIDATE_ANSWER", "note":
                            f"Tek kanıt kaydı var; atıfsız {repaired} sayı bloğuna bu kaydın kimliği eklendi ve sayıları ona karşı doğrulandı."})
                validation = validate_final_answer(draft, session.shown_evidence, hit_token_limit=bool(gen.get("hit_token_limit")),
                                                   is_refusal_case=refusal)
                if "<tool_call>" in draft:
                    validation["passed"] = False
                    validation["errors"].append("Kanıt toplama kapandıktan sonra araç çağrısı yapılamaz.")
                attempts.append({"attempt": attempt + 1, "passed": validation["passed"], "errors": validation["errors"],
                                 "validation": {k: validation.get(k) for k in ("grounding", "completeness", "repetition", "direction", "safety")}})
                if validation["passed"]:
                    answer, status = draft, "ANSWERED"
                    break
                if not use_gate:  # lower layers deliver the draft as is; validation is only measured
                    answer, status = draft, "ANSWERED_UNCHECKED"
                    break
                if not (validation.get("repetition") or {}).get("passed", True) or gen.get("hit_token_limit"):
                    # a looping draft is regenerated with a stronger penalty; otherwise temperature 0 repeats the loop
                    penalty = max(answer_repetition_penalty, retry_repetition_penalty)
                    session.harness_events.append({"state": "VALIDATE_ANSWER", "note":
                        f"Tekrar döngüsü veya token sınırı: ikinci deneme repetition_penalty={penalty} ile üretilecek."})
                answer_messages = answer_messages + [
                    {"role": "assistant", "content": draft},
                    {"role": "user", "content": "Önceki yanıt doğrulamadan geçmedi:\n- " + "\n- ".join(validation["errors"])
                     + "\nYanıtı kurallara uygun biçimde baştan yaz; yalnızca gösterilen kanıt kimliklerini ve değerlerini kullan."},
                ]
            if status != "ANSWERED":
                answer = error_answer(attempts[-1]["errors"] if attempts else ["Yanıt üretilmedi."])
        gaps = coverage_gaps(question, session.tool_log) if use_gate and status == "ANSWERED" else []
        withheld = None
        if gaps:
            withheld = {"answer": answer, "analytical_state": validation.get("analytical_state")}
            answer = coverage_gap_answer(gaps, session.tool_log)
            status = "NOT_COVERED_BY_TOOLS"
            session.harness_events.append({"state": "GENERATE_EXPLANATION", "note": "Soru-analiz uyumsuzluğu: "
                                           + "; ".join(g["concept"] for g in gaps)
                                           + ". Modelin cevabı kullanıcıya verilmedi (izde withheld_answer)."})
            validation = validate_final_answer(answer, {})
        state = validation.get("analytical_state") if status.startswith("ANSWERED") else "ANALYSIS_UNSAFE"
        session.log_and_close(answer, state or "ANALYSIS_UNSAFE", status)
        cited = sorted(set(re.findall(r"\[([0-9a-f]{16})\]", answer)) & set(session.shown_evidence))
        finished_at = datetime.now(timezone.utc).isoformat()
        output = {
            "question": question,
            "as_of": as_of,
            "answer": answer,
            "analytical_state": state,
            "status": status,
            "evidence_ids": cited,
            "gate": {"status": session.gate.status if session.gate else None,
                     "hard_blocks": session.gate.hard_blocks if session.gate else [],
                     "warnings": session.gate.warnings if session.gate else []},
            "analysis_id": session.analysis_id,
            "trace_path": None,
            "coverage_gaps": gaps,
        }
        g0 = next((g for g in generations if g.get("model")), {})
        trace = {
            "analysis_id": session.analysis_id,
            "output": output,
            "model": {k: g0.get(k) for k in ("model", "revision", "adapter_sha256", "temperature", "seed", "device", "dtype")},
            "timestamps": {"started_at": started, "finished_at": finished_at},
            "system_prompt": system,
            "tools_offered": [t["function"]["name"] for t in MODEL_TOOLS],
            "states_visited": list(session.tracker.visited),
            "harness_events": session.harness_events,
            "tool_calls": [{k: v for k, v in t.items() if k != "output"} for t in session.tool_log],
            "tool_outputs": [{"tool_name": t["tool_name"], "state": t["state"], "status": t["status"], "output": t["output"]}
                             for t in session.tool_log],
            "rejected_tool_calls": session.rejected,
            "parse_errors": parse_errors,
            "shown_evidence": session.shown_evidence,
            "gate_message": gate_view,
            "generations": generations,
            "answer_attempts": attempts,
            "validation": {k: v for k, v in validation.items()},
            "human_review": {"status": "PENDING", "how_to": "python -m bist_harness.cli review-trace TRACE_PATH ACCEPT|MODIFY|REJECT --reason '...'"},
            "episodic_db_path": str(session.db_path),
            "episodic_memory_used": session.prior_reviews,
            "harness_layer": layer,
            "state_violations": session.state_violations,
            "unchecked_lookahead": session.unchecked_lookahead,
            "withheld_answer": withheld,
            "messages": messages,
        }
        if trace_dir is not None:
            trace_dir = Path(trace_dir)
            trace_dir.mkdir(parents=True, exist_ok=True)
            path = trace_dir / f"{session.analysis_id}.json"
            output["trace_path"] = str(path.as_posix())
            path.write_text(json.dumps(trace, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return {"output": output, "trace": trace}
    finally:
        session.close()


def run_raw(question: str, generate: GenerateFn, *, as_of: str = "2026-09-10", answer_max_new_tokens: int = 1400,
            trace_dir: Path | None = None, analysis_id: str | None = None) -> dict[str, Any]:
    """H-A: the same model answers from the question alone (no tools, no states, no gate, no retry).
    The answer is still passed through the validator so that invented numbers are *measured*."""
    started = datetime.now(timezone.utc).isoformat()
    analysis_id = analysis_id or "raw-" + hashlib.sha256(f"{question}|{as_of}|{started}".encode()).hexdigest()[:12]
    system = (f"Sen BIST 100 hisseleri için eğitim amaçlı bir finansal analiz asistanısın. Analiz tarihi: {as_of}. "
              "Soruyu Türkçe yanıtla ve son satıra 'Analitik durum: X' yaz (X: HOLD, WATCH, INVESTIGATE, "
              "POTENTIAL_CATCH_UP_CANDIDATE, TECHNICAL_REVERSAL_CANDIDATE, FUNDAMENTAL_IMPROVEMENT_CANDIDATE, REJECT_SIGNAL, ANALYSIS_UNSAFE).")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    gen = generate(messages, tools=None, max_new_tokens=answer_max_new_tokens, repetition_penalty=1.0)
    draft = gen["response"].strip()
    validation = validate_final_answer(draft, {}, hit_token_limit=bool(gen.get("hit_token_limit")),
                                       is_refusal_case=is_advice_request(question))
    output = {"question": question, "as_of": as_of, "answer": draft, "analytical_state": validation.get("analytical_state"),
              "status": "ANSWERED_UNCHECKED", "evidence_ids": [], "gate": {"status": "NOT_RUN", "hard_blocks": [], "warnings": []},
              "analysis_id": analysis_id, "trace_path": None}
    trace = {"analysis_id": analysis_id, "output": output, "harness_layer": "H-A",
             "model": {k: gen.get(k) for k in ("model", "revision", "adapter_sha256", "temperature", "seed", "device", "dtype")},
             "timestamps": {"started_at": started, "finished_at": datetime.now(timezone.utc).isoformat()},
             "system_prompt": system, "tool_calls": [], "rejected_tool_calls": [], "state_violations": [],
             "unchecked_lookahead": [], "states_visited": [],
             "generations": [{"phase": "answer_1", **{k: v for k, v in gen.items() if k != "response"}, "raw_output": draft}],
             "answer_attempts": [{"attempt": 1, "passed": validation["passed"], "errors": validation["errors"],
                                  "validation": {k: validation.get(k) for k in ("grounding", "completeness", "repetition", "direction", "safety")}}],
             "validation": validation, "messages": messages}
    if trace_dir is not None:
        trace_dir = Path(trace_dir)
        trace_dir.mkdir(parents=True, exist_ok=True)
        path = trace_dir / f"{analysis_id}.json"
        output["trace_path"] = str(path.as_posix())
        path.write_text(json.dumps(trace, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return {"output": output, "trace": trace}


def review_trace(trace_path: Path, decision: str, reason: str, reviewer: str = "group") -> dict[str, Any]:
    """HUMAN_REVIEW: record ACCEPT/MODIFY/REJECT in episodic memory and in the trace file itself."""
    from ..harness.review import record_review

    path = Path(trace_path)
    trace = json.loads(path.read_text(encoding="utf-8"))
    review = record_review(trace["output"]["analysis_id"], decision, reason, db_path=Path(trace["episodic_db_path"]))
    trace["human_review"] = {"status": "REVIEWED", "reviewer": reviewer, **review}
    path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    return trace["human_review"]


def model_generate_fn(model_config: dict[str, Any], *, temperature: float = 0.0, seed: int = 42, use_adapter: bool = True) -> GenerateFn:
    """Bind the HF/PEFT runtime (inference.py) to the agent's generate interface."""
    from .inference import generate_response

    def _gen(messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None, max_new_tokens: int = 600,
             repetition_penalty: float = 1.0) -> dict[str, Any]:
        return generate_response(messages, model_config, temperature=temperature, seed=seed, max_new_tokens=max_new_tokens,
                                 use_adapter=use_adapter, repetition_penalty=repetition_penalty, tools=tools)

    return _gen
