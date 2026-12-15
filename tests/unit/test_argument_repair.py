"""Argument completion from what the question states, and the coverage warning (llm/question_parse.py, llm/repair.py)."""

from bist_harness.llm.agent import MODEL_TOOL_KEYS, flag_coverage_gaps
from bist_harness.llm.question_parse import dates_after_cutoff, find_tickers, parse_periods
from bist_harness.llm.repair import coverage_gaps, normalize_conditions, repair_call

AS_OF = "2026-11-30"


def spans(q: str) -> list[tuple[str, str]]:
    return [(p.start, p.end) for p in parse_periods(q, AS_OF)]


def test_tickers_with_turkish_suffixes():
    assert find_tickers("SASA'da RSI 30'un altına indiğinde PETKM'in ve TUPRS’ün getirisi") == ["SASA", "PETKM", "TUPRS"]
    assert find_tickers("THYAO.IS ve PGSUS") == ["THYAO", "PGSUS"]
    assert find_tickers("Perakende sektöründe son 20 işlem günü") == []


def test_periods_years_ranges_and_relative_phrases():
    assert spans("2026'da 2024–2025 dönemine göre zayıfladı mı?") == [("2024-01-01", "2025-12-31"), ("2026-01-01", "2026-11-30")]
    assert spans("01.01.2024 – 31.12.2025 ile 01.01.2026 – 10.09.2026 dönemlerini karşılaştır") == [
        ("2024-01-01", "2025-12-31"), ("2026-01-01", "2026-09-10")]
    assert spans("01.01.2024 ile 10.09.2026 arasında") == [("2024-01-01", "2026-09-10")]
    assert spans("2026'nın ilk yarısında") == [("2026-01-01", "2026-06-30")]
    assert spans("2025 son çeyreğindeki") == [("2025-10-01", "2025-12-31")]
    assert spans("Eylül 2025 zirvesinde") == [("2025-09-01", "2025-09-30")]
    assert spans("geçen yıl kaç kez") == [("2025-01-01", "2025-12-31")]
    assert spans("Son bir yılda dolar") == [("2025-12-01", "2026-11-30")]
    assert spans("in 2025, and") == [("2025-01-01", "2025-12-31")]


def test_single_dates_are_not_periods_and_future_dates_are_reported():
    assert spans("Bugün 08.12.2026. THYAO'nun dünkü kapanışı") == []
    assert dates_after_cutoff("Bugün 08.12.2026. THYAO'nun dünkü kapanışı", AS_OF) == ["2026-12-08"]
    assert dates_after_cutoff("Bugün 10.09.2026", AS_OF) == []
    assert spans("son 20 işlem gününde") == []


def test_missing_ticker_filled_only_when_unambiguous():
    rep = repair_call("detect_reversal_events", {"event_type": "conditional_event", "conditions": ["bollinger_lower_touch"],
                                                 "start": "2024-01-01", "as_of": AS_OF}, "PETKM'de alt bant dokunuşu", AS_OF)
    assert rep.args["ticker"] == "PETKM.IS" and rep.reject is None
    rep = repair_call("analyze_disclosure_reaction", {"start": "2025-01-01", "as_of": AS_OF}, "TUPRS bilançoları", AS_OF)
    assert rep.args["ticker"] == "TUPRS"
    rep = repair_call("detect_reversal_events", {"event_type": "conditional_event", "start": "2024-01-01", "as_of": AS_OF},
                      "KRDMD ile EREGL karşılaştır", AS_OF)
    assert rep.reject and "KRDMD" in rep.reject


def test_two_periods_become_periods_and_weekday_split():
    q = "EREGL'de alt Bollinger bandı dokunuşlarından sonraki 10 günlük ortalama getiri, 2026'da 2024–2025 dönemine göre zayıfladı mı?"
    rep = repair_call("detect_reversal_events", {"as_of": AS_OF, "conditions": ["bollinger_lower_touch"], "event_type": "conditional_event",
                                                 "horizons": [10], "start": "2024-01-01", "ticker": "EREGL.IS"}, q, AS_OF)
    assert rep.args["periods"] == [{"start": "2024-01-01", "end": "2025-12-31"}, {"start": "2026-01-01", "end": "2026-11-30"}]
    rep = repair_call("test_weekday_pattern", {"split": "2025-01-01", "start": "2024-01-01", "ticker": "THYAO.IS", "as_of": AS_OF},
                      "THYAO'da örüntü 2024-2025'te var mıydı, 2026'da hâlâ geçerli mi?", AS_OF)
    assert rep.args["split"] == "2026-01-01" and rep.args["start"] == "2024-01-01"


def test_single_period_bounds_events_and_pair_window():
    rep = repair_call("detect_reversal_events", {"ticker": "ASELS.IS", "event_type": "conditional_event", "start": "2024-01-01",
                                                 "as_of": AS_OF, "conditions": ["bollinger_lower_touch"]},
                      "ASELS geçen yıl alt Bollinger bandına kaç kez dokundu?", AS_OF)
    assert rep.args["start"] == "2025-01-01" and rep.args["end"] == "2025-12-31" and rep.args["as_of"] == AS_OF
    rep = repair_call("compare_stock_returns", {"tickers": ["EREGL.IS", "KRDMD.IS"], "start": "2025-01-01", "as_of": AS_OF,
                                                "frequency": "monthly"}, "2025 yılında EREGL ile KRDMD", AS_OF)
    assert rep.args["as_of"] == "2025-12-31"


def test_model_dates_inside_the_question_period_are_kept():
    rep = repair_call("get_fundamental_metrics", {"ticker": "EREGL", "start": "2025-01-01", "end": "2026-06-30", "as_of": "2026-06-30"},
                      "Çelik sektöründe ... 01.01.2024 – 30.06.2026 döneminde benzer gecikmeler kapandı mı?", "2026-06-30")
    assert rep.notes == [] and rep.args["start"] == "2025-01-01"


def test_condition_format_and_unknown_same_family_kind():
    conds, notes = normalize_conditions(["rsi_lte", "threshold", 30])
    assert conds == [{"kind": "rsi_lte", "threshold": 30}] and notes
    conds, _ = normalize_conditions(["rsi_upper_touch", {"kind": "rsi_gte", "threshold": 80}])
    assert conds == [{"kind": "rsi_gte", "threshold": 80}]
    conds, _ = normalize_conditions(["bollinger_lower_touch", "gap_pp_lte_medyan"])
    assert conds == ["bollinger_lower_touch", "gap_pp_lte_medyan"]  # no partner: kept, the tool reports it unsupported


def test_null_and_unknown_arguments_are_dropped():
    rep = repair_call("detect_reversal_events", {"ticker": "SASA.IS", "event_type": "conditional_event", "start": "2024-01-01",
                                                 "as_of": AS_OF, "split": None}, "SASA", AS_OF, MODEL_TOOL_KEYS["detect_reversal_events"])
    assert "split" not in rep.args


def test_coverage_gap_flags_and_lowers_label():
    calls = [{"tool_name": "detect_reversal_events", "status": "SUCCESS",
              "parameters": {"conditions": ["bollinger_lower_touch", "bollinger_upper_touch"]}}]
    gaps = coverage_gaps("BIMAS'ta 2025 son çeyreğindeki Bollinger bant daralmasından sonraki ilk kırılım sahte kırılım mıydı?", calls)
    assert {g["phrase"] for g in gaps} == {"daralma", "kırılım"}
    text, state = flag_coverage_gaps("**Bulgular:** ...\n\nAnalitik durum: WATCH", gaps)
    assert state == "INVESTIGATE" and text.endswith("Analitik durum: INVESTIGATE") and "Harness uyarısı" in text
    assert coverage_gaps("Bitcoin ile MAVI arasındaki korelasyonu hesapla.", []) == []
    sector = [{"tool_name": "rank_sector_relative_strength", "status": "SUCCESS", "parameters": {}}]
    assert coverage_gaps("Perakende sektöründe medyanın en çok gerisinde kalan hisse hangisi?", sector) == []


def test_numeric_string_threshold():
    conds, _ = normalize_conditions(["rsi_lte", "30"])
    assert conds == [{"kind": "rsi_lte", "threshold": 30}]


def test_sector_members_follow_the_named_group_and_unknown_sectors_are_rejected():
    rep = repair_call("rank_sector_relative_strength", {"sector": "bankacılık", "members": ["AKBNK.IS", "KCHOL.IS", "TUPRS.IS"],
                                                        "horizon": 20, "as_of": AS_OF}, "Bankacılık sektöründe", AS_OF)
    assert rep.reject and "AKBNK banka" in rep.reject
    rep = repair_call("rank_sector_relative_strength", {"sector": "Çelik", "members": ["EREGL.IS"], "horizon": 20, "as_of": AS_OF},
                      "Çelik sektöründe", AS_OF)
    assert rep.reject is None and rep.args["members"] == ["EREGL.IS", "KRDMD.IS"]
    rep = repair_call("rank_sector_relative_strength", {"sector": "perakende", "members": ["BIMAS.IS", "MGROS.IS", "MAVI.IS"],
                                                        "horizon": 20, "as_of": AS_OF}, "Perakende sektöründe", AS_OF)
    assert rep.notes == []


def test_off_topic_findings_are_withheld():
    from bist_harness.llm.agent import coverage_gap_answer
    from bist_harness.llm.validators import validate_final_answer
    gaps = [{"concept": "iki hisse arasındaki göreli getiri farkı", "phrase": "gerisine düş"}]
    log = [{"tool_name": "detect_reversal_events", "status": "SUCCESS",
            "parameters": {"conditions": ["bollinger_lower_touch", {"kind": "rsi_lte", "threshold": 30}]}}]
    text = coverage_gap_answer(gaps, log)
    assert "%" not in text and "bollinger_lower_touch, rsi_lte" in text
    assert text.endswith("Analitik durum: ANALYSIS_UNSAFE")
    assert validate_final_answer(text, {})["analytical_state"] == "ANALYSIS_UNSAFE"


def test_looping_draft_is_retried_with_stronger_penalty(tmp_path):
    from bist_harness.llm.agent import run_agent
    seen = []
    loop = "**Bulgular:** " + "aday uyumsuzluklar parametre seçimine duyarlıdır; " * 40

    def gen(messages, tools=None, max_new_tokens=600, repetition_penalty=1.0):
        if messages[-1]["role"] == "user" and len(messages) == 2:
            return {"response": "KANIT_TOPLAMA_TAMAM"}
        seen.append(repetition_penalty)
        return {"response": loop, "hit_token_limit": True}

    run_agent("Merhaba, sistem nasıl çalışıyor?", gen, as_of=AS_OF, trace_dir=None, db_path=tmp_path / "m.sqlite")
    assert seen == [1.05, 1.15]
