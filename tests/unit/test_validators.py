

def test_ratio_formula_constants_are_not_claims():
    from bist_harness.llm.validators import extract_claimed_numbers
    method = ("**Yöntem:** Dönem getirisi = dönemin son işlem günü kapanışı / önceki dönemin son kapanışı - 1 "
              "(ilk dönem için başlangıçtan önceki son kapanış).")
    assert extract_claimed_numbers(method) == []
    assert extract_claimed_numbers("ROE = net kâr / özkaynak × 100") == []
    # real figures next to a formula are still claims
    assert extract_claimed_numbers("Getiri %12,5 oldu, fark - 1 puan.") == [12.5, 1.0]
    assert extract_claimed_numbers("oran 3 / 4 - 1,5 arası") == [3.0, 4.0, 1.5]


def test_single_source_citation_repair_still_verifies_numbers():
    from bist_harness.llm.validators import attach_single_source, validate_final_answer
    eid = "a" * 16
    evidence = {eid: {"evidence_id": eid, "value": {"margin": 6.15, "return_pct": 1.59}}}
    draft = ("**Yöntem:** Marj ve getiri araçtan alındı.\n\n| Ölçüt | Değer |\n|---|---|\n| Marj | 6,15 |\n\n"
             "**Bulgular:** Getiri %1,59.\n\nAnalitik durum: WATCH")
    fixed, n = attach_single_source(draft, evidence)
    assert n == 2 and validate_final_answer(fixed, evidence)["passed"]
    invented, _ = attach_single_source(draft.replace("1,59", "7,77"), evidence)
    assert not validate_final_answer(invented, evidence)["passed"]
    two = {eid: evidence[eid], "b" * 16: {"evidence_id": "b" * 16, "value": {"x": 1.0}}}
    assert attach_single_source(draft, two) == (draft, 0)
