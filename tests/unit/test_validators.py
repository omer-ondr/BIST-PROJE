

def test_ratio_formula_constants_are_not_claims():
    from bist_harness.llm.validators import extract_claimed_numbers
    method = ("**Yöntem:** Dönem getirisi = dönemin son işlem günü kapanışı / önceki dönemin son kapanışı - 1 "
              "(ilk dönem için başlangıçtan önceki son kapanış).")
    assert extract_claimed_numbers(method) == []
    assert extract_claimed_numbers("ROE = net kâr / özkaynak × 100") == []
    # real figures next to a formula are still claims
    assert extract_claimed_numbers("Getiri %12,5 oldu, fark - 1 puan.") == [12.5, 1.0]
    assert extract_claimed_numbers("oran 3 / 4 - 1,5 arası") == [3.0, 4.0, 1.5]
