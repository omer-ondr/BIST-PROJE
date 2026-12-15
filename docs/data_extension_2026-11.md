# Data extension to 30.11.2026 (done 2026-12-14)

The original snapshot ended on 10.09.2026. `important.txt` asks for data through November 2026, so every source
the tools read was extended to **30.11.2026**. The model was not retrained: it learned which tools to call and how
to write the answer; every number comes from the tools at run time.

| Source | What was added | How | Provenance |
|---|---|---|---|
| Prices (30 universe stocks + XU100) | Daily bars 2023-07-01 .. 2026-11-30 | `python scripts/extend_market_data.py --through 2026-11-30` (Yahoo via yfinance, raw OHLC kept, adjusted OHLC = OHLC × Adj Close / Close) | New snapshots in `data/market` with `retrieved_at`, SHA-256 and source URL; report `reports/data/price_extension_2026-11-30.json` |
| TCMB FX (USD, EUR indicative buying) | Weekly bulletins (Fridays) 11.09 .. 27.11.2026 and 30.11.2026 | `python scripts/extend_macro_fx.py --after 2026-09-10 --through 2026-11-30` | Raw XML in `data/tcmb_fx/`, rows in `publications.csv`, published 15:30 Istanbul |
| TÜİK CPI (annual %) | October 2026: 29.77 | TCMB consumer-prices table (same series as earlier rows) | Published 03.11.2026 10:00; November CPI (03.12.2026) is after the cutoff and excluded |
| CBRT policy rate | No change needed | There was no MPC meeting in November 2026; the last decision before the cutoff is 22.10.2026 (36%) | — |
| Fed target range | 28.10.2026: 3.75–4.00% (hold) | federalreserve.gov press release monetary20261028a | 14:00 ET |
| Company statements / KAP | Already covered (Q3 2026 statements published up to 09.11.2026) | — | `docs/fundamentals_method.md` |

## Effect on earlier results

* Earlier tool requests keep pointing at their original snapshots (request cache), so earlier traces replay unchanged.
* Raw close prices up to 10.09.2026 are identical in the new snapshots for all 31 series. The provider rewrote
  dividend-adjusted closes for three stocks because of distributions after 10.09.2026: TCELL (max 4.9%), OYAKC
  (2.8%), ASELS (0.13%). Return tools that use adjusted closes therefore see slightly different history for these
  three stocks when a request is not already cached.
* `python scripts/verify_test_references.py` re-ran the oracle for all 53 held-out test questions with the extended
  data: **53/53 unchanged** (tool calls, answer text and analytical state).
* The five assignment scenario questions and the H-A..H-E experiments keep their own cutoff (10.09.2026, written
  into the question text). Live questions default to `AS_OF = 2026-11-30`.
* The same check without the request cache (as on Kaggle, where package versions change the cache keys and every
  request is cut from the newest snapshot): 53/53 identical tool calls, analytical states and answer text; in 23
  answers only the evidence ids differ, because an evidence id hashes the source snapshot it was cut from.
