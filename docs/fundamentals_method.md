# Point-in-time fundamentals: sources and method

The catalog `src/bist_harness/data/publications.csv` holds quarterly fundamentals for all 30 universe stocks,
for the quarters ending 31.12.2024 to 30.09.2026. It is rebuilt with one deterministic method from saved raw
files, so the build needs no network access:

```
python scripts/fetch_fundamentals_sources.py isyatirim|kap|cpi   # download raw sources (once)
python -m bist_harness.data.fundamentals_build preview            # counts and skipped periods
python -m bist_harness.data.fundamentals_build write              # rewrite the catalog
pytest tests/unit/test_fundamentals_build.py tests/unit/test_alignment.py
```

## Sources (`data_sources/fundamentals/`)

| File | Source | Used for |
|---|---|---|
| `isyatirim/<TICKER>.json` | İş Yatırım `MaliTablo` endpoint. It republishes the financial statements filed on KAP. Values are year-to-date, in TRY. | Statement values |
| `kap/windows/<start>.json` | KAP disclosure query (`/tr/api/disclosure/members/byCriteria`, class FR), 14-day windows from 01.01.2025 to 30.11.2026 | `published_at` and `source_url` |
| `tcmb_tufe.html` | TCMB consumer prices page (TÜİK CPI, monthly % change) | TMS 29 purchasing-power adjustments |

The data is used for an educational, non-commercial course project. Each raw file records the URL it came from,
and the İş Yatırım files also record the fetch time.

## Publication time (look-ahead control)

- **Publication time.** Each company quarter's `published_at` is the time of the first KAP notification for
  that company whose subject starts with "Finansal Rapor" and that was published 1–120 days after the period end.
  The stored value is in Turkish time (+03:00).
- **Link.** `source_url` is the link to that notification (`https://www.kap.org.tr/tr/Bildirim/<id>`).
- **No notification, no row.** If no such notification exists, the period is skipped. The only skipped period
  in the window is MAVI's quarter ending 31.10.2026, which KAP had not published by 30.11.2026.
- **How data reaches the agent.** The agent sees a row only after `published_at`, through
  `alignment.select_available`. A row published after the close counts from the next session's open.
- **Cross-check.** For TUPRS 30.06.2025, the KAP time obtained this way (29.07.2025 18:33:39) is identical to
  the hand-verified time in the alignment test fixture.

## Metrics

All amounts are in thousand TRY (`scale` 1000). Industrial companies use İş Yatırım template XI_29; AKBNK and
TURSG use UFRS_K.

| Metric | Definition (İş Yatırım item codes) |
|---|---|
| revenue | Sales revenue (3C) |
| ebitda | Core operating profit (3H: gross profit − selling, G&A and R&D expenses) + \|depreciation and amortisation\| (4B) |
| net_profit | Net profit attributable to parent (3Z) |
| net_debt | Short + long financial debt (2AA + 2BA) − cash and equivalents (1AA), at period end |
| operating_cash_flow | Cash flow from operating activities (4C) |
| ebitda_margin | ebitda / revenue × 100 for the quarter |
| net_debt_ebitda | net_debt / trailing four-quarter EBITDA; omitted when trailing EBITDA ≤ 0 |
| roe | Trailing four-quarter parent net profit / period-end parent equity (2O) × 100 |

The bank (AKBNK), the insurer (TURSG) and the broker (ISMEN) get no EBITDA or net debt, because those concepts
do not apply to them.
- **AKBNK** has net interest income (3C), net fees (3CA), net profit and ROE.
- **TURSG** has earned premiums (3AA), net profit and ROE.
- **ISMEN** has revenue and net profit.

EBITDA here is a uniform, reproducible definition. It can differ from the "adjusted EBITDA" that a company shows
in its investor presentation. "Other operating income/expense" is excluded on purpose, because it is dominated by
FX and maturity differences for several retailers.

## From year-to-date to quarters (TMS 29)

Statements are cumulative within the fiscal year. Under TMS 29 each report is stated in the purchasing power of
its own period end, so the earlier cumulative figure is first brought to the same money:

```
Q_k = YTD_k − YTD_{k−1} × CPI(end_k) / CPI(end_{k−1})     (TMS 29 reporters)
Q_k = YTD_k − YTD_{k−1}                                    (non-TMS 29 reporters)
```

Trailing four-quarter sums restate each quarter into the latest quarter's money with the same CPI ratio. The
CPI index is chain-linked from the monthly percentages on the TCMB page; each step carries about 0.01 % rounding
error.

**Non-TMS 29 reporters are treated as an assumption:**
- AKBNK: BDDK bank accounting.
- TURSG: SEDDK insurance accounting.
- THYAO, EREGL, ENKAI: USD functional currency.
- PGSUS: EUR functional currency.

For these companies, quarters are plain differences and no CPI factor is applied.

**MAVI's fiscal year runs February–January.** İş Yatırım's period p of year Y ends one month later, so the
quarter ends are 30.04, 31.07, 31.10 and 31.01.

## İş Yatırım year-end columns

İş Yatırım shows fiscal year-end columns in a later purchasing power: the next year-end report, or the latest
quarter if that report does not exist yet. We checked this against figures filed on KAP:
- **BIMAS, MGROS, FROTO:** total assets at 31.12.2025 ÷ KAP figure = 1.2432. CPI from 12.2025 to 09.2026 =
  1.2430.
- **TUPRS:** total assets at 31.12.2024 = the June-2025 report value × 1.1219. CPI from 06.2025 to 12.2025 =
  1.1220.

The builder therefore divides the balance-sheet items of a year-end column by that CPI factor. Income-statement
and cash-flow items in the same column are already in their own year-end money for TMS 29 reporters, so they
are divided only for the non-TMS 29 set. After this correction, BIMAS total assets at 31.12.2025 match the
annual report to within 0.05 %.

## Limitations

- The values come from a third party's republication of KAP statements, not from the XBRL filings directly.
  We spot-checked them against KAP and the earlier hand-entered catalog:
  - revenue, balance-sheet items and cash flow for the first quarters and for 2026 match;
  - EBITDA does not match, because the old figures used mixed company definitions.
- The classification of TMS 29 versus non-TMS 29 reporters and the CPI precision affect Q4 and the trailing
  ratios by a small margin.
- Several series are volatile or negative, and they are kept as reported rather than smoothed:
  - ECILC and EKGYO are volatile quarter to quarter;
  - PETKM has negative EBITDA;
  - ARCLK's ROE is negative;
  - TURSG has a net loss for the 30.09.2026 quarter.
- The publication time is that of the first financial-report notification. A later correction of the same
  report is not modelled as a revision.
