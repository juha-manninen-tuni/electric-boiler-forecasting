# Findings

Results that may go into the thesis, newest last. Copy to `docs/findings.md`.

`docs/decision_log.md` records what was changed and why. This file records
what the results show. Write each claim as a thesis sentence, so that it can
be moved into the text with light editing.

Rules:

- Name the run. A finding without a `run_id` from a clean working tree is a
  preview and does not go into the thesis.
- Match the wording to the evidence: "the data show" for a measurement, "the
  results indicate" for an association, "may be explained by" for an
  explanation that has not been tested.
- Point to the figure or table that shows it. Every number in the thesis comes
  from a saved result, not from memory.
- Note the target section, so that the findings can be sorted by chapter
  later.

Entry format:

```
## <date>, <phase/task>: <one-line title>

**Finding:** one to three thesis-ready sentences.
**Evidence:** run_id, commit, figure or table path.
**Strength:** measurement | association | interpretation.
**Thesis section:** e.g. Results: baseline; Discussion: drift.
**Open questions:** what would confirm or change it.
```

---

## Limitations to report

Collect them here as they come up, so that the Discussion chapter does not
depend on memory.

- Heat capacity is used as a proxy for electrical capacity (D1).
- Coverage of Fingrid dataset 371 is not documented. Fingrid was asked on
  <date> (D1).
- Fingrid does not document the publication delay of dataset 371, and later
  corrections cannot be seen in a historical download (B1).
- Before 1 October 2025 the four quarters of an hour share one price.
- The MLP is not tuned: architecture, epochs and batch size are fixed in
  advance (A8).
- LASSO uses a single `LassoLarsIC` fit instead of the two-step procedure of
  Lago et al. (2021), and LEAR's asinh transform is applied to the price
  inputs only (A7).
- LASSO and the MLP minimise the squared error and forecast the conditional
  mean, while LightGBM minimises the absolute error and forecasts the median
  (A6, A8); the LightGBM setting `l2_objective` measures the effect.
- LASSO and the MLP leave out training quarters whose load lags fall in a
  gap of the load data (up to about 5 % of a refit's training quarters in
  the early folds), while LightGBM trains on them (A7).
- The price-rank benchmark uses 24 rank bins, because the market days before
  1 October 2025 have one price per hour (A5).
- Phases B, C and D choose on the same validation months, so the development
  results are optimistic (E2).

---

## Entries

## 16 December 2026, phase A: day-ahead prices improve all three model families

**Finding:** With the preliminary features of phase A (calendar and the load
of the same quarter two and seven days earlier), adding the day-ahead price
of the quarter and the mean price of market day D lowered the 15-minute MAE
over the validation months October 2025 to November 2026 in all three model
families: LightGBM from 231 to 165 MW, LASSO from 215 to 178 MW and the MLP
from 267 to 188 MW. In each family the improvement is significant in a
one-sided Giacomini–White test on daily mean absolute errors (p < 10⁻²⁰).
LightGBM with prices is also significantly more accurate than the
price-rank benchmark (213 MW, p ≈ 3·10⁻¹⁴).
**Evidence:** run `20261216T130203Z`, commit `038dec0`,
`figures/20261216T130203Z/model_tests.csv` and `monthly_errors.csv`.
**Strength:** measurement (predictive value of realised prices, not a price
elasticity).
**Thesis section:** Results: value of price information (RQ1).
**Open questions:** the size of the gap must be measured again with the
feature set of phase B and the drift handling of phase D; realised prices
stand in for a perfect price forecast until TK2 (E1).

## 16 December 2026, phase A: the winter under-forecast is common to all model families

**Finding:** All three model families with prices forecast too low in winter:
the mean error in December 2025 was −214 MW for LightGBM, −225 MW for LASSO
and −229 MW for the MLP, and in November 2026 −155, −171 and −131 MW. LASSO
and the MLP can forecast above the range of loads seen in training, so the
results indicate that the winter under-forecast does not come from the trees'
inability to extrapolate. It may be explained by missing heat-demand inputs or
by the growth of the boiler fleet.
**Evidence:** run `20261216T130203Z`, commit `038dec0`,
`figures/20261216T130203Z/monthly_errors.csv` (column `bias_mw`).
**Strength:** association; the explanation is an interpretation.
**Thesis section:** Results: error analysis (RQ3); Discussion: drift.
**Open questions:** whether temperature reduces the bias (B2), the winter
diagnosis of C3, and whether drift handling removes it (phase D).
