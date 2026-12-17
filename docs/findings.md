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
- A capacity step takes effect on the day a public source confirms the
  boiler is operating, never before the source was published. Where the
  source gives only a season or a year, or was published late, the step
  lags the real start by up to months (D1).
- The capacity of the boiler fleet before the listed projects is an
  industry estimate by Energiateollisuus (about 1 000 MW at the turn of
  2024/25), not statistics, and the split of Fortum's 200 MW between
  Hepokorpi and Kolabacken (100 + 100 MW) is assumed (D1).
- Coverage of Fingrid dataset 371 is not documented. Fingrid was asked on
  <date> (D1).
- Fingrid does not document the publication delay of dataset 371, and later
  corrections cannot be seen in a historical download (B1). The delay of
  15 minutes after the end of a quarter (`features.load_delay_minutes`) is
  assumed, not measured; it affects only the recent-load features.
- The thresholds of two candidate features were set from data that include
  the validation months: `cheapest_n` (40 quarters, the fleet's median daily
  energy in full-load quarters) and `cheap_price_eur_mwh` (20 EUR/MWh, where
  the load stays high), so the validation results of the price groups that
  use them are slightly optimistic (B1).
- Before 1 October 2025 the four quarters of an hour share one price.
- The MLP is not tuned: architecture, epochs and batch size are fixed in
  advance, with no search, so its results may understate what a tuned MLP
  would reach (A8).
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
- Shifting the recent-load inputs by 15 minutes (the load delay) changed the
  MAE of LightGBM with recent load by 7 MW on the same quarters (207.6 →
  200.7 MW, decision log, 17 December 2026). Differences of a few MW between
  experiments, such as the 1–3 MW gain of the relative-prices group in B2,
  are of the same size and are not read as real effects on their own.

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

## 17 December 2026, phase B: most of the error is in the daily level, not in the shape

**Finding:** Most of the forecast error lies in how much the boilers consume
over the day rather than in when. For LightGBM with prices, the mean
absolute error of the daily energy over the validation months was 3 369 MWh,
about 140 MW when spread over a 24-hour day, while the mean absolute error
of the shape within the day (the error after the day's mean error is
removed) was 85 MW. The other families with prices show the same pattern:
3 738 MWh (about 156 MW) against 82 MW for LASSO, and 3 689 MWh (about
154 MW) against 107 MW for the MLP. The results indicate that the level of
consumption is the harder part of the forecast, which motivates the drift
handling and the two-stage model of phase D.
**Evidence:** run `20261216T161639Z`, commit `dfabde2`,
`figures/20261216T161639Z/monthly_errors.csv`, row `all`, columns
`mean_abs_energy_error_mwh` and `mean_shape_mae_mw`. The models are those of
phase A (core features, with prices also the price of the quarter and the
day's mean price).
**Strength:** measurement; the link to phase D is an interpretation.
**Thesis section:** Results: error analysis (RQ3); Method: motivation of the
two-stage model.
**Open questions:** the split must be measured again with the feature set
of B3 (C1) and the monthly split of C3; the 140 MW is a conversion of an
energy error and does not add to the shape error to give the MAE.

## 17 December 2026, phase B: in January 2026 the prices push the forecast too low

**Finding:** January 2026 differs from the other validation months. The
models without prices were almost unbiased (mean error +8 MW for LASSO,
+28 MW for LightGBM and +43 MW for the MLP, at a mean load of 363 MW), while
the same models with prices forecast too low by 159, 222 and 226 MW.
LightGBM with prices was slightly less accurate than without (MAE 229 against
226 MW), although prices lowered its MAE over all validation months from
231 to 165 MW. The results indicate that in January 2026 the prices
suggested a lower load than was realised. This may be explained by a
relation between price and load that changes in cold or high-price periods,
but this has not been tested.
**Evidence:** run `20261216T161639Z`, commit `dfabde2`,
`figures/20261216T161639Z/monthly_errors.csv`, month `2026-01`, columns
`bias_mw`, `mae_mw` and `mean_load_mw`; phase A models as in the previous
entry.
**Strength:** measurement for the errors; the explanation is an
interpretation.
**Thesis section:** Results: error analysis (RQ3); Discussion: value of
price information (RQ1, RQ2).
**Open questions:** C3 compares the January 2026 distributions of price,
temperature and load with the fold's training window; the perfect
temperature diagnostic of C1 (with prices) shows whether the temperature of
D explains it. To be discussed with the supervisor.

## 17 December 2026, phase B: observed temperature does not improve the forecast

**Finding:** Adding the national weighted temperature of the 24 hours
published by the issue time to the models without prices lowered the MAE
over the validation months only for LightGBM (from 231.4 to 222.5 MW); for
LASSO it rose from 214.6 to 215.6 MW and for the MLP from 267.5 to 273.7 MW,
so the group was dropped under the rule fixed before the run. For the MLP
the mean error grew from −51 to −92 MW. In January 2026 the temperature
raised the mean error of LightGBM from +28 to +99 MW and of LASSO from +8 to
+71 MW, and lowered that of the MLP from +43 to −6 MW. The temperature was
tested only in the models without prices, which were almost unbiased in
January 2026, so the result does not show whether temperature would explain
the under-forecast of the models with prices.
**Evidence:** run `20261216T161639Z`, commit `dfabde2`,
`figures/20261216T161639Z/monthly_errors.csv` (experiments
`<family>_without_prices` and `<family>_without_prices_temperature`, rows
`all` and `2026-01`); decision log, 17 December 2026 (B3).
**Strength:** measurement.
**Thesis section:** Results: feature selection; Discussion: heat demand
(RQ3).
**Open questions:** the perfect temperature diagnostic of C1 (realised
temperature of D, with prices); this also answers the open question of the
phase A finding on the winter under-forecast for observed temperature.

## 17 December 2026, C1: day-ahead prices improve every family with the fixed feature set

**Finding:** With the feature set fixed in phase B (calendar, load lags,
recent load and, with prices, the day-ahead prices, relative prices and the
count of cheap quarters two days earlier), the day-ahead prices of market
day D lowered the 15-minute MAE over the validation months October 2025 to
November 2026 in all three model families: LightGBM from 200 to 146 MW,
LASSO from 191 to 152 MW and the MLP from 243 to 169 MW. In each family
the improvement is significant in a one-sided Giacomini–White test on daily
mean absolute errors (p < 10⁻¹⁵). LightGBM with prices, the most accurate
model, is also significantly more accurate than the price-rank benchmark
(213 MW, p ≈ 2·10⁻¹⁹). Most of the remaining error is in the daily level:
for LightGBM with prices the mean absolute error of the daily energy is
2 971 MWh (about 124 MW over a 24-hour day) against a shape error of 75 MW.
**Evidence:** run `20261217T083328Z`, commit `1d5d9d1`,
`figures/20261217T083328Z/monthly_errors.csv` (row `all`) and `model_tests.csv`.
**Strength:** measurement (predictive value of realised prices, not a price
elasticity).
**Thesis section:** Results: value of price information (RQ1).
**Open questions:** whether drift handling (phase D) changes the gap;
realised prices stand in for a perfect price forecast until RQ2 (E1).

## 17 December 2026, C1: the LASSO penalty does not improve on least squares

**Finding:** With the fixed feature set, ordinary least squares per Finnish
clock quarter was as accurate as LASSO with the penalty chosen by AIC: MAE
190 against 191 MW without prices and 151 against 152 MW with prices; the
one-sided Giacomini–White test finds no evidence that LASSO is more
accurate (p = 1.0 in both pairs). The results indicate that with 9 or 16
inputs and a year of training data the penalty selects little.
**Evidence:** run `20261217T083328Z`, commit `1d5d9d1`,
`figures/20261217T083328Z/monthly_errors.csv` and `model_tests.csv` (pairs
`ols_*`/`lasso_*`).
**Strength:** measurement; the reason is an interpretation.
**Thesis section:** Results: model families; Method: linear model.
**Open questions:** none for the model choice; LASSO stays the linear
family as planned.

## 17 December 2026, C1: a perfect temperature forecast lowers the MAE but shifts the bias down

**Finding:** Adding the realised mean temperature of market day D, as a
perfect temperature forecast, to the models with prices lowered the MAE
over the validation months from 146 to 132 MW for LightGBM, from 152 to
141 MW for LASSO and from 169 to 142 MW for the MLP. It also made the mean
error more negative, from about −30 to between −58 and −74 MW, mostly
because the summer months turned from over- to under-forecasts (LightGBM in
May to September 2026: from +31 to +56 MW to between −5 and −41 MW). In
January 2026 it reduced the under-forecast of LASSO (−83 to −45 MW) and the
MLP (−220 to −89 MW), but hardly that of LightGBM (−184 to −168 MW). Since
the realised temperature is not known at the issue time, these gains are an
upper bound on what a temperature forecast could add; observed temperature
up to the issue time did not help (phase B).
**Evidence:** run `20261217T083328Z`, commit `1d5d9d1`,
`figures/20261217T083328Z/monthly_errors.csv`, experiments
`<family>_with_prices_perfect_temperature` against `<family>_with_prices`.
**Strength:** measurement for the errors; the upper-bound reading follows
from the design.
**Thesis section:** Results: error analysis (RQ3); Discussion: heat demand
and weather forecasts.
**Open questions:** whether a real temperature forecast whose availability
at the issue time can be shown would keep part of the gain; C3 looks at
the winter months.

## 17 December 2026, C2: models never refitted after September 2025 under-forecast the high-load months

**Finding:** Models with prices trained once on the market days before
October 2025 and never refitted under-forecast increasingly as the
validation period went on: their mean error over October 2025 to November
2026 was −127 MW for LightGBM, −72 MW for LASSO and −73 MW for the MLP,
against −30 to −35 MW for the same models refitted monthly. The frozen
models under-forecast most in the months with the highest load: in March
2026 (mean load 750 MW) by 317, 168 and 176 MW, and in November 2026
(633 MW) by 319, 186 and 134 MW, where the refitted models erred by −13,
−130 and +22 MW and by −116, −135 and −92 MW. Monthly refitting lowered the
MAE of LightGBM from 173 to 146 MW and of LASSO from 156 to 152 MW, but not
of the MLP (160 frozen, 169 refitted). In May to September 2026 the frozen
models were nearly unbiased (−44 to +10 MW) and more accurate than the
refitted ones in 14 of the 15 family-months (not the MLP in August), while
the refitted models over-forecast by 29 to 64 MW. The results indicate a
growth of the consumption level that monthly refitting only partly follows,
and which matters most for LightGBM, the family that cannot forecast above
the loads seen in training. The summer over-forecast of the refitted models
may be explained by training windows that include the high loads of the
preceding winter, but this has not been tested.
**Evidence:** run `20261217T091758Z`, commit `f55969d`,
`figures/20261217T091758Z/monthly_errors.csv` (experiments `<family>_with_prices` and
`<family>_with_prices_frozen`, columns `mae_mw`, `bias_mw` and
`mean_load_mw`) and `frozen_vs_refitted.svg`.
**Strength:** measurement for the errors; the drift reading is an
association, the summer explanation an interpretation.
**Thesis section:** Results: drift (RQ3); Discussion: drift handling;
motivation of phase D.
**Open questions:** the commissioning dates of D1 on the plot; whether the
capacity or level normalisation of phase D removes the under-forecast of
the high-load months without the summer over-forecast.

## 17 December 2026, C3: the models with prices under-forecast in cold weather, when high prices did not mean low load

**Finding:** In January 2026 the prices and temperatures lay outside the
training window of its refit: 55 % of the quarters cost more than
100 EUR/MWh (13 % in the window) and 42 % were below −10 °C (1 %), while the
median load was about the same (318 against 303 MW). Over all validation
months, the models with prices under-forecast the more the colder the
forecast quarter was, by 139 to 247 MW below −12.5 °C, whereas LightGBM
without prices erred by only −43 to −4 MW there. On the six January days
below −15 °C the daily mean error of the models with prices was −217 to
−397 MW. The results indicate that the models learned that high prices mean
low load, which did not hold in the cold, when the boilers ran at high
prices; this may be explained by heat demand, which has not been tested.
**Evidence:** run `20261217T091758Z`, commit `f55969d`;
`notebooks/05_winter_bias.ipynb` (sections 1 and 2). Exploration: before
the thesis uses these numbers they must come from a table made by
`scripts/generate_results.py`.
**Strength:** measurement for the distributions and errors; association
for the link to price; the heat-demand explanation is an interpretation.
**Thesis section:** Results: error analysis (RQ3); Discussion: value of
price information (RQ1) and heat demand.
**Open questions:** whether temperature belongs in the models with prices
(B2 tested it only without prices); to be discussed with the supervisor
before phase D, together with the perfect temperature diagnostic of C1.

## 17 December 2026, D2: a load maximum over 56 or 112 days measures the season, not the fleet

**Finding:** The 95th and 99th percentiles and the maximum of the quarter
load over the 56 or 112 market days before the forecast fall in summer 2026
from about 1 100 MW to about 600 MW, although no boiler left the fleet. In
summer the heat demand, not the fleet, limits how much the boilers run, so
such a window statistic measures the season and the price regime rather
than the fleet size. Only a running maximum, which never falls, behaves
like capacity.
**Evidence:** `notebooks/06_capacity_proxies.ipynb` (sections 1 and 2),
commit `2b69265`. Exploration: before the thesis uses these numbers they
must come from a saved table.
**Strength:** measurement for the proxies; the heat-demand explanation is
an interpretation.
**Thesis section:** Methods: capacity normalisation; Discussion: growth of
the fleet.
**Open questions:** none.

## 17 December 2026, D2: observed peaks reach only 0.6 to 0.8 of the listed capacity

**Finding:** Once the existing-fleet estimate is public (from November
2025), the running maximum of the daily 99th percentile of the load is 0.6
to 0.8 of the capacity listed in `docs/boiler_capacity_steps.csv` and known
at the issue time. This fits two explanations: Fingrid dataset 371 does not
cover every listed boiler, or the boilers rarely all run at once. The
difference between the heat MW of the sources and the electrical MW of the
load may also play a part.
**Evidence:** `notebooks/06_capacity_proxies.ipynb` (section 4), commit
`2b69265`; the listed capacity is an industry estimate plus a hand-collected
project list (decision log, D1).
**Strength:** measurement for the ratio; the explanations are untested.
**Thesis section:** Data: boiler fleet and coverage; Discussion: capacity
normalisation.
**Open questions:** which boilers dataset 371 covers (Fingrid, D1).

## 17 December 2026, D2: normalising by the running maximum helps LightGBM and the MLP with prices in winter, and over-forecasts in summer

**Finding:** Dividing the load by the running maximum of the daily 99th
percentile lowered the MAE of LightGBM with prices from 145.5 to 138.5 MW
(p = 0.008) and of the MLP with prices from 168.9 to 156.1 MW
(p = 0.003), and removed their overall bias (−35 to −2 MW, −30 to 0 MW).
It did not help LASSO (151.8 to 153.3 MW) or any model without prices.
The gain is in the winter months (December 2025 −53 and −97 MW, November
2026 −20 and −43 MW), while from May to September 2026 the MAE rose by up
to 21 MW and the bias swung to +55 to +111 MW. The proxy stays at the
winter peak (about 1 150 MW from March 2026), while the summer load is
limited by the heat demand, not by the fleet, so scaling by it
over-forecasts in summer. January 2026 is still under-forecast (bias
−142 MW), consistent with the proxy lagging until a cold, cheap spell
lets the fleet run at full power.
**Evidence:** run `20261217T115627Z`, commit `c16be42`;
`figures/20261217T115627Z/model_tests.csv` and `monthly_errors.csv`.
**Strength:** measurement for the MAE and bias, test for the two pairs
with prices; the summer mechanism is an interpretation. With 14 tests in
phase D, a single p-value near 0.05 is read with caution.
**Thesis section:** Results: drift handling (RQ1); Discussion: fleet
growth and capacity normalisation.
**Open questions:** whether a proxy that follows the heating season would
avoid the summer over-forecast; not tested, because the proxy was chosen
before the run.

## 17 December 2026, D3: the level-relative target removes the bias but hardly changes the MAE

**Finding:** Taking the target and the load features relative to the mean
load of market days D-8 to D-2 brought the overall bias of every family
to between −6 and +14 MW (from −24 to −35 MW), but changed the MAE by
only −3.7 to +5.8 MW. Only LASSO without prices improved with some
support (190.9 to 187.2 MW, p = 0.017; with prices 151.8 to 150.8 MW,
p = 0.098). It raised the number of negative forecasts, for LightGBM with
prices from 66 to 1 074 quarters.
**Evidence:** run `20261217T115627Z`, commit `c16be42`;
`figures/20261217T115627Z/model_tests.csv` and `monthly_errors.csv`.
**Strength:** measurement; the p-values near 0.05 are read with caution
(14 tests).
**Thesis section:** Results: drift handling (RQ1).
**Open questions:** none.

## 17 December 2026, D4: the two-stage model beats LightGBM without prices but not with prices

**Finding:** Forecasting each market day's mean load (LASSO) and each
quarter's share of it (LightGBM) gave a MAE of 192.8 MW without prices,
against 200.3 MW for LightGBM (p = 0.027), and 154.6 MW with prices,
against 145.5 MW (p = 1.0). With prices its daily energy error (mean
3 174 MWh) and shape error (80.3 MW) are both larger than LightGBM's
(2 971 MWh, 74.5 MW), so neither stage gains from the split. The value of
prices stays large in every phase D method: the MAE with prices is 36 to
85 MW lower than without (39 to 74 MW in phase C), largest for the
normalised MLP (240.6 to 156.1 MW) and LightGBM (201.5 to 138.5 MW).
**Evidence:** run `20261217T115627Z`, commit `c16be42`;
`figures/20261217T115627Z/model_tests.csv` and `monthly_errors.csv`.
**Strength:** measurement for the MAE and the error split; test for the
two-stage pairs, read with caution (14 tests).
**Thesis section:** Results: drift handling and value of price
information (RQ1); Results: error analysis (RQ3).
**Open questions:** none.

## 17 December 2026, D5: capacity normalisation is chosen for LightGBM and the MLP, but only the MLP choice survives a Holm correction

**Finding:** By the D5 rule (p < 0.05 on the with-prices pair), LightGBM
and the MLP take capacity normalisation and LASSO keeps its phase C
version. With a Holm correction over the 14 phase D tests, the MLP pair
still passes (adjusted p = 0.042), the LightGBM pair does not (0.102). The
LightGBM choice is therefore weaker evidence than the MLP choice; the test
period shows whether either holds.
**Evidence:** run `20261217T115627Z`, commit `c16be42`;
`figures/20261217T115627Z/model_tests.csv`; Holm adjustment computed from
its 14 phase D p-values (decision log, D5 final setup).
**Strength:** test; the rule was confirmed after the results were seen
(decision log), though written before them.
**Thesis section:** Methods: model selection; Results: drift handling
(RQ1); Discussion: limitations.
**Open questions:** none.

## 17 December 2026, D: every model with prices over-forecasts in summer at middle prices, and normalisation adds a level shift

**Finding:** From May to September 2026 every model with prices
over-forecast, phase C included. The bias was largest at middle prices: at
10 to 30 EUR/MWh +57 to +70 MW, at 30 to 60 EUR/MWh +65 to +86 MW (actual
mean load 377 and 253 MW), against +14 to +30 MW at 0 to 10 EUR/MWh. This
mirrors the January under-forecast (C3): the models map price to load
without knowing whether heat is needed, and in summer moderate prices did
not mean high load. Capacity normalisation added a shift in every price band,
for LightGBM +17 to +46 MW. Scaling by the fleet's capacity assumes the
load grows with the fleet. That holds when capacity is the limit, but in
summer the heat demand is the limit, while the proxy has risen from about
650 to about 1 150 MW.

| Price band (EUR/MWh) | Share of quarters | Actual load (MW) | LightGBM, phase C | LightGBM, normalised | MLP, phase C | MLP, normalised | LASSO |
| --- | --- | --- | --- | --- | --- | --- | --- |
| < 0 | 2 % | 472 | +20 | +66 | −11 | +24 | +41 |
| 0 to 10 | 26 % | 469 | +14 | +61 | +26 | +59 | +30 |
| 10 to 30 | 27 % | 377 | +70 | +87 | +70 | +69 | +57 |
| 30 to 60 | 20 % | 253 | +65 | +89 | +76 | +85 | +86 |
| > 60 | 25 % | 133 | +24 | +46 | +38 | +50 | +41 |

Mean error (forecast − actual, MW) over May to September 2026, by the
price of the quarter.

**Evidence:** run `20261217T115627Z`, commit `c16be42`; computed from its
`predictions.parquet` and the prices of
`data/interim/quarter_hourly.parquet`. Exploration: before the thesis uses
these numbers they must come from a saved table.
**Strength:** measurement for the bias; the heat-demand mechanism is an
interpretation, tested in part by the post-hoc heating degree experiment
(decision log, 17 December 2026).
**Thesis section:** Results: error analysis (RQ3); Discussion: capacity
normalisation and heat demand.
**Open questions:** whether heating degrees remove the summer bias.

## 17 December 2026: heating degrees known at the issue time lower the MAE of every final setup with prices, and halve the summer over-forecast of LightGBM and the MLP

**Finding:** Adding heating degrees, max(17 °C - T, 0) of the observed
24-hour mean temperature known at the issue time, to the final with-prices
setups lowered the MAE of LightGBM (normalised) from 138.5 to 117.4 MW, of
the MLP (normalised) from 156.1 to 132.7 MW and of LASSO from 151.8 to
143.1 MW (p < 1e-6 for each). For LightGBM the MAE fell in 12 of the 14
validation months, most in October 2026 (−55 MW), February 2026 (−41) and
June 2026 (−39). The summer over-forecast at middle prices roughly halved:
from May to September 2026 at 10 to 60 EUR/MWh the bias went from +87 to
+89 MW to +41 to +43 MW (LightGBM) and from +69 to +85 MW to +36 MW (MLP).
January 2026 stayed under-forecast (LightGBM −142 to −117 MW, MLP −146 to
−98 MW): a temperature known at the issue time cannot see a cold spell that
starts on D, so the gain is a lower bound on what temperature can add. LASSO
gained less and its overall bias moved from −30 to −68 MW, under-forecasting
in summer (−71 MW above 60 EUR/MWh) as well as in winter, and its negative
forecasts rose from 1 045 to 1 770 quarters.
These results support the heat-demand reading of the seasonal errors (C3
and the summer over-forecast): price explains the load only together with
whether heat is needed. LightGBM with heating degrees (117.4 MW) is also
below the C1 perfect-temperature LightGBM (131.6 MW), but that experiment
used the phase C setup without normalisation and plain temperature, so the
two are not a like-for-like comparison.
**Evidence:** run `20261217T141018Z`, commit `64fba31`;
`figures/20261217T141018Z/model_tests.csv` and `monthly_errors.csv`; the
price-band bias computed from its `predictions.parquet` (exploration).
**Strength:** test for the three pairs; measurement for the monthly and
price-band bias; the heat-demand mechanism is an interpretation. The
experiment is post hoc, motivated by the validation errors (decision log),
so its gain is optimistic until the test period confirms it.
**Thesis section:** Results: value of price information and temperature
(RQ1); Results: error analysis (RQ3); Discussion: heat demand.
**Open questions:** whether heating degrees enter the frozen setup
(supervisor); whether an archived temperature forecast for D (option A)
would close the January gap, if the same archive covers the test period.
