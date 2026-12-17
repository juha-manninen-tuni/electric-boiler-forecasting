# Implementation plan

The single plan for the forecasting work, 16 December 2026. It replaces every
earlier plan and instruction file.

Written against commit `c7c8eeb` ("Finalize quarter-hour resolution") and its
clean run `20261216T110310Z`.

## Rules for every task

- Claude Code commits its finished work after the tests and ruff pass
  (`CLAUDE.md`); Juha reviews the commits, pushes and tags.
- Methodological values go in `config/experiment.yaml`, not in code.
- Every new input goes through `known_values`, has a docstring stating when it
  is published, and is added to the availability test in
  `tests/test_features.py`.
- Do one task per session. Run `uv run python -m pytest` and ruff, and
  commit before the next task. Any run that feeds the thesis is made on a
  clean working tree, and the working tree is not changed while it runs (the
  run reads the config at its start).
- Log every change in `docs/decision_log.md`. Fix each decision rule before
  the results are seen.
- Write what a clean run shows in `docs/findings.md`, in its entry format.
- Never run the test period before E2.

Everything works on the 15-minute quarters of market day D: 96 quarters, or
92 or 100 at the DST changes. A load of P MW over one quarter is 0.25·P MWh.

## Overview

The same three model families run in every phase: LASSO regression, LightGBM
and a small neural network (MLP). The feature set is chosen once, in phase B.
Phase C is the baseline without explicit drift handling. Phase D adds drift
handling with the same features, models and validation months, so any change
in accuracy comes from the drift handling.

| Phase | Content | Status |
| --- | --- | --- |
| A | Evaluation tools, the three model families and figures per run | done, clean run `20261216T130203Z` |
| B | Feature set, chosen once | not started |
| C | Baseline without explicit drift handling | not started |
| D | Drift handling | D1 data collection can start now |
| E | TK2, then freeze and test period | TK2 waits for the supervisor; test data from March 2027 |

---

## Phase A. Evaluation tools and model families

### A1. Training window capped at 365 days (done 15 December)

`validation.training_window_days: 365`. The Giacomini–White test needs a
bounded window.

### A2. Error report (done 15 December)

`rmae`, `mean_abs_energy_error_mwh` and `mean_shape_mae_mw` in the monthly
table. The 15-minute resolution was done on 16 December.

### A3. Figures per run

`generate_results.py` overwrites `figures/monthly_errors.csv` on every run.
Write the outputs to `figures/<run_id>/` instead, so that each thesis figure
and table can be traced to its run. Do this first, because A4 adds a new
output file.

### A4. Giacomini–White test

MAE differences need uncertainty, and the errors of nearby quarters are
strongly autocorrelated. Test on daily loss differentials (Lago et al. 2021,
Section 5.5).

In `evaluation.py`, add `giacomini_white(loss_a, loss_b)`. The inputs are the
daily mean absolute errors of models A and B on the same days, in date order.

```
d_t       = loss_a[t] - loss_b[t]          # positive when B is better
h_{t-1}   = (1, d_{t-1})                    # test function: constant and lag
Z_t       = h_{t-1} * d_t                   # for t = 2..n
regress a vector of ones on Z (no intercept); R2 = 1 - mean(residual^2)
stat      = (n - 1) * R2 * sign(mean(d_t for t = 2..n))
p_value   = exp(-stat / 2) if stat > 0 else 1.0
```

The last line is the chi-squared survival function with 2 degrees of freedom,
so no new dependency is needed. A small p-value means B is significantly more
accurate than A (one-sided). This follows the multivariate test of
`epftoolbox`. Daily averaging also handles 92- and 100-quarter days. Do not
add `epftoolbox` as a dependency, because it pulls in TensorFlow. A one-off
cross-check in a scratch environment is enough. Do not add a Diebold–Mariano
test.

Fix the tested pairs in the config before the results are seen:

```yaml
evaluation:
  # [A, B]: a small p-value means B is more accurate than A.
  comparisons:
    - [price_rank_benchmark, lightgbm_with_prices]
    - [lightgbm_without_prices, lightgbm_with_prices]
    - [lasso_without_prices, lasso_with_prices]
    - [mlp_without_prices, mlp_with_prices]
```

Until A5 exists, use `same_time_latest_complete_day` in place of the
price-rank benchmark. Add each model pair once the model exists. The phase D
pairs are added before any phase D run (D5).

`generate_results.py` writes `figures/<run_id>/model_tests.csv` with one row per pair:
the mean daily loss of each model, the number of days and the p-value.

Tests: B better by a constant on every day gives p < 0.01, A better gives
p = 1, and swapping A and B swaps the conclusion.

### A5. Price-rank benchmark

The benchmarks of the same time on D−2 and D−7 ignore that the cheap quarters
move from day to day, so beating them is easy. A simple price-aware rule makes
the comparison much stronger.

In `models.py`, add `price_rank_benchmark(train, forecast, level, n_bins)`:

1. For each training day, divide each quarter's load by the day's mean load.
2. Scale the price rank to `n_bins` equal bins (24 in the config), so that
   92- and 100-quarter days fit the same bins. Not 96: the market days before
   1 October 2025, with one price per hour, fill only 58 of 96 bins, and the
   October 2025 fold trains only on them (decision log, A5).
3. The share of bin b is the mean of the load ratios in that bin over the
   training days.
4. The forecast is `load_level` (the mean of D−8 to D−2) times the share of
   the quarter's bin.

Before 1 October 2025 the four quarters of an hour share one price. Give tied
quarters their average rank. Put the ranking in one function,
`features.price_rank`, which B1 reuses as a model input.

Add it to `run_experiments.py` as a benchmark, trained on the same training
days as the models of each fold.

### A6. LightGBM settings

The default L2 objective forecasts the conditional mean, while the MAE is
minimised by the median (Kolassa 2020). The fleet load is close to on/off, so
the two differ.

```yaml
lightgbm:
  seed: 0
  deterministic: true
  num_threads: 1
  objective: l1
# Fixed before any run, to show the conclusions do not depend on them.
lightgbm_settings:
  default: {}
  smaller_trees: {num_leaves: 15, learning_rate: 0.05, num_iterations: 400}
  larger_leaves: {min_data_in_leaf: 100}
  l2_objective: {objective: l2}
```

Run all experiments with `default`. Run the with/without-prices pair of
phase C also with the other three settings, and report whether the conclusions
hold. Do not tune on the validation months. `l2_objective` (added with A8)
forecasts the mean like LASSO and the MLP, so it measures how much of the
difference between the families comes from the loss.

Sources: `default` is LightGBM's own defaults (`num_leaves` 31,
`learning_rate` 0.1, `num_iterations` 100, `min_data_in_leaf` 20; LightGBM
documentation, Parameters). The two alternatives move in the directions that
the documentation's Parameters Tuning page gives against over-fitting (fewer
leaves, larger `min_data_in_leaf`) and for accuracy (smaller learning rate with
more iterations). Their exact values have no source: they are fixed in advance,
and the thesis says so.

### A7. LASSO

A linear model is easy to interpret and is the standard benchmark in price
forecasting (Lago et al. 2021, LEAR).

Add `models.lasso_forecast(train, forecast, columns, penalty, price_transform)`
(decisions of 16 December in the decision log, A7):

- Fit one model per Finnish clock quarter, which gives 96 models per refit.
  On a 92- or 100-quarter day the clock quarter is the key.
- Use the same feature columns as the matching LightGBM experiment, with
  weekday as six dummies (Monday left out, for LASSO and OLS alike, so that
  the dummies and the intercept are not collinear) and holiday as a dummy.
- Fit `StandardScaler` on the continuous inputs of the training rows only;
  the dummies are not scaled, as in LEAR.
- `LassoLarsIC(criterion="aic")` chooses the penalty at every refit. Lago et
  al. use AIC with LARS and then refit with coordinate descent. State the
  simplification in the thesis.
- Make the price transform a config option, `lasso.price_transform: asinh |
  none`, with `asinh` as the default. It is LEAR's transform,
  asinh((price − median) / MAD) with the median and MAD of the training rows
  (Lago et al. 2021; `epftoolbox`), applied before the scaler.
- Rows with missing inputs are left out of training and give a missing
  forecast. That quarter then drops out of `comparable_quarters` for every
  model. The code prints the count, and the thesis reports it.
- Each linear experiment names its penalty, `penalty: aic | none`, so that
  LASSO and OLS can run side by side. With `none`, the same code fits plain
  OLS (`LinearRegression`) on the same inputs. OLS is used only in the
  sensitivity run of C1.

### A8. MLP

A neural network is the third family. Use scikit-learn's `MLPRegressor`,
which is already a dependency.

Add `models.mlp_forecast(train, forecast, columns)`:

- Use one row per quarter and the same feature columns as LightGBM. Encode
  hour, minute and weekday as dummies.
- Standardise the inputs and the target on the training rows only.
- Fix the architecture and the number of epochs in the config, for example
  two hidden layers of 64 units. Do not tune them on the validation months.
  This keeps the MLP as untuned as LightGBM's default settings, and the thesis
  states it as a limitation.
- Do not use `early_stopping`, because it holds out a random sample of rows
  rather than the latest days.
- Average the forecasts of 5 seeds from the config, because a single network
  varies from seed to seed.
- Handle missing inputs as for LASSO (A7), and transform the prices with the
  same asinh transform. The dummies are not standardised.
- Fit the seeds in parallel with joblib (`mlp.n_jobs`), with BLAS limited to
  one thread per worker, so that the forecasts do not depend on `n_jobs`.
- The loss is the squared error, the only one `MLPRegressor` offers, so the
  MLP and LASSO forecast the mean while LightGBM forecasts the median (A6);
  see `l2_objective` there.

```yaml
mlp:
  hidden_layer_sizes: [64, 64]
  max_iter: 200
  seeds: [0, 1, 2, 3, 4]
  price_transform: asinh
  n_jobs: 5
```

Tests: the same input and seeds give the same forecast, `n_jobs` 1 and 4 give
identical forecasts, and the scalers use only the training rows.

Run A3–A8 on the current features. They change no conclusions yet.

---

## Phase B. Feature set, chosen once

The features are chosen before the model comparison, with all three families,
so that the set does not favour one of them.

### B1. Candidate features

Add them to `features.model_features` in groups:

| Group | Features | Status |
| --- | --- | --- |
| Core | hour, minute, weekday, holiday, `load_d2_mw`, `load_d7_mw` | exists |
| Basic prices | `price_eur_mwh`, `day_mean_price_eur_mwh` | exists |
| Relative prices | `price_rank`, `price_minus_day_min_eur_mwh`, `negative_price`, `cheapest_n` | new |
| Recent load | `load_d1_known_mean_mw`, `load_last_known_mw`, `energy_d2_mwh` | new |
| Temperature | `temperature_last_24h_mean_c` | new |
| Storage proxy | `cheap_quarters_d2` | new |

Details:

- **Relative prices** of market day D. `price_rank` (from A5) has 1 for the
  cheapest quarter and averages ties. `cheapest_n` is 1 for the N cheapest quarters,
  with N from the config. Boilers with storage respond more to the price rank
  within the day than to the price level.
- **Recent load.** `load_d1_known_mean_mw` is the mean of the quarters of
  market day D−1 known at the issue time, and `load_last_known_mw` is the
  latest known quarter. Fingrid's page for dataset 371 describes real-time
  measurements updated every minute but gives no publication delay. A
  quarter is taken as public `features.load_delay_minutes` (15) after it
  ends, for every load-derived input; if the latest published quarter has no
  load, `load_last_known_mw` uses the latest one with a load in the last hour
  (`features.max_last_known_lag_quarters`: 4), else it is missing (decision
  log, 17 December 2026); state
  in the thesis that the delay is assumed, not documented, and that later
  corrections cannot be seen in a historical download. `energy_d2_mwh` is 0.25 h × the number of quarters of
  market day D−2 × the mean load of its quarters with a load. It is missing
  if more than `features.max_missing_quarters_d2` (4) quarters have no load.
  Print both counts. The strict rule (missing if any quarter is missing) was
  dropped before any forecast used the feature: single masked quarters of a
  monthly break in the Fingrid data would have removed 10 validation days
  from the comparison of every model in the B2 runs, which must score the
  same days (decision log).
- **Temperature.** Add `national_weighted_temperature_c` to `published_at`
  with a publication delay from the config, conservative until FMI's delay is
  confirmed (`features.temperature_delay_hours`: 3). The feature is the mean
  of the 24 hours whose hourly means are published by the issue time.
  Realised temperature on day D (`realised_temperature_d_mean_c`, the mean of
  market day D) reaches a model only through the per-experiment switch
  `perfect_temperature: true` (`features.experiment_inputs`); any other
  experiment that lists it stops the run, and `model_features` never builds
  it, so the availability test still fails for any other use. It is used
  only in the perfect temperature experiments of C1.
- **Storage proxy.** `cheap_quarters_d2` counts the quarters of market day D−2
  with a price below `features.cheap_price_eur_mwh`. Counting the N cheapest
  quarters would always give N.

Every price-derived feature, past prices included, counts as a price
feature: `price_eur_mwh`, `day_mean_price_eur_mwh`, the relative prices and
`cheap_quarters_d2`. The models "without prices" use none of them. The wind
forecast stays out of the main pair, because it partly stands in for prices.

Tests: extend `test_features_use_only_data_published_by_the_issue_time` to the
new columns. Add one test per feature on a small synthetic day, including a
100-quarter day for `price_rank`.

### B2. Group ablation

Run it with the three families of phase A, LightGBM with its `default`
settings. Write the decision rule in the decision log before running: a group is kept
if adding it to the core lowers the 15-minute MAE over the validation months
for at least two of the three families. Test the price groups only within the
with-prices models.

The groups are named once in the config (`feature_groups`, with
`price_groups` marking the price-derived ones), and each experiment lists its
groups. Per family, four ablation experiments run next to the pair without
and with prices, all in one run so that every model is scored on the same
quarters: `<family>_without_prices_recent_load` and
`<family>_without_prices_temperature` (added to the core, compared with
`<family>_without_prices`), `<family>_with_prices_relative_prices` and
`<family>_with_prices_storage_proxy` (added to the core and the basic prices,
compared with `<family>_with_prices`). The recent-load group covers only the
last one or two days (D−1 known so far, D−2), a short-term state of the heat
storages, unlike the multi-day level of phase D.

Groups, not automatic selection per model: groups answer the thesis
questions (does temperature help, do relative prices help), the number of
runs stays small, and LASSO already selects within a group. Inputs about the
fleet level (capacity, recent level) are drift handling and belong to
phase D.

### B3. Fix the set

Record the chosen set in the config and the decision log. It does not change
in phases C and D.

Done (17 December 2026): recent load, relative prices and the storage proxy
kept, temperature dropped (runs `20261216T161639Z` and, for recent load with
the load delay, `20261217T080256Z`). Without prices: core and recent load; with prices:
core, basic prices, recent load, relative prices and storage proxy.

---

## Phase C. Baseline without explicit drift handling

### C1. Main runs

Run 3 families × with/without prices = 6 experiments, plus the benchmarks.
The target is the load in MW. The models are refit monthly on the rolling
365-day window, as now.

| Experiment | Model | Prices |
| --- | --- | --- |
| `lasso_without_prices` / `lasso_with_prices` | LASSO | no / yes |
| `lightgbm_without_prices` / `lightgbm_with_prices` | LightGBM | no / yes |
| `mlp_without_prices` / `mlp_with_prices` | MLP | no / yes |

Sensitivity run: `ols_without_prices` and `ols_with_prices`, the LASSO pair
with `penalty: none`. They show how much the penalty helps (Giacomini–White
tests of OLS against LASSO, without and with prices) and are not repeated in
phase D.

Perfect temperature diagnostic: `<family>_with_prices_perfect_temperature`
for all three families, whether or not B2 keeps the temperature group. Each
is the family's with-prices experiment plus `realised_temperature_d_mean_c`
(and `temperature_last_24h_mean_c` if B3 keeps it), with
`perfect_temperature: true`. It shows how much a perfect temperature forecast
of day D would add at most. It is a diagnostic outside the model choice: it
is not compared in phase D and does not change the final setups.

Done (17 December 2026): clean run `20261217T083328Z` (commit `1d5d9d1`);
decision log and findings of 17 December 2026.

### C2. Frozen-model diagnostic

Train each family once on the market days complete before 1 October 2025.
Never refit, and forecast October 2025 to November 2026. Plot the monthly bias
and MAE of the frozen and the refitted models against the commissioning
dates. The gap shows how large the drift is and how much monthly refitting
alone removes. Report it in the thesis as a diagnostic, without statistical
tests.

Set up on 17 December 2026: `<family>_with_prices_frozen` with
`frozen: true`, plotted by `generate_results.py` as
`frozen_vs_refitted.svg`. The commissioning dates are added to the plot when
D1's `docs/boiler_capacity_steps.csv` exists.

Done (17 December 2026): clean run `20261217T091758Z` (commit `f55969d`), the phase C
run; decision log and findings of 17 December 2026.

### C3. Diagnose the winter errors

In the hourly runs of December 2026, LightGBM with prices forecast too low in
December 2025 to February 2026 and in November 2026. In January 2026 it was
less accurate than the model without prices. Two hypotheses were that trees
cannot forecast above the loads seen in training, and that heat demand was
missing as an input. B2 shows whether temperature helps. C3 checks whether the
winter bias remains with the chosen features, and whether it is smaller for
LASSO and the MLP, which can forecast above the training range.

In `notebooks/05_winter_bias.ipynb`, which is exploration and not a thesis
result:

1. Compare the January 2026 distributions of price, temperature and load with
   those of that fold's training window.
2. Plot the residuals against temperature and price, for each family.
3. Plot the monthly energy and shape errors of each family.

### C4. Log

Add a decision-log entry that names the phase C run and the findings of C2
and C3, and write the findings in `docs/findings.md`.

Phase C done (17 December 2026): phase C run `20261217T091758Z` (commit `f55969d`),
`notebooks/05_winter_bias.ipynb` for C3; decision log and findings of
17 December 2026. Open for the supervisor: temperature in the models with
prices, after the January 2026 finding.

---

## Phase D. Drift handling

The features, models, folds and window are the same as in phase C. Each
method is a named experiment next to the phase C experiments.

Order: D1 can start now, because it is data collection only. D2–D4 start after
phase C. Before the first phase D run, fix the comparison pairs of D5 in the
config, so that they are chosen before any phase D result is seen.

| Method | Applies to | Task |
| --- | --- | --- |
| Capacity normalisation | all three families | D1, D2 |
| Level-relative target | all three families | D3 |
| Two-stage energy × shape | one configuration | D4 |

The supervisor suggested these on 16 December 2026, together with retraining
on recent data (already in place). A separate model for the trend itself is
not planned. Two years of data contain only a handful of commissioning dates,
which is too few to model, so mention it as future work.

### D1. Capacity step series (data collection can start now)

Wind power forecasts are normalised by installed capacity. No public time
series of electric boiler capacity exists, and several boilers were
commissioned inside the data period.

Done (17 December 2026, decision log): `docs/boiler_capacity_steps.csv`,
collected by hand from public sources. One row per project with commissioning
year 2025–2027, including those planned, with the columns `Capacity MW`,
`Operation from` and `Operation by` (the start window the source states),
`Date precision`, `Source URL`, `Source date` (with its basis) and
`Step date`. Exact days are almost never public.

- `Step date` is `Operation by`, but never earlier than the source's
  publication date, because a forecast issued on D−1 can only use capacity
  information that was public then. Planned projects have no step date.
  Never guess a date.
- One row `Existing fleet` holds the Energiateollisuus industry estimate of
  about 1 000 MW at the turn of 2024/25 (an estimate, not statistics). The
  Energiateollisuus statistics give no boiler capacity: their "kaukolämmön
  tuotantoon liittyvä sähkökapasiteetti" is the generation capacity of CHP
  plants.
- Copy the project file `boiler-weights/city_weights.md` to
  `docs/boiler_capacity_2025.md`, because it records the sources.
- The file belongs in `docs/`, not `data/raw/`, because it is collected by
  hand.

Caveats for the thesis:

- The sources give heat output capacity, not electrical input. The two are
  close for electric boilers. State this as an assumption.
- Dataset 371 may not cover every boiler on the list. Ask Fingrid which
  boilers are included and whether the set has changed since 3 December 2024.
- A step takes effect on its `Step date`, so the capacity on day D was
  public at the issue time. Where the source gives only a season or a year,
  or was published late, the step lags the real start by up to months.

Code (done, 17 December 2026): `features.read_capacity_steps(path)` and
`features.capacity_from_steps(days, steps, issue_days_before)`, which
returns the cumulative `Capacity MW` of the rows with a `Step date` before
the issue day of each market day: a source dated D-1 may appear after the
issue time, so it counts from market day D+1. Test: with one new boiler,
the capacity is the old sum up to its issue day and the new sum after it.

### D2. Capacity normalisation

The mean load of recent days mostly measures the price regime, because cheap
weeks have high load. Boilers run near full power in cheap quarters, so a high
quantile tracks the fleet size better. In a long expensive spell (January
2026), however, the boilers rarely run and a quantile falls too.

In the exploration notebook, compare these candidates over the development
period and plot them against the commissioning dates:

- the 95th and 99th percentiles and the maximum of the quarter load, over 56
  and 112 days;
- a running maximum of the daily 99th percentile, which never decreases. Check
  its largest jumps, because one outlier day sets the level for good;
- the capacity step series of D1.

Check whether the growth looks like steps or a trend. Choose one method
before running any forecast with it. Decide at the same time whether stage 1
of the two-stage model (D4) gets the chosen proxy as a feature, and log both
before the phase D run.

```yaml
normalisation:
  method: capacity_steps   # none | quantile | running_max | capacity_steps
  capacity_steps_file: docs/boiler_capacity_steps.csv
  min_proxy_mw: 10         # stop if any day has a smaller proxy
```

Implement only the chosen method, through `known_values`. In the normalised
experiments, divide the target and every load feature by the proxy, forecast,
then multiply back. Print the number of days with a proxy below
`min_proxy_mw` and stop if there are any.

Experiments: `<family>_with_prices_normalised` and
`<family>_without_prices_normalised` for all three families.

### D3. Level-relative target

The model learns the load relative to the recent level, so a larger fleet
changes the level but not the relationships the model learns. Heidrich et al.
(2022) do this for electrical load with a level profile plus a model of the
remainder. Clements & Hendry (1996) show that correcting for recent errors
removes the bias after a level shift.

The level is the mean load over the latest complete market days known at the
issue time:

```
L_D = mean load over market days D-1-N .. D-2   (N from the config)
```

- `difference` (default): target = load − L_D, every load feature minus L_D,
  forecast + L_D.
- `ratio`: target = load / L_D, forecast × L_D. L_D can be close to zero in a
  long expensive spell. Print the number of days with L_D below
  `min_level_mw` and stop if there are any. Do not clip or fill.

```yaml
level_relative:
  form: difference        # difference | ratio
  window_days: 7          # market days D-8 .. D-2
  min_level_mw: 10        # ratio form only
```

Code: `features.recent_level(table, days, window_days)`, reusing the logic of
`load_level`. The transform and its inverse live in one place, used by all
three families.

The recent level partly measures the price regime (D2), so this target may
remove part of the price signal. The with/without-prices pair shows whether
the measured value of prices shrinks.

Experiments: `<family>_with_prices_level_relative` and
`<family>_without_prices_level_relative`.

Tests: on a synthetic series whose level doubles on a given day, the
difference target has the same within-day pattern before and after, and the
inverse transform returns the original load exactly.

### D4. Two-stage model: daily energy × quarter shape

One model forecasts the energy of market day D, and a second forecasts how
that energy is spread over the quarters. This matches the energy/shape split
of the error report, so the thesis can say which stage limits the accuracy.

- **Stage 1, daily energy.** One row per market day. The target is
  `energy_mwh`. The features are day-level price summaries of D (mean,
  minimum, number of quarters below `cheap_price_eur_mwh`), the chosen
  day-level features of phase B and the proxy of D2. A year gives only about
  365 rows, so compare LASSO and LightGBM for this stage once and fix the
  choice.
- **Stage 2, shape.** One row per quarter. The target is load_q divided by
  the day's mean load, which averages 1 over the day. The features are the
  relative prices, hour, minute, weekday and holiday. Leave days with a mean
  load below `min_day_mean_mw` out of stage 2 training and print the count.
  Rescale the forecast shares so that they average exactly 1 over the day.
- **Forecast.** mean load (MW) = energy_mwh / (0.25 × number of quarters),
  then load_q = mean load × share_q.
- **Without prices.** No price feature in either stage. Stage 2 then reduces
  to a calendar profile.

```yaml
two_stage:
  energy_model: lasso      # lasso | lightgbm, compared once, then fixed
  shape_model: lightgbm
  min_day_mean_mw: 10
```

Experiments: `two_stage_with_prices` and `two_stage_without_prices`.

Tests: a synthetic day with a known energy and shape is reproduced exactly,
the shares of every day average 1, and a 100-quarter day keeps its energy.

### D5. Compare with the baseline

The pairs [phase C experiment, phase D experiment] are in
`evaluation.comparisons` since before the first phase D run: for each family
and price variant, the normalised and the level-relative experiment against
the phase C experiment (12 pairs), and the two-stage model against phase C
LightGBM with the same price variant, whose shape stage it shares (2 pairs).
Test each with the Giacomini–White test. With 14 tests, treat single p-values
near 0.05 with caution.

Then choose the final setup for each family: the phase C version or one
drift-handling method. Write the rule in the decision log before the phase D
runs. Suggested rule, confirmed unchanged after the phase D run (decision
log, 17 December 2026):

- The with-prices pair decides, because the with-prices setup is the one
  carried on to TK2 (E1). A method is eligible for a family if its
  Giacomini–White p-value against the phase C with-prices experiment is
  below 0.05.
- If both methods are eligible, the one with the lower 15-minute MAE over the
  validation months is chosen. If neither is, the family keeps its phase C
  version.
- The without-prices model of the family uses the same method, so that the
  value of prices is measured on the same setup.
- The two-stage model is not a family and replaces no family's setup. It is
  reported as a diagnostic of which stage, energy or shape, limits the
  accuracy.

Optional: rerun the final setup with a 180-day window. Rossi (2013)
recommends reporting results for more than one window length.

---

## Phase E. TK2, freeze and test

TK2 is developed on the validation months like everything else, so it comes
before the freeze. The test period ends on 1 March 2027, so the test run
cannot be made before its data are available in March 2027.

### E1. TK2 before gate closure (waits for the supervisor)

At 12:00 UTC the prices of day D are published, so they are data, not a
forecast. TK2 is meaningful for a forecaster before gate closure (12:00 CET,
which is 11:00 UTC in winter and 10:00 UTC in summer). Once agreed:

- Add a second forecast setup with an issue time before 10:00 UTC on D−1,
  for example 09:00 UTC. `known_values` will then refuse the prices of D.
- Use the final with-prices setup of each family from D5.
- The wind forecast of D is published at 10:00 UTC on D−1. Check whether an
  earlier forecast of Fingrid 246 exists, or leave wind out of this setup.
- Price inputs, as named experiments: (a) none; (b) the prices of D−1 as a
  simple forecast; (c) realised prices with synthetic errors of a realistic
  structure, a day-level shift plus AR(1) noise scaled to the price level,
  with seeds from the config. Independent noise on each quarter would keep
  most of the price ranks and understate the sensitivity.
- Decide whether these models train on realised prices or on the same kind
  of price forecast as they are tested with, and log the decision.

### E2. Freeze and test

1. Freeze the config and record the frozen protocol in the decision log.
   Juha tags the commit. Before the freeze, decide whether the frozen
   protocol clips every forecast at 0 MW. The load cannot be negative, so
   clipping can only lower each model's MAE; it is a physical bound, not
   imputation. Apply it to every model or to none, and decide it without
   comparing which model gains more. During development the forecasts are
   not clipped, as in phase C, and the error table counts the negative
   ones (`negative_forecast_quarters`).
2. Add `scripts/run_test.py`, which runs the test period with monthly refits
   for the frozen setups, TK2 included. It runs once, on a clean working
   tree.
3. In the thesis, call the validation figures development results. Phases B,
   C and D all chose on the same validation months, so those figures are
   optimistic. Only the test period gives an unbiased estimate.

### Any time after the supervisor meeting: update `CLAUDE.md`

Update the research questions and the "key assumption" paragraph in
`CLAUDE.md`. They still describe TK2 as noise on a perfect price forecast.

---

## Sources

- Clements & Hendry 1996, Intercept corrections and structural change,
  Journal of Applied Econometrics 11(5), 475–494,
  doi:10.1002/(SICI)1099-1255(199609)11:5<475::AID-JAE409>3.0.CO;2-9
- Giacomini & White 2006, Econometrica 74(6), 1545–1578,
  doi:10.1111/j.1468-0262.2006.00718.x
- Heidrich, Ludwig, Turowski, Mikut & Hagenmeyer 2022, Adaptively coping with
  concept drifts in energy time series forecasting using profiles,
  e-Energy '22, 459–470, doi:10.1145/3538637.3539759
- Kolassa 2020, International Journal of Forecasting 36(1), 208–211,
  doi:10.1016/j.ijforecast.2019.02.017
- Lago, Marcjasz, De Schutter & Weron 2021, Applied Energy 293, 116983,
  doi:10.1016/j.apenergy.2021.116983
- Rossi 2013, Advances in forecasting under instability, Handbook of Economic
  Forecasting, doi:10.1016/B978-0-444-62731-5.00021-X
- Tibshirani 1996, JRSS B 58(1), 267–288,
  doi:10.1111/j.2517-6161.1996.tb02080.x
