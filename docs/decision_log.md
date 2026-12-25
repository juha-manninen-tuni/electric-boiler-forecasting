# Decision log

Every change to the forecast setup, in date order: what changed, and which
validation result or argument prompted it. The validation months are used to
make these decisions, so their errors are development results and optimistic;
only the test period, run once with the frozen protocol, gives an unbiased
estimate. Numbers are not copied here: each entry names the `run_id` whose
saved results show them.

Entry format:

- **Date**, step of `docs/implementation_plan.md`
- **Change:** what was changed.
- **Why:** the result or argument that prompted it.
- **Runs:** the `run_id` before and after, where results changed.

---

## 11 December 2026, plan adopted

**Change:** adopted `docs/implementation_plan.md`, revised after review. No
code changed yet. Decisions fixed before any new results were seen:

- The models "without prices" use no price-derived feature, past prices
  included (`cheap_hours_d2` too). The main with/without pair leaves out the
  wind forecast in both models; a pair with wind in both is optional later.
- Model differences are tested with the Giacomini–White test on daily mean
  absolute errors; no Diebold–Mariano test. The tested model pairs, the rMAE
  reference (`same_hour_last_week`) and the skill reference
  (`price_rank_benchmark`) are fixed in the config in advance.
- `cheap_hours_d2` counts the hours of D−2 below a price threshold from the
  config; `energy_d2_mwh` is missing if any hour of D−2 is missing.
- Capacity proxy candidates to compare before fixing the normalisation: 95th
  and 99th percentile and maximum of hourly load over 56 and 112 days, and a
  running maximum of the daily 99th percentile.
- LASSO price inputs use the asinh transform by default (config option).
- The test period runs from a separate script, `scripts/run_test.py`, once,
  on a clean working tree; Juha tags the frozen commit.

**Why:** review of the setup on 11 December 2026: price information is known
at the 12:00 UTC issue time, LightGBM is biased low in winter, model
differences had no uncertainty, the benchmarks ignore prices, and the L2
objective does not match the MAE metric.

**Runs:** the baseline for step 1 is `20261215T085847Z`, on a clean working
tree at commit `f33df3a`. Run `20261211T115122Z` had uncommitted changes and
is not used.

---

## 15 December 2026, step 1: training window capped at 365 days

**Change:** `validation.training_window_days: 365`. Each refit trains on at
most the 365 latest complete market days; the window grows from the
development start until the January 2026 fold, then rolls.

**Why:** the Giacomini–White test (step 3) requires a bounded estimation
window, and a rolling window lets the model forget the smaller fleet of
winter 2024–25. Chosen for the test, not because of a validation result.

**Runs:** before `20261215T085847Z`. Preview `20261215T090000Z` (uncommitted
changes, not for the thesis): the benchmarks and the folds October to
December 2025 are unchanged, as expected; LightGBM is slightly worse overall,
and the winter under-forecast (January 2026, November 2026) remains. So
forgetting winter 2024–25 does not explain the winter bias, which points to
step 4. After: a run on a clean tree once step 1 is committed.

---

## 15 December 2026, step 2: error report extended

**Change:** in the monthly error table, `relative_mae` is renamed
`mae_over_mean_load`, and three columns are added: `rmae` (MAE divided by
the MAE of `evaluation.rmae_reference: same_hour_last_week` on the same
hours), `mean_abs_energy_error_mwh` and `mean_shape_mae_mw`, both from the new
`daily_errors`, which splits each market day's error into energy (level) and
hourly shape. Days with dropped hours are not rescaled. The number of model-days
with fewer comparable hours than their market day is printed (55 of 2130 in
the preview run: 11 days for each of 5 models).

**Why:** "rMAE" in Lago et al. (2021) means MAE relative to a naive forecast,
so the old name would have confused readers. The energy/shape split separates
"how much heat" from "when" (RQ3). Report only; no prediction changes.

**Runs:** no new run. `generate_results.py` reads `rmae_reference` from the
run's copy of the config, so it needs a run made after this change; the clean
run planned after step 1 can serve both steps. Preview on `20261215T090000Z`
(not for the thesis): in January 2026 LightGBM with prices has the smallest
shape error of all models but the largest daily energy error, so its winter
error is a level problem, not a timing problem. Input for step 4.

---

## 16 December 2026, forecast resolution changed to 15 minutes

**Change:** the forecasts and their scoring move from hours to the 15-minute
market time unit; the hourly resolution is dropped, and 15-minute MAE is the
primary metric. `scripts/build_quarter_hourly.py` builds
`data/interim/quarter_hourly.parquet`, one row per UTC quarter-hour. The
boiler load is the mean of the minutes of each quarter. Prices up to market
day 30 September 2025 are hourly, and each quarter gets the price of its
hour, which is the price it was traded at (`repeat_in_quarters`); the hourly
temperature is repeated in the same way. A quarter with load measured from
fewer than 12 of 15 minutes is masked (`evaluation.min_actual_minutes: 12`,
was 45 of 60). A market day has 96 quarters (92 or 100 at the DST changes).
The load of a quarter is known at its end. Whole-day lags keep the Finnish
clock time; a clock time that does not exist on the earlier day (03:00 to
03:45 on the spring DST day) uses the same quarter an hour later, so 03:15
becomes 04:15. The benchmarks are renamed `same_time_last_week` (also the
rMAE reference) and `same_time_latest_complete_day`, and both LightGBM
experiments get the feature `minute` (0, 15, 30 or 45). The daily energy
error counts 0.25 h per quarter. `generate_results.py` refuses hourly runs.

**Why:** requested by the supervisor. Since 1 October 2025 the day-ahead
market has a 15-minute market time unit, and in 99 % of its hours the four
quarter prices differ, so the forecast follows the unit the prices are set
in. 12 minutes is the nearest whole number at least as strict as 45 of 60;
11 would mask 31 quarters of the development period and 12 masks 33.
Accepted limitation: before October 2025 the four quarters of an hour share
one price, so the early folds train mostly on data without within-hour price
differences.

**Runs:** the hour means of the new table equal the old hourly table for
load in complete hours, prices, the wind forecast and temperature. The
earlier hourly runs, such as `20261215T085847Z`, are not comparable with
15-minute runs. Preview `20261216T102839Z` (uncommitted changes, not for the
thesis): the model ranking is unchanged, and the 15-minute MAE of each model
is close to its hourly MAE in `20261215T090000Z`, as expected from the small
within-hour variation of the load. After: a run on a clean tree once this
change is committed.

---

## 16 December 2026, plan reorganised into phases

**Change:** `docs/implementation_plan.md` replaced by a plan in phases A–E.
The same three model families (LASSO, LightGBM, MLP) run in every phase. The
feature set is chosen once in phase B. Phase C is the baseline without
explicit drift handling; phase D adds capacity normalisation, a
level-relative target and a two-stage energy × shape model. TK2 (price
forecast error, before gate closure) is developed on the validation months
before the freeze, and the test period runs after it, once its data are
available in March 2027.

**Why:** the supervisor's notes on concept drift (16 December 2026) and the
need to show how much drift handling improves on a baseline in this data.
A separate trend model is left as future work. TK2 comes before the freeze
because it is developed on the validation months like everything else.

**Runs:** clean run `20261216T110310Z` at commit `c7c8eeb` is the first
15-minute run and closes the entry on the 15-minute resolution.

---

## 16 December 2026, A3: figures per run

**Change:** `scripts/generate_results.py` writes its outputs to
`figures/<run_id>/` instead of overwriting `figures/monthly_errors.csv`.
`figures/README.md` names each output by its run folder.

**Why:** each thesis table must be traceable to the run it was made from,
and A4 adds a second output file. Report only; no prediction changes.

**Runs:** `figures/20261216T110310Z/monthly_errors.csv` is byte-identical to
the table the old code wrote for run `20261216T110310Z`.

---

## 16 December 2026, A4: Giacomini–White test

**Change:** `evaluation.giacomini_white` tests whether model B is more
accurate than model A, one-sided, on the daily mean absolute errors of the
two models on the same comparable quarters: the multivariate test of Lago et
al. (2021, Section 5.5) with the test function (1, d_{t−1}) and a χ²(2)
p-value. The pairs are fixed in `evaluation.comparisons` before any p-value
was seen: [`same_time_latest_complete_day`, `lightgbm_with_prices`] (the
benchmark becomes `price_rank_benchmark` in A5) and
[`lightgbm_without_prices`, `lightgbm_with_prices`]. `generate_results.py`
writes `figures/<run_id>/model_tests.csv` with the mean daily MAE of each
model, the number of days and the p-value. The mean daily MAE weights every
day equally, so it can differ slightly from the 15-minute MAE of
`monthly_errors.csv` on days with dropped quarters.

**Why:** MAE differences need uncertainty, and the errors of nearby quarters
are strongly autocorrelated, so the test uses one loss per market day. A
bounded training window (A1) makes the test valid.

**Check:** on 200 random cases of 100 to 450 days, the p-values equal those of
`epftoolbox`'s `GW(..., version="multivariate")` to within 3·10⁻¹⁴ (one-off
script outside the repository, no new dependency). Two notes on
`epftoolbox`: it takes the number of days from the larger array dimension,
so it needs more days than quarters per day, and its `1 − cdf` rounds very
small p-values to 0, where `exp(−x/2)` keeps them.

**Runs:** runs made before this change have no `comparisons` in their copy
of the config and get no model tests. Preview `20261216T120535Z` (uncommitted
changes, not for the thesis): its monthly table is byte-identical to that of
`20261216T110310Z`, so the predictions are reproducible; 426 market days, none
without comparable quarters, and LightGBM with prices is significantly more
accurate than both the benchmark and LightGBM without prices (p < 10⁻¹⁸).
The first p-values for the thesis come from a clean run once this change is
committed.

---

## 16 December 2026, A5: price-rank benchmark

**Change:** a new benchmark, `price_rank_benchmark`
(`models.price_rank_benchmark`), trained on the same quarters as the models
of each fold. Each training quarter's load is divided by its market day's
mean load; the price rank within the market day (`features.price_rank`, 1 for
the cheapest, ties averaged) is scaled to 24 equal bins; the share of a bin is
the mean load ratio in it; the forecast is the mean load of market days D−8
to D−2 times the share of the quarter's bin. `price_rank` is also a new
column of `model_features`, unused by the current experiments, for B1. It
replaces `same_time_latest_complete_day` in the first pair of
`evaluation.comparisons`. The number of quarters of a market day (92, 96 or
100) moves to `features.market_day_quarters`, which `daily_errors` now uses.

**Why:** the benchmarks of the same time on D−2 and D−7 ignore that the cheap
quarters move from day to day, so a price-aware rule is a stronger reference
for the value of prices. 24 bins instead of the planned 96, decided before
any result of the benchmark was seen: before 1 October 2025 the four quarters
of an hour share one price and so one average rank, and those market days
fill only 58 of the 96 bins (24 of 24 with 24 bins). The October 2025 fold
trains only on such days, so with 96 bins 38 bins would have no share and
their quarters no forecast. With 24 bins, each bin holds four adjacent price
ranks on a 96-quarter day. The benchmark raises rather than leave a
forecast missing. No threshold on the day's mean load is needed: the
smallest is 4.0 MW (13 March 2025), and the largest ratio of quarter load to
day mean on any development day is 5.9.

**Runs:** clean run `20261216T120937Z` at commit `7e37112` closes A4: it
reproduces preview `20261216T120535Z` exactly. Preview `20261216T121540Z`
(uncommitted changes, not for the thesis): the benchmark forecasts every
quarter (the comparable quarters are unchanged), it is the most accurate
benchmark over all months but only a little better than the flat mean of
D−8 to D−2, whose level it shares: its gain is in the shape of the day, not
the energy. LightGBM with prices remains significantly more accurate than it.
After: a clean run once this change is committed.

---

## 16 December 2026, A6: LightGBM objective and tree settings

**Change:** every LightGBM model uses `objective: l1` (was LightGBM's
default L2). Three tree settings are fixed in `lightgbm_settings`: `default`
(LightGBM's own tree settings), `smaller_trees` (`num_leaves` 15,
`learning_rate` 0.05, `num_iterations` 400) and `larger_leaves`
(`min_data_in_leaf` 100). Each LightGBM experiment names its setting; both
current experiments use `default`. The other two are used only for the
with/without-prices pair of phase C, to show whether the conclusions hold.

**Why:** the MAE is minimised by the median, and the L2 objective forecasts
the conditional mean (Kolassa 2020); the fleet load is close to on/off, so
the two differ. The settings are fixed before any run and not tuned on the
validation months. Sources: LightGBM documentation, Parameters (defaults
`num_leaves` 31, `learning_rate` 0.1, `num_iterations` 100,
`min_data_in_leaf` 20; `l1` is an alias of the `regression_l1` objective)
and Parameters Tuning ("Use small `num_leaves`" and `min_data_in_leaf`
against over-fitting, where a large value "can avoid growing too deep a
tree, but may cause under-fitting"; "Use small `learning_rate` with large
`num_iterations`" for accuracy). The exact values of the alternatives have
no source. `smaller_trees` combines an over-fitting change with an accuracy
change, so a difference cannot be attributed to one of them.

**Runs:** clean run `20261216T121729Z` at commit `c6adca5` closes A5: it
reproduces preview `20261216T121540Z` exactly, and is the L2 run before this
change. Preview `20261216T122351Z` (uncommitted changes, not for the thesis):
the benchmarks are unchanged; LightGBM with prices is about as accurate as
with L2 and LightGBM without prices slightly less, both are biased lower
over all months, as expected of the median of a load skewed towards high
values, and the winter under-forecast (December 2025 to February 2026,
November 2026) remains. Both model tests stay significant. The objective
does not explain the winter bias (input for C3). After: a clean run once
this change is committed.

---

## 16 December 2026, A7: LASSO

**Change:** `models.lasso_forecast` fits one linear model per Finnish clock
quarter (96 per refit; a 92- or 100-quarter day uses the models of its clock
times). Inputs: the experiment's feature columns without `hour` and `minute`,
which are constant within a clock quarter; `weekday` as six 0/1 dummies
(Monday left out) and `holiday` as a 0/1 dummy; price columns (`*_eur_mwh`)
through `asinh((x − median) / MAD)`; the continuous inputs standardised. The
transform and the scaler use the training rows of the clock quarter only.
`penalty: aic` chooses the LASSO penalty by AIC along the LARS path at every
refit (`LassoLarsIC`); `penalty: none` fits OLS on the same inputs. Rows with
a missing input are left out of training and get a missing forecast; the
counts are printed. New experiments `lasso_without_prices` and
`lasso_with_prices` (same features as the LightGBM pair) and the pair
[`lasso_without_prices`, `lasso_with_prices`] in `evaluation.comparisons`.
Each experiment now names its `model` (lightgbm or lasso).

**Why:** a linear model is easy to interpret and is the standard benchmark in
price forecasting (Lago et al. 2021, LEAR). Decided before any LASSO result
was seen, after reading LEAR's code in `epftoolbox` (`models/_lear.py`,
`data/_wrangling.py`):

- LEAR's asinh transform ("Invariant") first subtracts the median and divides
  by the MAD (scaled by 1/0.6745, `statsmodels.robust.mad`), both from the
  training data, and then takes asinh. A plain asinh of the price in EUR/MWh
  would act almost as a logarithm. LEAR transforms every non-dummy input and
  its target, which are prices; here only the price inputs are transformed,
  and the load target is not.
- LEAR does not scale its seven weekday dummies; neither does this model. One
  weekday dummy is dropped for LASSO as well as OLS, because `LassoLarsIC`
  estimates the noise variance from an OLS fit on the same inputs, which is
  singular with seven dummies and an intercept.
- The penalty is named per experiment instead of one `lasso.penalty` switch,
  so that the LASSO and OLS pairs of C1 can run in the same run.
- LEAR refits with coordinate descent (`Lasso`) at the penalty chosen by
  `LassoLarsIC`; this refit is left out, and the thesis states it.

**Runs:** clean run `20261216T122613Z` at commit `abc3f48` closes A6: it
reproduces preview `20261216T122351Z` exactly. Preview `20261216T123246Z`
(uncommitted changes, not for the thesis): the earlier models are unchanged,
and the LASSO forecasts are missing only where the lag benchmarks' are, so
the comparable quarters are unchanged. Training quarters left out for a
missing input: 1510 per refit in the early folds, falling to 20 in November
2026. They are the quarters whose D−2 or D−7 load lag falls before the data
start (3 December 2024) or in the load gaps of 15–16 December 2024, 17–20
January 2025 and 11–12 April 2025; LightGBM trains on them with the missing
inputs. LASSO with prices is significantly more accurate than LASSO without
prices, less accurate than LightGBM with prices over all months, but has the
smallest daily shape error of all models. LASSO is biased low in winter much
like LightGBM, which speaks against the hypothesis that the winter
under-forecast comes from trees not forecasting above the training range
(input for C3). After: a clean run once this change is committed.

---

## 16 December 2026, A8: MLP, and the L2 objective as a LightGBM setting

**Change:** `models.mlp_forecast` trains scikit-learn's `MLPRegressor`, one
row per quarter: `hour`, `minute`, `weekday` and `holiday` as 0/1 dummies,
prices through the asinh transform of LASSO (`mlp.price_transform`), the
continuous inputs and the target standardised on the training rows, the
dummies not. Fixed in advance, not tuned: two hidden layers of 64 units, 200
epochs, scikit-learn's default batch of 200 rows, no early stopping, and the
mean of the forecasts of 5 seeds. Rows with a missing input are handled as
for LASSO. The seeds are fitted in parallel with joblib (`mlp.n_jobs: 5`),
with BLAS limited to one thread per worker (`threadpoolctl`). `joblib` and
`threadpoolctl` are declared in `pyproject.toml` at the versions already
installed with scikit-learn (1.6.0 and 3.8.0); no package version changed.
New experiments `mlp_without_prices` and `mlp_with_prices` and their pair in
`evaluation.comparisons`. A fourth LightGBM setting, `l2_objective`
(`objective: l2`), for the with/without-prices pair of phase C.

**Why:** the MLP is the third model family of the plan. Option A of the
runtime choice (batch 200, 5 seeds), chosen by Juha: one fit at the planned
size took 45 s on synthetic data, a batch of 1000 only 1.75 times less, and
3 seeds would have made the seed average noisier. Parallel fitting cuts the
run time without changing the forecasts: with one BLAS thread per worker each
network is computed the same way whatever `n_jobs` is (tested with 1 and 4).
`MLPRegressor` offers only the squared error for a real-valued target, so the
MLP and LASSO forecast the conditional mean while LightGBM forecasts the median
(A6); `l2_objective` measures how much of the difference between the families
comes from the loss. Reaching 200 epochs is the fixed training length, so its
`ConvergenceWarning` is not shown.

**Runs:** clean run `20261216T124003Z` at commit `6f7d121` closes A7: it
reproduces preview `20261216T123246Z` exactly. Preview `20261216T124909Z`
(uncommitted changes, not for the thesis) took 11 minutes, against about 3
before the MLP. The earlier models are unchanged, the MLP leaves out the same
training and forecast quarters as LASSO, and the comparable quarters are
unchanged. The MLP with prices is significantly more accurate than without;
with prices the families rank LightGBM, LASSO, MLP over all months. The MLP
without prices is less accurate than every benchmark, which fits an untuned
network. All three families are biased low in December 2025 by about the
same amount, so the winter under-forecast is common to the families rather
than a property of trees (input for C3). `l2_objective` is not run until
phase C. After: a clean run once this change is committed.

---

## 16 December 2026, phase A closed

**Change:** none. Clean run `20261216T130203Z` at commit `038dec0` closes A8
and phase A: it reproduces preview `20261216T124909Z` exactly, the MLP
included, so the forecasts do not depend on the parallel workers. It is the
reference run for phase B. Its findings are in `docs/findings.md`.

---

## 16 December 2026, B1: candidate features

**Change:** `model_features` builds the candidate features of phase B for
every forecast quarter; no experiment uses them yet (B2 does). New:

- Relative prices of market day D: `price_minus_day_min_eur_mwh`,
  `negative_price` and `cheapest_n` (1 for the N cheapest quarters, N =
  `features.cheapest_n`), next to `price_rank` from A5.
- Recent load (`features.recent_values`): `load_d1_known_mean_mw`, the mean
  load of the quarters of market day D−1 ended by the issue time (52 in
  winter, 56 in summer) over the quarters with a load; `load_last_known_mw`,
  the quarter ending at the issue time, missing if it has no load;
  `energy_d2_mwh`, 0.25 h times the sum of the load of market day D−2, missing
  if any quarter has no load.
- Temperature: `temperature_last_24h_mean_c`, the mean national weighted
  temperature of the 24 hours ending `features.temperature_delay_hours`
  before the issue time, over the hours with a value. `published_at` now
  gives the temperature (end of its hour plus the delay), and `known_values`
  reads it only when given the delay.
- Storage proxy: `cheap_quarters_d2`, the quarters of market day D−2 below
  `features.cheap_price_eur_mwh`.

The price features are the prices, the relative prices and
`cheap_quarters_d2`. The availability test now covers the new columns,
temperature included, and each feature has its own test.

**Why:** plan B1. The three values were fixed from a description of load
against price over the development period, before any forecast with these
features was made (one-off script outside the repository; the reasoning is
in the config):

- `cheapest_n: 40`: the median daily energy in full-load quarters (load
  divided by a fleet-size proxy, the largest daily 99th percentile of the
  previous 56 days) is 42 before and 40 during the validation months.
- `cheap_price_eur_mwh: 20`: the load relative to the proxy stays high up to
  about 20 EUR/MWh in the validation months (10 before them); at 20 the
  median number of cheap quarters a day is 56 before and 20 during the
  validation months, at 10 only 2 during them.
- `temperature_delay_hours: 3`: FMI does not document the delay of its hourly
  observations; 3 hours is conservative. The temperature of day D is an
  observation made after the issue time, so it is not used here; a named
  perfect temperature forecast experiment can use it later.

**Data:** on the development period, the new features are missing for 1
(temperature) and 2 (`cheap_quarters_d2`) market days at the data start, 5
(`load_last_known_mw`) and 28 (`energy_d2_mwh`) days. The `energy_d2_mwh`
gaps come from single short quarters (3 to 10 measured minutes) masked by
`mask_short_quarters`; from May 2026 they recur on a Wednesday every four or
five weeks around 20:00 to 21:00 Finnish time, which looks like a regular
break in Fingrid's data. Ten of the 28 days are validation days.

**Runs:** preview `20261216T132336Z` (uncommitted changes, not for the
thesis): all predictions are identical to the clean phase A run
`20261216T130203Z`, as expected, because no experiment uses the new
features yet. No clean run is needed for B1.

---

## 16 December 2026, B1: energy of D−2 with a few missing quarters; perfect temperature switch

**Change:**

- `energy_d2_mwh` is now 0.25 h × the number of quarters of market day D−2
  × the mean load of its quarters with a load, and missing only if more than
  `features.max_missing_quarters_d2: 4` quarters have no load (was: missing if
  any quarter has no load). Both counts are printed.
- The realised mean temperature of market day D
  (`realised_temperature_d_mean_c`, `features.perfect_temperature`) reaches a
  model only through the per-experiment switch `perfect_temperature: true`
  (`features.experiment_inputs`). It is read from the table directly, because
  `known_values` refuses it; `model_features` never builds it, and any
  experiment without the switch that lists it stops the run before any model
  is trained. Plan C1 adds `<family>_with_prices_perfect_temperature` for all
  three families, whether or not B2 keeps temperature, as a diagnostic outside
  the model choice.

**Why:** the strict rule followed the plan, but the development period's
gaps in D−2 are one to three short quarters masked by
`mask_short_quarters`, mostly from a monthly break in the Fingrid data. Each
would have removed a whole forecast day from the LASSO and MLP forecasts
and so, through `comparable_quarters`, from the scores of every model in the
runs with this feature: 10 validation days. The B2 runs must score the same
days with and without each feature group, so the feature must not decide
which days are scored. A few missing quarters hardly change a day's energy.
Changed before any forecast used the feature. With the new rule the feature
is missing on 14 market days, all before the validation months (the data
start and the long load gaps of December 2024 to April 2025), and on no
validation day.

The perfect temperature experiments answer how much a perfect temperature
forecast of day D would add at most. Realised values replace forecasts only
in a named experiment (CLAUDE.md), so the switch makes the exception
explicit, and the tests check that no other path reads the temperature of D.

**Runs:** preview `20261216T144558Z` (uncommitted changes, not for the
thesis): all predictions identical to the clean phase A run
`20261216T130203Z`, because no experiment uses the changed features yet. No
clean run is needed.

---

## 16 December 2026, B2: decision rule of the group ablation (before any run)

**Change:** the feature groups of plan B1 are named once in the config
(`feature_groups`), and each experiment lists its groups. Four ablation
experiments per family, LightGBM with its `default` settings:

| Experiment | Groups | Reference |
| --- | --- | --- |
| `<family>_without_prices_recent_load` | core, recent load | `<family>_without_prices` |
| `<family>_without_prices_temperature` | core, temperature | `<family>_without_prices` |
| `<family>_with_prices_relative_prices` | core, basic prices, relative prices | `<family>_with_prices` |
| `<family>_with_prices_storage_proxy` | core, basic prices, storage proxy | `<family>_with_prices` |

**Decision rule, fixed before any of these experiments has run:**

- A group is kept if adding it to its reference lowers the 15-minute MAE over
  all validation months (October 2025 to November 2026, the `all` row of
  `monthly_errors.csv`) for at least two of the three families. Any decrease
  counts; no significance test is part of the rule.
- The non-price groups (recent load, temperature) are added to the core in
  the models without prices. The price groups (relative prices, storage
  proxy) are tested only within the models with prices, added to the core
  and the basic prices.
- Core and basic prices are not tested: the core is every model's base, and
  the basic prices define the models with prices (RQ1).
- Each group is tested on its own against its reference; the kept groups are
  combined in B3 without further testing.
- All experiments run in one clean run, so every model is scored on the same
  comparable quarters.

**Why:** plan B2. Groups rather than automatic selection per model, so that
the set answers the thesis questions and does not favour one family. Naming
the groups once keeps the feature lists of 18 experiments consistent, and a
check stops any experiment named `..._without_prices` that lists a price
group.

**Runs:** preview `20261216T150129Z` (uncommitted changes, not for the
thesis; 35 minutes): the six experiments of phase A are identical to the
clean run `20261216T130203Z`, and the comparable quarters are unchanged, so
every model is scored on the same quarters. Applying the rule to the preview
would keep recent load (lower for 3 of 3 families), relative prices (3 of 3)
and the storage proxy (2 of 3), and drop temperature (lower only for
LightGBM). The decision is taken on a clean run once this change is
committed (B3).

---

## 17 December 2026, B2: load publication delay and last-known fallback; recent-load ablation repeated

**Change:** `features.load_delay_minutes: 15`. A quarter of boiler load
(Fingrid 371) is taken as public 15 minutes after it ends (was: at its end).
`published_at` applies it, and `known_values` reads every load through it,
so it holds for recent load (`load_d1_known_mean_mw` now covers the quarters
of D−1 up to 11:30 UTC, 51 in winter and 55 in summer, and
`load_last_known_mw` is the quarter 11:30–11:45 UTC), the load lags, the
load-level and price-rank benchmarks, and `latest_complete_day`, which sets
the last training day. `published_at`, `known_values`, `lagged_consumption`
and `load_level` now take the config's `features` with the delays, with no
default, so no call can leave the delay out; the temperature delay is
always applied. The availability test now checks that the quarter ending at
the issue time is unpublished and the one before it published, and a test
moves the last known quarter with a longer delay.

With the delay, `load_last_known_mw` falls back: if the latest published
quarter has no load, the latest one with a load among the last
`features.max_last_known_lag_quarters: 4` published quarters (the last hour)
is used, and the value is missing if none has one. The number of market days
that used an earlier quarter is printed. The masked quarter itself stays
masked; only the feature falls back.

**Why:** Fingrid documents no publication delay for dataset 371, and a
quarter known at the very moment it ends assumes none at all. 15 minutes is
conservative for data updated every minute and is reported as an assumed
value (findings, limitations). Only recent load reads quarters this close
to the issue time: the lags of D−2 and D−7 and the complete days of the
benchmarks and the training windows end at least 13 hours before it.

The fallback follows the reasoning of `energy_d2_mwh` (decision log,
16 December 2026): a single masked quarter must not remove a forecast day
from the comparison of every model. With the strict rule, the preview below
lost market day 2 October 2025, because the quarter 11:30–11:45 UTC on
1 October 2025 was measured from 3 minutes and is masked. The cap of one
hour keeps a long outage from passing off an old value as the latest.

**Effect on B2 and B3:** the recent-load group changes, so its ablation is
repeated in one clean run with the same rule (decision log, 16 December
2026): `<family>_without_prices` (core) and
`<family>_without_prices_recent_load` for the three families, with their
Giacomini–White comparisons, fixed before the run. The other B2 results
(temperature, relative prices, storage proxy) read no recent load and stand
as decided on run `20261216T161639Z`. The fixed set of B3 is recorded after
this run.

**Runs:** preview `20261217T062136Z` (uncommitted changes, not for the
thesis; strict rule, before the fallback): the core models and all
benchmarks are identical to `20261216T161639Z`, so the delay changes only
recent load; market day 2 October 2025 was lost from the comparison (425
days). Under the B2 rule recent load was kept for all three families.
LightGBM with recent load was more accurate with the delay than without it
on the same quarters (207.6 → 200.7 MW): unexplained; not interpreted.
Preview `20261217T072635Z` (with the fallback, uncommitted changes, not for
the thesis): an earlier quarter was used on 1 of 727 market days, and 5
have no load in the last hour (missing, none in the validation months);
the comparison covers 426 days and 40 854 quarters again, as in
`20261216T161639Z`. Recent load lowers the MAE for all three families
(231.4 → 200.3, 214.6 → 191.0 and 267.5 → 243.1 MW).

Clean run `20261217T080256Z` (commit `991f07d`): predictions identical to the
preview `20261217T072635Z`; 426 days and 40 854 quarters compared. Recent
load lowers the MAE for all three families, so the B2 rule keeps it:

| Family | Core | Core and recent load | Mean error | Giacomini–White p |
| --- | --- | --- | --- | --- |
| LightGBM | 231.4 | 200.3 | −64.4 → −32.1 | 2·10⁻⁷ |
| LASSO | 214.6 | 191.0 | −47.9 → −30.4 | 2·10⁻⁹ |
| MLP | 267.5 | 243.1 | −50.9 → −24.2 | 0.008 |

(MAE and mean error in MW, `figures/20261217T080256Z/monthly_errors.csv` row
`all` and `model_tests.csv`.) An earlier clean run of the same commit,
`20261217T074713Z`, has the same predictions but is not used: the config
file was changed while it ran, and the run copied the file when it saved,
so its `config.yaml` is not the config it ran with. The run script now
saves the config text it read at the start.

---

## 17 December 2026, B3: the feature set is fixed; C1 experiments

**Decision:** the B2 rule keeps recent load, relative prices and the
storage proxy and drops temperature. Temperature, relative prices and the
storage proxy are decided on the clean run `20261216T161639Z` (commit
`dfabde2`, `figures/20261216T161639Z/monthly_errors.csv`, row `all`).
Recent load is decided on the clean run `20261217T080256Z` (commit `991f07d`), which
repeats its ablation with the load publication delay and the last-known
fallback (entry above). The MAE (MW) of the group added to its reference:

| Group | LightGBM | LASSO | MLP | Lower for | Decision |
| --- | --- | --- | --- | --- | --- |
| Recent load (to core; run `20261217T080256Z`) | 231.4 → 200.3 | 214.6 → 191.0 | 267.5 → 243.1 | 3 of 3 | keep |
| Temperature (to core) | 231.4 → 222.5 | 214.6 → 215.6 | 267.5 → 273.7 | 1 of 3 | drop |
| Relative prices (to core and basic prices) | 165.2 → 162.5 | 178.0 → 175.7 | 187.7 → 186.6 | 3 of 3 | keep |
| Storage proxy (to core and basic prices) | 165.2 → 159.0 | 178.0 → 168.0 | 187.7 → 188.1 | 2 of 3 | keep |

Both clean runs are identical to their previews, and each scores every
model on the same 40 854 quarters (426 market days). The relative-prices
group is kept by the rule, but its gain of 1–3 MW is of the size of the
run-to-run changes seen with the load delay (findings, limitations).

**The set, fixed for phases C and D** (combined without further testing, as
the rule says):

- without prices: core and recent load (9 inputs);
- with prices: core, basic prices, recent load, relative prices and storage
  proxy (16 inputs).

**Change:** the six main experiments use this set, and the 12 ablation
experiments are removed from the config. The `temperature` group stays
defined but unused. A group `realised_temperature`
(`realised_temperature_d_mean_c`) is added for the perfect temperature
experiments of C1. Also for C1, before any C1 result is seen:

- the sensitivity pair `ols_without_prices` and `ols_with_prices` (the LASSO
  pair with `penalty: none`), with two Giacomini–White comparisons, OLS
  against LASSO without and with prices, to test whether the penalty helps;
- `<family>_with_prices_perfect_temperature` for the three families: the
  with-prices set plus the realised mean temperature of market day D, with
  `perfect_temperature: true`. No significance test: it is a diagnostic
  outside the model choice.

**Why:** plan B2 and B3. The rule was fixed before the ablation ran. The
temperature result is reported as a finding (findings, 17 December 2026);
whether a forecast of D's temperature would help is left to the perfect
temperature diagnostic.

---

## 17 December 2026, C1: main runs with the fixed feature set

**Change:** none to the code; the C1 experiments of commit `1d5d9d1` were
run once.

**Runs:** clean run `20261217T083328Z` (commit `1d5d9d1`, 21 minutes, no
warnings; its `config.yaml` equals the committed config). Every model is
scored on the same 40 854 quarters (426 market days). The experiments
without prices are identical to the recent-load experiments of
`20261217T080256Z`. Results (MW, validation months October 2025 to
November 2026, `figures/20261217T083328Z/monthly_errors.csv` row `all` and
`model_tests.csv`):

| Experiment | MAE | Mean error | Giacomini–White p |
| --- | --- | --- | --- |
| price-rank benchmark | 213.3 | −2.5 | |
| LightGBM without / with prices | 200.3 / 145.6 | −32.1 / −34.7 | 5·10⁻²¹ |
| LASSO without / with prices | 191.0 / 151.8 | −30.4 / −30.0 | 1·10⁻²² |
| MLP without / with prices | 243.1 / 169.0 | −24.2 / −30.4 | 1·10⁻¹⁶ |
| OLS without / with prices | 189.7 / 150.8 | −29.0 / −27.0 | 1.0 and 1.0 (LASSO not more accurate) |
| perfect temperature, LightGBM / LASSO / MLP | 131.6 / 141.0 / 142.2 | −73.7 / −68.0 / −58.3 | no test (diagnostic) |

LightGBM with prices is also more accurate than the price-rank benchmark
(p = 2·10⁻¹⁹). The findings are in `docs/findings.md` (17 December 2026,
C1). C2 (frozen models) and C3 (winter errors) follow.

---

## 17 December 2026, C2: frozen-model diagnostic (set up before the run)

**Change:** three experiments `<family>_with_prices_frozen` with
`frozen: true`: the with-prices experiment of each family, trained in every
fold on the training quarters of the first fold (the market days complete
before 1 October 2025, from 4 December 2024) and so never refitted on newer
data. Training is deterministic, so the model is the same in every fold.
`generate_results.py` plots the monthly MAE and mean error of each frozen
experiment and its refitted experiment
(`figures/<run_id>/frozen_vs_refitted.png`). The run repeats the C1
experiments, so that frozen and refitted models are scored on the same
quarters in one run, which becomes the phase C run.

**Choices:** only the models with prices are frozen: they are the main
setups, and the diagnostic asks how much monthly refitting removes of the
drift, not how prices interact with it. No statistical tests (plan C2).
The commissioning dates are not on the plot yet: they come from
`docs/boiler_capacity_steps.csv` (D1), which does not exist yet, and no
date is guessed.

**Check:** in October 2025 the frozen and the refitted models train on the
same days, so their forecasts must be identical; any difference would mean
the frozen choice is wrong.

---

## 17 December 2026, C2: plot in the project style

**Change:** `frozen_vs_refitted` uses `boiler_forecast.plotting.apply_style()`
and Paul Tol's high-contrast colours (blue, red, yellow; one per family,
solid refitted, dashed frozen), is 15 cm wide and is saved as SVG
(`frozen_vs_refitted.svg`, was PNG). `plotting.WIDTH_INCHES` states the
width as exactly 15 cm (the earlier 5.9 inches, also 15 cm, was commented
as 16 cm).

**Why:** Juha's request, so that the figures can go into the thesis as they
are; the style module already existed for the notebooks.

Legends name the experiments as in the thesis (`plotting.label`:
"LightGBM with prices, frozen" for `lightgbm_with_prices_frozen`), not by
their config names.

---

## 17 December 2026, C2: frozen-model run

**Runs:** clean run `20261217T091758Z` (commit `f55969d`, 26 minutes, no warnings;
its `config.yaml` equals the committed config). It repeats C1 and adds the
three frozen experiments; the C1 experiments are identical to
`20261217T083328Z`, and every model is scored on the same 40 854 quarters
(426 market days). Check: in October 2025 the frozen forecasts equal the
refitted ones in all three families, as they must. This run is the phase C
run (C4). The plot `figures/20261217T091758Z/frozen_vs_refitted.svg` was made with the
later plot style (commits `196e8ea` and `ebffe37`); the numbers come only
from the run. Results (MW, row `all`): MAE refitted / frozen 145.6 / 173.2
(LightGBM), 151.8 / 156.1 (LASSO), 169.0 / 159.8 (MLP); mean error −34.7 /
−127.0, −30.0 / −72.4, −30.4 / −72.9. Findings, 17 December 2026 (C2).

---

## 17 December 2026, phase C closed (C3 and C4)

**Phase C run:** `20261217T091758Z` (commit `f55969d`): the C1 experiments, identical
to `20261217T083328Z`, and the frozen models of C2, all scored on the same
40 854 quarters (426 market days).

**C2:** models never refitted after September 2025 under-forecast the
high-load months (mean error −127, −72 and −73 MW against about −30 MW
refitted); monthly refitting follows the level growth only partly and
helps LightGBM most (findings, C2).

**C3:** `notebooks/05_winter_bias.ipynb` (exploration, not a thesis result)
on the phase C run. January 2026 lay outside the training window of its
refit: 55 % of its quarters cost more than 100 EUR/MWh (13 % in the window)
and 42 % were below −10 °C (1 %), but the load was as high as usual. The
models with prices under-forecast the more the colder it was (−139 to
−247 MW below −12.5 °C), while LightGBM without prices did not (−43 to
−4 MW). The winter errors are mostly errors in the daily energy (findings,
C3).

**Not changed:** temperature in the models with prices. B2 tested it only
in the models without prices, by the rule fixed before the run; adding it
now would be a choice made after seeing the results. It is raised with the
supervisor instead, together with the January 2026 finding. Phase D starts
from the B3 feature set.

## 17 December 2026, D1: capacity step table and its step-date rule

**File:** `docs/boiler_capacity_steps.csv`, in `docs/` as the plan says
(D1), because it is collected by hand. Juha listed 31 projects with
commissioning year 2025–2027 from public sources; Claude added the start
window, a quote, the source URL and the source's publication date for each,
and one row for the existing fleet. Exact days are almost never public: the
windows are a month, a quarter, a season or a year, or only "operating by"
the date of an announcement.

**Step date:** `Operation by`, but never earlier than the source's
publication date. A forecast issued on D−1 can only use capacity
information that was public then; otherwise the capacity feature leaks
future knowledge, the same issue as the load delay. Where a source has no
publication date, the date is its first capture in the Internet Archive or,
failing that, the day it was accessed (17 December 2026: Kotka, Nuijala).
Planned projects have no step date. The lag to the real start goes to the
limitations and is left there.

**Hepokorpi and Kolabacken:** 200 MW together, from Fortum's release of
6 May 2026, the only source; split 100 + 100 MW, and the split is assumed.

**Existing fleet:** the Energiateollisuus statistics give no boiler capacity.
Their "kaukolämmön tuotantoon liittyvä sähkökapasiteetti" (5 200 MW in
2024) is the generation capacity of the 107 CHP plants. The only open
figure is an industry estimate quoted by Vantaan Energia on 28 October
2025: about 1 000 MW at the turn of 2024/25, 1 500 MW then and 3 000 MW
expected by the end of 2026. It is cited as an estimate, not as statistics.

## 17 December 2026, D5: comparison pairs of phase D (before any phase D run)

Fixed before any phase D experiment exists or any phase D result is seen.
Each pair [A, B] is tested with the Giacomini-White test on daily MAE; a
small p-value means B is more accurate than A. A pair goes into
`evaluation.comparisons` of the config with its experiment, unchanged.

Capacity normalisation (D2), per family `lightgbm`, `lasso`, `mlp`:

- [`<family>_without_prices`, `<family>_without_prices_normalised`]
- [`<family>_with_prices`, `<family>_with_prices_normalised`]

Level-relative target (D3), per family:

- [`<family>_without_prices`, `<family>_without_prices_level_relative`]
- [`<family>_with_prices`, `<family>_with_prices_level_relative`]

Two-stage model (D4), against phase C LightGBM, whose shape stage it shares:

- [`lightgbm_without_prices`, `two_stage_without_prices`]
- [`lightgbm_with_prices`, `two_stage_with_prices`]

14 tests in all, so a single p-value near 0.05 is read with caution. The
measured value of prices under each method comes from comparing the
with/without pair's MAEs, as in C1; no further tests are added after the
results are seen.

## 17 December 2026, D3: level-relative target (set up before any run with it)

**Setup:** six experiments `<family>_{without,with}_prices_level_relative`,
the C1 pair of each family with `level_relative: true`. The level is the
mean load over market days D-8 to D-2 (`level_relative` in the config, the
window of the mean benchmark), read through `known_values`, so it respects
the load delay. Difference form, the plan's default: the target and every
load feature minus the level, `energy_d2_mwh` minus the level times
0.25 h times the quarters of D-2, and the forecast plus the level
(`features.to_level_relative`, `from_level_relative`).

**Ratio form not implemented:** no experiment uses it, and choosing it
after seeing the difference results would be a choice made on the
validation months.

**Check on the real data, no model trained:** only 4 December 2024, the
first development day, has no level (a training day only; its quarters are
left out of the level-relative training and the count printed). No
validation quarter lacks a level, so the comparison loses no quarters. The
transform adds no missing values. The level ranges from 108 to 871 MW
(median 332).

**Comparison pairs:** the six D3 pairs of the D5 entry, now in the config.
The run waits for the other phase D methods, so that phase D is one clean
run.

## 17 December 2026, D4: rule for the daily energy model (before any stage 1 forecast)

The plan (D4) compares LASSO and LightGBM for the daily energy stage once
and fixes the choice. Rule, fixed before any stage 1 forecast exists:

- In each validation fold, both models train stage 1 with the features of
  `two_stage_with_prices` on the fold's training days and forecast the mean
  load of each forecast day.
- Score: the MAE of the daily mean load (MW) over the validation days that
  are complete (at most `two_stage.max_missing_quarters` missing quarters)
  and that both models forecast.
- The model with the lower MAE is chosen for both price variants. LASSO is
  chosen if LightGBM is not more than 1 % better, because it is the simpler
  model.
- The script `scripts/compare_energy_models.py` prints the result; the
  choice and the numbers are recorded below this entry and set in
  `two_stage.energy_model`. Nothing else of D4 changes after it.

**Result (commit `6422d69`, `scripts/compare_energy_models.py`):** on all
426 complete validation days, the MAE of the daily mean load is 132.3 MW
for LASSO and 138.1 MW for LightGBM, so `two_stage.energy_model` is
`lasso` for both price variants. This is a choice of the stage 1 model,
not a phase D result.

**Smoke check on the January 2026 fold (no accuracy looked at):** no
missing forecasts, and the quarters of each day average to the stage 1
mean. With prices, stage 1 forecasts a negative mean load on 3 days of
the fold (288 quarters); the shares are never negative. The forecasts are
not clipped at zero, as in the phase C models.

## 17 December 2026, D4: negative forecasts are counted, clipping is decided before the freeze

**Development:** forecasts stay unclipped, as in phase C. The monthly error
table gets `negative_forecast_quarters`, the number of comparable quarters
each model forecasts below 0 MW, so the thesis can report how often it
happens and for which models. In the two-stage model a negative daily mean
from the linear stage 1 (likely in an expensive period) makes every quarter
of that day negative.

**Before the freeze (E2):** decide whether the frozen protocol clips every
forecast at 0 MW. The load cannot be negative, so clipping can only lower
each model's MAE; it is a physical bound, not imputation. It applies to
every model or to none, and is decided without comparing which model gains
more.

**D2 proxy in stage 1 of D4:** decided together with the D2 method and
logged before the phase D run.

## 17 December 2026, D2: capacity normalisation by the running maximum (before any run with it)

**Exploration:** `notebooks/06_capacity_proxies.ipynb` (commit `2b69265`), no
forecast used.

**Choice:** `running_max`, the running maximum of the daily 99th
percentile of the load over the complete market days up to D-2, known at
the issue time. The normalised experiments divide the target and every
load feature by it and multiply the forecast back.

**Why:**

- The load percentiles and maxima over 56 or 112 days follow the season,
  not the fleet (about 1 100 MW falling to about 600 MW in summer 2026),
  so they would remove part of the signal the models need.
- The capacity steps of D1 fail on data availability before October 2025:
  the existing-fleet estimate was not public, so the known capacity is 0 to
  290 MW and every training window up to autumn 2026 contains those days.
  They also fail on scale: observed peaks are only 0.6 to 0.8 of the listed
  capacity.
- The running maximum is the only candidate that behaves like capacity: it
  never falls, and each of its large jumps is a sustained plateau (11 to 69
  quarters within a few MW of the day's top), not an outlier.

**Caveat (for the thesis):** the running maximum is a lower bound on the
capacity of the measured fleet. It rises only when a cold, cheap spell lets
the boilers run at full power, so it lags fleet growth until such a spell
comes; that is why its steps line up with the weather rather than with the
commissioning dates. Normalisation may therefore help least in the first
cold spell after new boilers are added.

**Two-stage model (D4), design choice:** stage 1 does not get the proxy.
Keeping the LASSO-versus-LightGBM decision of D4, made without the proxy,
unchanged matters more than a possible small gain; the normalised
experiments already measure what the proxy is worth.

**Setup:** six experiments `<family>_{without,with}_prices_normalised`, the
C1 pair of each family with `normalised: true`; `normalisation` in the
config (`daily_quantile: 0.99`, `min_proxy_mw: 10`); the six D2 pairs of
the D5 entry. Check on the real data, no model trained: the proxy read
through `known_values` matches the notebook's monthly means, only
4 December 2024 (a training day only) has none, no validation quarter lacks
one, and its minimum is 239 MW.

## 17 December 2026, phase D run

**Run:** `20261217T115627Z` (commit `c16be42`, no uncommitted changes; the
saved config equals the committed one). All 28 experiments and the
benchmarks, scored on the same 40 854 quarters (426 market days) as
phase C. The 18 phase C models and benchmarks are identical to run
`20261217T091758Z` (largest difference 0.0 MW, the same missing values).
The level-relative and normalised experiments left out only the 96
quarters of 4 December 2024, in the first folds. Tables:
`figures/20261217T115627Z/monthly_errors.csv` and `model_tests.csv`.

**D5 tests** (mean daily MAE, phase C → phase D, p-value of the
Giacomini-White test; 14 tests, so a single p-value near 0.05 is read with
caution):

| Pair | Without prices | With prices |
| --- | --- | --- |
| LightGBM normalised | 200.3 → 201.5, p = 1.0 | 145.5 → 138.5, p = 0.008 |
| LASSO normalised | 190.9 → 194.4, p = 1.0 | 151.8 → 153.3, p = 1.0 |
| MLP normalised | 243.1 → 240.6, p = 0.92 | 168.9 → 156.1, p = 0.003 |
| LightGBM level-relative | 200.3 → 201.4, p = 1.0 | 145.5 → 147.2, p = 1.0 |
| LASSO level-relative | 190.9 → 187.2, p = 0.017 | 151.8 → 150.8, p = 0.098 |
| MLP level-relative | 243.1 → 248.8, p = 1.0 | 168.9 → 171.6, p = 1.0 |
| Two-stage vs LightGBM | 200.3 → 192.8, p = 0.027 | 145.5 → 154.6, p = 1.0 |

No phase D choice is made here: which setups are frozen for the test
period is decided in E1/E2.

## 17 December 2026, D5: final setup of each family (rule confirmed after the run)

**Rule:** the rule suggested in the plan (D5), unchanged. The with-prices
pair decides; a method is eligible if its Giacomini-White p-value against
the phase C with-prices experiment is below 0.05; if both methods are
eligible, the lower 15-minute MAE over the validation months wins; if
neither is, the family keeps its phase C version; the without-prices model
uses the same method; the two-stage model is a diagnostic, not a family.

**Slip, recorded as it happened:** the plan asks for the rule to be logged
before the phase D run. It was not. The rule stood in the plan, marked "to
be confirmed", from commit `8c930d0` (16 December 2026), before the phase
D run (`20261217T115627Z`, commit `c16be42`, 17 December 2026). It was
confirmed after the results were seen, without any change, because
changing it then would have been a choice made on the validation months.

**Result** (run `20261217T115627Z`, `model_tests.csv`):

| Family | Normalised (D2) | Level-relative (D3) | Final setup |
| --- | --- | --- | --- |
| LightGBM | p = 0.008, eligible | p = 1.0 | `lightgbm_{without,with}_prices_normalised` |
| MLP | p = 0.003, eligible | p = 1.0 | `mlp_{without,with}_prices_normalised` |
| LASSO | p = 1.0 | p = 0.098 | `lasso_{without,with}_prices` (phase C) |

**Multiple testing (for the thesis):** the rule applies p < 0.05 to each of
the 14 phase D tests. With a Holm correction over the 14, the MLP pair
still passes (adjusted p = 0.042), but the LightGBM pair does not (0.102).
The rule is kept as it is, but the thesis must say this, so that the
LightGBM choice is not presented as stronger than it is; the test period
shows whether it holds.

**180-day window:** not run. Phases B to D already made enough tests after
seeing validation results; if it is run later, it is reported only as a
robustness check and chooses nothing.

## 17 December 2026, post-hoc experiment: heating degrees in the final with-prices setups (before the run)

**Post hoc, and why:** motivated by the seasonal pattern of the errors seen
in the validation months: the models with prices under-forecast in cold
weather (C3, January 2026) and over-forecast in summer 2026 at middle
prices (10 to 60 EUR/MWh), in every family and in phase C as well
(findings, 17 December 2026). Both fit a missing heat-demand signal: the
models map price to load without knowing whether heat is needed. B2 dropped
temperature only for the models without prices. This experiment is
therefore chosen after seeing validation results, and is reported as such.

**Input (option B):** the observed national weighted temperature known at
the issue time, the mean of the 24 hours that end
`temperature_delay_hours` before 12:00 UTC on D-1
(`temperature_last_24h_mean_c`, read through `known_values`). It is truly
available at the issue time, so it is a valid input and not a perfect
forecast. It cannot see a cold spell that starts on D, so the result is a
lower bound on what temperature can add; the C1 perfect-temperature
experiments (realised temperature of D) are the upper bound. Option A, an
archived day-ahead temperature forecast (Open-Meteo Previous Runs), stays
for the supervisor meeting; before choosing it, check that the same
archive covers the test period in the same form, because mixing sources
between validation and test would be worse than B.

**Form: heating degrees,** `heating_degrees_last_24h_c` = max(17 °C - T, 0)
with T the 24-hour mean above, base `heating_degree_base_c: 17` in the
config. For LightGBM the form matters little; LASSO is linear and cannot
learn from plain temperature the kink near 17 °C, above which heat demand no
longer falls. The base 17 °C is the indoor temperature of FMI's heating
degree days (S17, Ilmatieteen laitos, "Heating degree days",
https://en.ilmatieteenlaitos.fi/heating-degree-days). FMI's S17 also counts
zero for days whose mean is at least +10 °C (1 January to 30 June) or
+12 °C (1 July to 31 December); that seasonal rule is not used here, so
the feature is not FMI's heating degree day but uses its base: the input is
a 24-hour mean ending at the issue time, not a calendar day, and the rule
would add a jump at 10 or 12 °C and a dependence on the calendar half-year
that the simple kink does not need.

**Experiments:** the final with-prices setup of each family (D5) plus the
group `heating_degrees`, nothing else changed:
`lightgbm_with_prices_normalised_heating_degrees`,
`mlp_with_prices_normalised_heating_degrees`,
`lasso_with_prices_heating_degrees`.

**Comparison pairs, fixed now:** each against the same setup without it,
three Giacomini-White tests:

- [`lightgbm_with_prices_normalised`, `lightgbm_with_prices_normalised_heating_degrees`]
- [`mlp_with_prices_normalised`, `mlp_with_prices_normalised_heating_degrees`]
- [`lasso_with_prices`, `lasso_with_prices_heating_degrees`]

**Rule:** the same as D5, p < 0.05 on the pair. The result decides nothing
by itself: whether heating degrees enter the frozen setup is decided with
the supervisor. One feature set and one run on a committed tree; the
monthly bias is reported as a description, not tested.

## 17 December 2026, heating degree experiment: run and result

**Form kept:** max(17 °C - T, 0), as logged before the run. Before
scoring, Juha confirmed it rather than FMI's full S17 rule. A switch would
add a second version and another round of tests made after the fact. FMI's
+10/+12 °C rule is a calendar convention for degree-day statistics, not a
measured cut-off of heat demand: cool summer days still raise district
heating load a little, and the summer over-forecast is the signal the
feature should carry. The rule would also add a calendar jump at the start
of January and of July that LASSO cannot smooth. The thesis cites FMI for
the 17 °C base and says in one sentence why the rule is left out.

**Run:** `20261217T141018Z` (commit `64fba31`, no uncommitted changes, the
saved config equals the committed one). The 32 earlier models give the same
forecasts as run `20261217T115627Z` (largest difference 0.0 MW). The new
models miss the same 32 quarters as `lasso_with_prices`, so all are scored
on the same 40 854 quarters (426 market days). An earlier start of this run
was stopped before it saved anything, because `docs/findings.md` was edited
while it started; it was restarted after that edit was committed.

**Tests** (mean daily MAE without → with heating degrees, Giacomini-White):

| Pair | MAE (MW) | p-value |
| --- | --- | --- |
| LightGBM with prices, normalised | 138.5 → 117.4 | 4e-11 |
| MLP with prices, normalised | 156.1 → 132.7 | 4e-8 |
| LASSO with prices | 151.8 → 143.1 | 6e-7 |

All three pass the p < 0.05 rule, and they would pass a Holm correction
over these 3 tests or over all 17 phase D tests. By the log entry before
the run, this decides nothing by itself: whether heating degrees enter the
frozen setup is decided with the supervisor. Tables:
`figures/20261217T141018Z/monthly_errors.csv` and `model_tests.csv`.

---

## 23 December 2026: Giacomini–White test for forecasts two steps ahead, and a bounded capacity proxy (before run 1)

Both changes follow from reading the published article (Giacomini and White
2006, Econometrica 74(6), 1545–1578) and were made before run 1. No model was
trained.

**Test:** `evaluation.giacomini_white` now uses the test function
(1, d_{D−2}) instead of (1, d_{D−1}). The test function may use only what is
known when the forecast is issued (Section 3.3, p. 1556), and market day D−1
is not complete at 12:00 UTC. Day D is thus two steps after the latest known
loss, so the variance includes the covariance between consecutive days, at
full weight (Eq. 6 and Theorem 3, p. 1556). The R² shortcut of the earlier
version holds for one step only (Comment 7, p. 1555). If the variance matrix
is not positive definite, the covariance gets the Newey–West weight 0.5.
The article does not discuss a day whose losses are partly known: treating
the forecast as two steps ahead is a choice of this thesis. The test no
longer equals that of `epftoolbox` (entry A4, 16 December 2026).

**Effect on the saved run** `20261217T141018Z` (p-values, before → after;
its `model_tests.csv` still has the earlier ones):

| Pair | Before | After |
| --- | --- | --- |
| LightGBM without → with prices | 5e-21 | 8e-11 |
| LASSO without → with prices | 1e-22 | 1e-11 |
| MLP without → with prices | 1e-16 | 6e-10 |
| LightGBM with prices → normalised | 0.008 | 0.036 |
| MLP with prices → normalised | 0.003 | 0.049 |
| LASSO without prices → level-relative | 0.017 | 0.12 |
| LightGBM without prices → two-stage | 0.027 | 0.056 |
| LightGBM normalised → with heating degrees | 4e-11 | 2e-8 |
| MLP normalised → with heating degrees | 4e-8 | 5e-7 |
| LASSO with prices → with heating degrees | 6e-7 | 0.011 |

The benefit of prices stays clear. That of capacity normalisation does not
pass a Holm correction over the 14 tests of D5, so it is not claimed before
run 1 has tested it again.

**Capacity proxy:** `features.running_max_proxy` takes the maximum over the
latest `normalisation.window_days` (365) market days up to D−2 instead of all
earlier days. The test requires a bounded estimation window (p. 1552 and
Comment 3, p. 1554), and the maximum over all earlier days grows without
limit. The values are identical for every quarter of the development period,
so earlier normalised results stand.

---

## 23 December 2026: shape error from the shares of the day (before run 1)

**Change:** `shape_mae_mw` in `evaluation.daily_errors`, and so
`mean_shape_mae_mw` in the monthly table, is now the mean absolute error left
after the forecast of each market day is scaled to the measured energy of the
day. Before, the day's mean error was subtracted (entry of 15 December 2026,
step 2). Report only: no forecast, MAE, energy error or test changes, and no
model needs retraining.

**Why:** subtracting the mean error does not isolate the timing. If the load is
100 MW in the first half of the day and 0 MW in the second, and the forecast is
200 and 0 MW, the timing is right, but errors of +50 and -50 MW are left. Scaled
to the measured energy, no error is left. The new measure compares each
quarter's share of the daily energy, as the two-stage model (D4) does, and
stays in MW. It rests on an assumption too: a forecast too high by the same
number of MW in every quarter now has a shape error, and before it had none.

**Negative forecasts** count as 0 MW in this measure only. Otherwise they could
bring the forecast energy of a day close to zero and the factor out of bounds.
A day whose forecast is never above 0 MW has no shape error; their number is
printed.

**Earlier results:** every shape error reported before this entry, in
`docs/findings.md`, notebook 05 and the saved `monthly_errors.csv` files, uses
the old measure under the same column name. Run `generate_results.py` again on a
run to replace them.

**Effect on the saved run** `20261217T141018Z` (validation months, mean over
the market days, in MW; energy error spread over 24 hours):

| Model | Energy error | Shape error, before | Shape error, after |
| --- | --- | --- | --- |
| LightGBM with prices | 123.8 | 74.5 | 77.8 |
| LASSO with prices | 128.4 | 76.4 | 80.8 |
| MLP with prices | 143.5 | 85.6 | 102.7 |

The finding that most of the error is in the daily level (17 December 2026,
phase B) holds with the new measure, for these three models in every validation
month. The new measure is large on single days when a model forecasts almost no
load except in a few quarters: up to 861 MW for the MLP with prices. The MLP
with prices has no shape error on one day.

---

## 24 December 2026: late MEPS runs are skipped (before run 1)

**Change:** `meps.read_meps_temperatures` skips a run whose files were created
after the issue time and prints its name. Before, it stopped with an error. The
market day after a skipped run has no temperature forecast, like the day after
a run that is missing from the archive. The gaps are not filled with another
run or with observations.

**Why:** a forecast may use only data that were available at 12:00 UTC on D-1.
Of the 726 runs downloaded, two are late:

| Run (06 UTC) | Problem | Market day without a forecast | Used for |
| --- | --- | --- | --- |
| 8 May 2025 | Created at 12:14 UTC | 9 May 2025 | Training |
| 22 September 2025 | Created at 15:41 UTC | 23 September 2025 | Training |
| 2 September 2026 | Missing from the archive | 3 September 2026 | Validation, training |

The other 724 of the 727 market days of the development period have a forecast.
No model uses the MEPS temperatures yet, so no result changes.

---

## 24 December 2026: four new inputs for the feature selection (before any run with them)

**Change:** `features.model_features` builds three new features, and the linear
model can use the product of two inputs. No experiment uses them yet, so no
result changes.

| Input | Definition | Reason |
| --- | --- | --- |
| `heating_degrees_forecast_c` | max(17 °C - T, 0), with T the mean MEPS forecast over market day D (06 UTC run of D-1) | Heat demand limits how much the boilers are used, and a forecast can see a cold spell that starts on D |
| `day_mean_price_minus_week_eur_mwh` | Mean price of D minus the mean price of D-7 to D-1 | The boilers seem to respond to the price compared with recent prices (notebook 03), and recent prices hint at the heat in storage |
| `load_last_week_mean_mw` | Mean load of D-8 to D-2 | Follows fleet growth and operating conditions; Fan and Hyndman (2012) kept a seven-day mean |
| `interaction` of a LASSO experiment | Product of two inputs, such as price and heating degrees, after the price transform | A linear model cannot otherwise learn that the effect of the price depends on heat demand |

- `scripts/build_quarter_hourly.py` adds the column `temperature_forecast_c`
  to the quarter-hourly table, so the table must be built again.
- The new feature groups are `weekly_load`, `weekly_prices` (a price group) and
  `temperature_forecast`. The window of seven days is `features.recent_days`.
- 9 May 2025, 23 September 2025 and 3 September 2026 have no temperature
  forecast, so the heating degrees are missing. LASSO and the MLP make no
  forecast for a day with a missing input, so 3 September 2026 drops out of the
  comparison of every model in a run with this input.
- In the level-relative experiments `load_last_week_mean_mw` is always 0,
  because the recent level is the same mean.

---

## 24 December 2026: feature selection for each model family, and the rules of the comparison (before any run)

**Change:** the experiments of the config are replaced by the 18 experiments
of a new feature selection. Each family (LASSO, LightGBM, MLP) is trained with
all inputs (`<family>_all_inputs`) and without one group at a time
(`<family>_without_<group>`):

| Group | Inputs | Tested |
| --- | --- | --- |
| `time_of_day` | hour, minute | no, always kept |
| `price_level` | price of the quarter, mean price of D | no, always kept |
| `price_order` | rank, difference from the lowest price, negative price, 40 cheapest quarters | yes |
| `recent_prices` | cheap quarters of D-2, mean price of D minus the week before | yes |
| `past_load` | same time on D-2 and D-7, latest value, mean of D-1 so far, energy of D-2, mean of D-8 to D-2 | yes |
| `temperature` | heating degrees observed over the last 24 hours and forecast for D; for LASSO also price times forecast heating degrees | yes |
| `day_type` | weekday, holiday | yes |

**Selection rule:** a family drops a group if its MAE over all validation
months (October 2025 to November 2026, the `all` row of `monthly_errors.csv`)
is lower without it. Each family is judged on its own. Any decrease counts,
and no significance test is used. `generate_results.py` writes the table
`input_selection.csv`. The groups are dropped together, so the reduced set of
each family is then run once. If its MAE is not lower than with all inputs,
the family keeps all inputs.

**Rules of the later runs, also fixed now:**

- Each family is compared in four versions with its selected inputs: never
  refitted, refitted monthly, refitted with the load relative to its recent
  level, and refitted with the load divided by estimated capacity.
- A growth method enters the final model of a family only if it lowers the MAE
  of the monthly refits and passes the Giacomini-White test (5 % level) after
  Holm's correction. If both pass, the one with the lower MAE is used.
- There are 15 tests, corrected within each group: the final models against
  the price-rank benchmark (3), the two growth methods against monthly refits
  (6), and published prices and a price forecast against no prices (6). The
  source of the price forecast is still to be agreed with the supervisor.

**Also changed:**

- Negative forecasts are raised to 0 MW in every model and benchmark before
  they are saved, because the load cannot be negative.
- 9 May 2025, 23 September 2025 and 3 September 2026 have no temperature
  forecast. They are left out of the training and the forecasts of every
  experiment, so that models with and without temperature use the same days.

**Why:** the selection of 17 December tested temperature only without prices
and dropped it, but heating degrees later lowered the MAE of the models with
prices. The new inputs also have to be tested. Backward elimination by group
follows Fan and Hyndman (2012), who also selected the inputs of their
regression model and neural network separately. Groups are tested instead of
single inputs because the inputs within a group carry much of the same
information.

**Limitation:** the same months are used for the selection and the comparison,
so the validation MAE is slightly optimistic. The test period is not used.

**Effect on earlier work:** the earlier experiments and their groups are in the
`config.yaml` of each run. `scripts/compare_energy_models.py` needs the
two-stage experiment, so it no longer runs with this config; use commit
`95093ef` to repeat it.

---

## 24 December 2026: feature selection run and the final inputs of each family

**Run:** clean run `20261224T205714Z` (commit `bd2a9cd`, 25 minutes): the 18
experiments of the feature selection and the four benchmarks, October 2025 to
November 2026, scored on the same 40 758 quarters.

**Result** (MAE in MW over all validation months, from
`figures/20261224T205714Z/input_selection.csv`; the difference is without the
group minus all inputs):

| Family | Group left out | All inputs | Without the group | Difference | Dropped |
| --- | --- | --- | --- | --- | --- |
| LASSO | `day_type` | 133.509 | 133.611 | +0.102 | no |
| LASSO | `past_load` | 133.509 | 161.181 | +27.672 | no |
| LASSO | `price_order` | 133.509 | 133.737 | +0.229 | no |
| LASSO | `recent_prices` | 133.509 | 139.179 | +5.670 | no |
| LASSO | `temperature` | 133.509 | 138.628 | +5.119 | no |
| LightGBM | `day_type` | 133.868 | 134.038 | +0.170 | no |
| LightGBM | `past_load` | 133.868 | 160.301 | +26.432 | no |
| LightGBM | `price_order` | 133.868 | 134.586 | +0.717 | no |
| LightGBM | `recent_prices` | 133.868 | 135.028 | +1.160 | no |
| LightGBM | `temperature` | 133.868 | 141.015 | +7.147 | no |
| MLP | `day_type` | 136.695 | 139.623 | +2.928 | no |
| MLP | `past_load` | 136.695 | 174.231 | +37.535 | no |
| MLP | `price_order` | 136.695 | 140.011 | +3.316 | no |
| MLP | `recent_prices` | 136.695 | 144.910 | +8.215 | no |
| MLP | `temperature` | 136.695 | 159.119 | +22.424 | no |

**Check of the reduced sets:** not run. No family drops a group, so there is no
reduced set to compare with all inputs.

**Final inputs:** LASSO, LightGBM and the MLP each keep all seven groups:
`time_of_day`, `price_level`, `price_order`, `recent_prices`, `past_load`,
`temperature` and `day_type`. LASSO also keeps the product of the price and the
forecast heating degrees (`interaction`). The config is unchanged.

---

## 24 December 2026: setup of the model comparison (before the run)

**Change:** the 18 selection experiments are replaced by the 12 of the model
comparison: each family with its selected inputs (all inputs, run
`20261224T205714Z`) in four versions.

| Experiment | Training |
| --- | --- |
| `<family>_with_prices` | refitted monthly |
| `<family>_with_prices_frozen` | once, on the market days complete before October 2025 |
| `<family>_with_prices_level_relative` | refitted monthly, load relative to the mean of D-8 to D-2 |
| `<family>_with_prices_normalised` | refitted monthly, load divided by estimated capacity |

- The settings of the growth methods are those of 17 and 23 December 2026.
- The six tests of the growth methods are the group `growth_methods` of
  `evaluation.comparisons`. `model_tests.csv` now also has the p-value after
  Holm's correction within each group (`p_value_holm`), which decides whether
  a method is used, by the rule of the entry before the selection run.
- The frozen models are compared by month without a test.
- The tests against the price-rank benchmark and against no prices need the
  final models, so they follow in the next run.
- `<family>_with_prices` has the same setup as `<family>_all_inputs` of the
  selection run, so their forecasts should be identical.

**Known before the run:** in the selection run the models with temperature
forecast too low on average (LASSO -68 MW, LightGBM -74 MW, MLP -40 MW). In
the runs of 17 December, with fewer inputs, normalisation lowered the MAE of
LightGBM and the MLP. The comparison is therefore not blind to the validation
months, and the final test is needed to confirm it.

---

## 25 December 2026: model comparison run and the growth method of each family

**Run:** clean run `20261224T214954Z` (commit `f4bd38e`, 17 minutes): 12
experiments and the four benchmarks, October 2025 to November 2026, scored on
the same 40 758 quarters. The forecasts of `<family>_with_prices` equal those
of `<family>_all_inputs` in run `20261224T205714Z` (largest difference 0.0 MW).

**Errors** over all validation months (MW, row `all` of
`figures/20261224T214954Z/monthly_errors.csv`; the mean error is forecast minus
actual):

| Model | MAE | Mean error |
| --- | --- | --- |
| `lasso_with_prices` | 133.509 | −67.957 |
| `lasso_with_prices_frozen` | 165.319 | −126.250 |
| `lasso_with_prices_level_relative` | 132.802 | −11.912 |
| `lasso_with_prices_normalised` | 116.294 | −13.558 |
| `lightgbm_with_prices` | 133.868 | −73.672 |
| `lightgbm_with_prices_frozen` | 185.385 | −159.754 |
| `lightgbm_with_prices_level_relative` | 129.619 | −5.216 |
| `lightgbm_with_prices_normalised` | 112.389 | −9.670 |
| `mean_last_7_complete_days` | 220.799 | −2.743 |
| `mlp_with_prices` | 136.695 | −39.685 |
| `mlp_with_prices_frozen` | 174.495 | −122.328 |
| `mlp_with_prices_level_relative` | 138.234 | 0.521 |
| `mlp_with_prices_normalised` | 120.217 | −15.728 |
| `price_rank_benchmark` | 213.737 | −2.520 |
| `same_time_last_week` | 258.572 | −3.044 |
| `same_time_latest_complete_day` | 245.589 | −1.040 |

**Tests of the growth methods** (Giacomini-White on the daily MAE of 425 market
days, `figures/20261224T214954Z/model_tests.csv`; Holm's correction over the six
tests):

| Monthly refits | Growth method | Daily MAE, refits | Daily MAE, method | `p_value` | `p_value_holm` |
| --- | --- | --- | --- | --- | --- |
| `lasso_with_prices` | `_level_relative` | 133.491 | 132.791 | 0.529 | 1.000 |
| `lasso_with_prices` | `_normalised` | 133.491 | 116.293 | 5.4e-07 | 3.2e-06 |
| `lightgbm_with_prices` | `_level_relative` | 133.839 | 129.608 | 0.039 | 0.116 |
| `lightgbm_with_prices` | `_normalised` | 133.839 | 112.394 | 3.4e-06 | 1.7e-05 |
| `mlp_with_prices` | `_level_relative` | 136.667 | 138.224 | 1.000 | 1.000 |
| `mlp_with_prices` | `_normalised` | 136.667 | 120.226 | 9e-05 | 0.00036 |

**Growth method by the rule** (lower MAE than the monthly refits and
`p_value_holm` below 0.05; the lower MAE if both pass):

| Family | `level_relative` passes | `normalised` passes | Used |
| --- | --- | --- | --- |
| LASSO | no | yes | `normalised` |
| LightGBM | no | yes | `normalised` |
| MLP | no | yes | `normalised` |

---

## 25 December 2026: setup of the runs with and without prices (before the run)

**Change:** the 12 experiments of the model comparison are replaced by six: the
final model of each family with published prices
(`<family>_with_prices_normalised`) and the same model without prices
(`<family>_without_prices_normalised`).

- The models without prices leave out every input derived from prices, also
  those of past days: `price_level`, `price_order` and `recent_prices`, and for
  LASSO the product of the price and the forecast heating degrees. They keep
  `time_of_day`, `past_load`, `temperature` and `day_type`, and the same growth
  method. No selection or growth test is repeated without prices, so that the
  two models differ only in the price information.
- Six tests, corrected with Holm's method within each group: the final models
  against the price-rank benchmark (`benchmark`, 3) and published prices against
  no prices (`price_information`, 3).
- The other three tests of `price_information`, a price forecast against no
  prices, wait until its source is agreed with the supervisor. The correction
  is then calculated again over all six, and those values are reported.
- `<family>_with_prices_normalised` has the same setup as in run
  `20261224T214954Z`, so its forecasts should be identical.

---

## 25 December 2026: runs with and without prices

**Run:** clean run `20261225T064037Z` (commit `4729169`, 8 minutes): six
experiments and the four benchmarks, October 2025 to November 2026, scored on
the same 40 758 quarters. The forecasts of `<family>_with_prices_normalised`
equal those in run `20261224T214954Z` (largest difference 0.0 MW). A first
attempt on the same commit was stopped before it saved any results, because the
computer went to sleep and then ran low on memory.

**Errors** over all validation months (MW, row `all` of
`figures/20261225T064037Z/monthly_errors.csv`; the mean error is forecast minus
actual):

| Model | MAE | Mean error |
| --- | --- | --- |
| `lasso_with_prices_normalised` | 116.294 | −13.558 |
| `lasso_without_prices_normalised` | 194.492 | 14.172 |
| `lightgbm_with_prices_normalised` | 112.389 | −9.670 |
| `lightgbm_without_prices_normalised` | 206.598 | 15.478 |
| `mean_last_7_complete_days` | 220.799 | −2.743 |
| `mlp_with_prices_normalised` | 120.217 | −15.728 |
| `mlp_without_prices_normalised` | 235.899 | 10.012 |
| `price_rank_benchmark` | 213.737 | −2.520 |
| `same_time_last_week` | 258.572 | −3.044 |
| `same_time_latest_complete_day` | 245.589 | −1.040 |

**Tests** (Giacomini-White on the daily MAE of 425 market days,
`figures/20261225T064037Z/model_tests.csv`; a small p-value means B is more
accurate than A; Holm's correction over the three tests of each group):

| Group | Model A | Model B | Daily MAE, A | Daily MAE, B | `p_value` | `p_value_holm` |
| --- | --- | --- | --- | --- | --- | --- |
| `benchmark` | `price_rank_benchmark` | `lasso_with_prices_normalised` | 213.695 | 116.293 | 2.3e-16 | 6.8e-16 |
| `benchmark` | `price_rank_benchmark` | `lightgbm_with_prices_normalised` | 213.695 | 112.394 | 9.3e-16 | 1.9e-15 |
| `benchmark` | `price_rank_benchmark` | `mlp_with_prices_normalised` | 213.695 | 120.226 | 8.2e-15 | 8.2e-15 |
| `price_information` | `lasso_without_prices_normalised` | `lasso_with_prices_normalised` | 194.445 | 116.293 | 6.2e-17 | 1.2e-16 |
| `price_information` | `lightgbm_without_prices_normalised` | `lightgbm_with_prices_normalised` | 206.538 | 112.394 | 2.0e-15 | 2.0e-15 |
| `price_information` | `mlp_without_prices_normalised` | `mlp_with_prices_normalised` | 235.844 | 120.226 | 7.3e-19 | 2.2e-18 |
