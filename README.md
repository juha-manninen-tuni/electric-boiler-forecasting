# Forecasting the electricity consumption of electric boilers in Finland

Code for Master's thesis by Juha Manninen at Tampere University, "Forecasting the
aggregate electricity consumption of electric boilers in Finland" (working title). The
thesis forecasts the aggregate day-ahead electricity consumption of electric boilers in
Finland, measured by Fingrid (open data dataset 371), from public data.

## Setup

Requirements: [uv](https://docs.astral.sh/uv/). uv installs the Python version
pinned in `.python-version` (3.13) and the exact package versions in `uv.lock`.

```bash
uv sync --locked
cp .env.example .env      # then fill in the API keys
uv run python -m pre_commit install  # development only
```

API keys are needed only to download data:

- Fingrid open data: <https://data.fingrid.fi>
- ENTSO-E Transparency Platform: <https://transparency.entsoe.eu>

## Running

```bash
uv run python -m pytest   # tests (offline, no API keys needed)

# Download raw data (needs API keys in .env) to data/raw/, with a manifest
# in data/manifests/.
uv run python scripts/fetch_fingrid.py 371 2024-12-03 2026-12-07     # electric boilers
uv run python scripts/fetch_fingrid.py 246 2024-11-01 2026-12-07     # wind forecast
uv run python scripts/fetch_fingrid.py 75 2024-11-01 2026-12-07      # measured wind
uv run python scripts/fetch_entsoe_prices.py 2024-11-01 2026-12-07   # day-ahead prices
uv run python scripts/fetch_fmi_temperature.py 2024-11-01 2026-12-07  # temperatures

# Join all sources into one quarter-hourly table,
# data/interim/quarter_hourly.parquet.
uv run python scripts/build_quarter_hourly.py

# Rolling-origin validation of the development period; saves the predictions
# to results/<run_id>/.
uv run python scripts/run_experiments.py

# Thesis tables from the newest run (or give a run_id), to figures/<run_id>/.
uv run python scripts/generate_results.py

# Export a notebook with its outputs to HTML in results/notebooks/. Notebooks
# are stored in Git without outputs, so --execute runs it first; leave it out
# to export the outputs already saved in the notebook. nbconvert is not a
# project dependency: --with installs it for this command only.
uv run --with nbconvert python -m nbconvert --to html --execute notebooks/03_exploration.ipynb --output-dir results/notebooks

# Strip the outputs from all notebooks, in place. The pre-commit hook does this
# on every commit; if it strips anything, the commit stops, so `git add` the
# notebooks and commit again. To strip one notebook, give its path instead:
# uv run python -m nbstripout notebooks/03_exploration.ipynb
uv run python -m pre_commit run nbstripout --all-files

# Convert predictions.parquet to csv for easier exploration
uv run python -c "import pandas as pd;
pd.read_parquet('results/20261209T082557Z/predictions.parquet').to_csv('predictions.csv', index=False)"
```

## Repository structure

```
config/                 experiment configs (YAML)
data/raw/               downloaded data, never edited (not in Git)
data/interim/           quarter-hourly table, regenerated from raw data (not in Git)
data/manifests/         record of every data download (source, query, time, SHA-256)
notebooks/              exploration only; no thesis result depends on a notebook
results/<run_id>/       output of each experiment run (not in Git)
figures/                generated thesis figures and tables
scripts/                command-line entry points
src/boiler_forecast/    the package, one module per topic (sources, quarter-hourly table, features,
                        evaluation, plots)
tests/                  tests on small synthetic data
```

Raw data, processed data and results are not stored in Git. Raw data is
downloaded with the fetch scripts, and each download is recorded in
`data/manifests/`.
