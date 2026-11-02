# Data Pipeline

Downloads NYC Open Data, cleans and joins it by BBL, then creates a monthly
modeling panel.

## Run

Run commands from this directory:

```bash
pipenv sync
pipenv run python extract.py all
pipenv run python transform.py
pipenv run python build.py --start-month 2020-01 --end-month 2026-09
```

Set `SOCRATA_APP_TOKEN` before extraction to reduce API throttling.

## Structure

```text
extract.py                 Extraction CLI
transform.py               Cleaning and joining CLI
build.py                   Monthly-panel CLI

app/
├── constants/             Dataset definitions
├── core/                  Environment-aware settings
├── schemas/               Dataset validation models
├── services/              Socrata API client
├── extractors/            PLUTO, 311, and rodent extraction
├── transformers/          Cleaning, BBL matching, and joining
└── builders/              Event filtering and monthly-panel creation

tests/                     Build tests
```

Generated data stays local and is organized by pipeline stage:

```text
data/
├── extract/               Raw Parquet downloads
├── transform/             Clean event tables and combined table
└── build/                 Filtered tables, build log, and monthly panel
```

The main model-ready output is `data/build/monthly_panel/`, with one Parquet
file per year.
