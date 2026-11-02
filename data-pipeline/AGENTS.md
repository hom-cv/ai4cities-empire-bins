# Data Pipeline Guide

This pipeline downloads NYC PLUTO, 311, and rodent data, cleans and matches
events to BBLs, then creates a monthly modeling panel.

## Flow

```text
extract.py   -> data/extract/     Raw API downloads
transform.py -> data/transform/   Clean event and combined tables
build.py     -> data/build/       Filtered events and monthly model panel
```

## Code structure

```text
app/
├── constants/      Dataset definitions
├── core/           Settings
├── schemas/        API validation models
├── services/       Socrata client
├── extractors/     Source downloads
├── transformers/   Cleaning and BBL matching
└── builders/       Monthly-panel creation
```

Keep the code simple and stage-specific. Put environment settings in
`app/core/settings.py` and dataset definitions in `app/constants/`.

## Commands

Run from `data-pipeline/`:

```bash
pipenv sync
pipenv run python extract.py all
pipenv run python transform.py
pipenv run python build.py --start-month 2020-01 --end-month 2026-09
```

Use `SOCRATA_APP_TOKEN` when available. Extraction uses live data, so row counts
can change.

## Checks

```bash
pipenv verify
pipenv run python -m unittest discover -s tests -v
pipenv run python -m compileall -q extract.py transform.py build.py app
git diff --check
```

Keep generated data local. Do not delete it, commit it, or perform Git history
operations unless requested. Preserve unrelated changes.
