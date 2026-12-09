"""Train backtest models, run citywide inference with tonnage, and export frontend snapshot.

Usage (from repository root, after data-pipeline extract/transform/build):
  python scripts/refresh_forecasts.py --max-lots 5000
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models import main as pipeline  # noqa: E402
from models import tonnage_model  # noqa: E402
from frontend.scripts.export_forecasts import export_forecasts  # noqa: E402

LOGGER = logging.getLogger(__name__)


def shift_months(d: date, delta: int) -> date:
    return (pd.Timestamp(d) + pd.DateOffset(months=delta)).date()


def default_last_complete_month(today: date | None = None) -> date:
    today = today or date.today()
    first_of_this_month = today.replace(day=1)
    return shift_months(first_of_this_month, -1)


def run_refresh(
    *,
    final_dir: Path,
    tonnage_path: Path,
    output_root: Path,
    boundaries_path: Path,
    frontend_output: Path,
    forecast_origin: date,
    train_start: date,
    max_lots: int | None,
    infer_splits: int,
) -> dict:
    # Backtest origin is 3 months before forecast_origin so all 3 outcome months are observed.
    backtest_origin = shift_months(forecast_origin, -3)
    validation_month = shift_months(backtest_origin, -3)
    label_cutoff = validation_month
    train_end = shift_months(label_cutoff, -3)

    backtest_dir = output_root / f"backtest-{backtest_origin:%Y-%m}"
    citywide_dir = output_root / f"citywide-{forecast_origin:%Y-%m}"
    citywide_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info(
        "Training & backtesting: train %s..%s (cutoff %s), val %s, backtest %s, max_lots=%s",
        train_start, train_end, label_cutoff, validation_month, backtest_origin, max_lots,
    )
    pipeline.main(
        final_dir,
        pipeline.DEFAULT_STATIC,
        (train_start, train_end, label_cutoff),
        backtest_origin,
        output_dir=backtest_dir,
        max_lots=max_lots,
        validation_month=validation_month,
        tonnage_path=tonnage_path,
    )

    backtest_run = json.loads((backtest_dir / "run.json").read_text(encoding="utf-8"))
    static_features = tuple(backtest_run["static_features"])

    LOGGER.info("Running citywide inference at origin %s (num_splits=%d)...", forecast_origin, infer_splits)
    models = (
        joblib.load(backtest_dir / "complaint_model.joblib"),
        joblib.load(backtest_dir / "rodent_model.joblib"),
    )
    predictions, _ = pipeline.predict_models(
        models,
        final_dir,
        static_features,
        forecast_origin,
        max_lots=None,
        num_splits=infer_splits,
    )

    LOGGER.info("Forecasting DSNY district tonnage from origin %s...", forecast_origin)
    tonnage_info = pipeline.forecast_tonnage(tonnage_path, final_dir, citywide_dir, forecast_origin)
    predictions = pipeline.add_tonnage_columns(predictions, final_dir, tonnage_info.pop("columns"))
    tonnage_info["unmatched_lots"] = int(predictions[tonnage_model.LOT_COLUMNS[0]].isna().sum())
    predictions.to_parquet(citywide_dir / "predictions.parquet", index=False)

    citywide_run = dict(backtest_run)
    citywide_run["predict_month"] = forecast_origin.isoformat()
    citywide_run["evaluation_cutoff"] = shift_months(forecast_origin, 3).isoformat()
    citywide_run["max_lots"] = None
    citywide_run["training_max_lots"] = max_lots
    citywide_run["prediction_rows"] = len(predictions)
    citywide_run["evaluation_source_run"] = str(backtest_dir)
    citywide_run["tonnage"] = tonnage_info
    (citywide_dir / "run.json").write_text(json.dumps(citywide_run, indent=2), encoding="utf-8")

    LOGGER.info("Exporting frontend snapshot to %s...", frontend_output)
    meta = export_forecasts(
        citywide_dir / "predictions.parquet",
        final_dir,
        citywide_dir / "run.json",
        boundaries_path,
        frontend_output,
    )
    LOGGER.info(
        "Done: %s mapped lots, forecast origin %s (evaluation origin %s)",
        f"{meta['mapped_rows']:,}", meta["predict_month"], meta["evaluation_origin"],
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-dir", type=Path, default=Path("data-pipeline/data/build"))
    parser.add_argument("--tonnage-path", type=Path, default=Path("data-pipeline/data/transform/tonnage.parquet"))
    parser.add_argument("--output-root", type=Path, default=Path("models/output/scheduled"))
    parser.add_argument("--boundaries", type=Path, default=Path("frontend/public/data/areas.geojson"))
    parser.add_argument("--frontend-output", type=Path, default=Path("frontend/public/data/forecast.json.gz"))
    parser.add_argument(
        "--forecast-origin",
        type=date.fromisoformat,
        default=default_last_complete_month(),
        help="First-of-month origin for citywide forward forecasts (defaults to last complete month).",
    )
    parser.add_argument("--train-start", type=date.fromisoformat, default=date(2022, 12, 1))
    parser.add_argument(
        "--max-lots",
        type=int,
        default=5000,
        help="Training cohort size (pass 0 for all lots). Citywide inference always scores all lots.",
    )
    parser.add_argument("--infer-splits", type=int, default=8, help="Shard count for low-memory citywide inference.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    max_lots = None if args.max_lots <= 0 else args.max_lots
    run_refresh(
        final_dir=args.final_dir,
        tonnage_path=args.tonnage_path,
        output_root=args.output_root,
        boundaries_path=args.boundaries,
        frontend_output=args.frontend_output,
        forecast_origin=args.forecast_origin,
        train_start=args.train_start,
        max_lots=max_lots,
        infer_splits=args.infer_splits,
    )


if __name__ == "__main__":
    main()
