"""Prepare twelve-month histories, call model interfaces, and evaluate forecasts."""
import argparse
import json
import logging
import sys
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import psutil
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import sklearn
import lightgbm
from numpy.typing import NDArray
from sklearn.base import BaseEstimator

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import tonnage_model
from models.complaint_model import ComplaintForecaster
from models.rodent_model import RatActivityForecaster
from models.split_training import train_split_task
from models.validation import BINARY_METRICS, binary_metrics, positive_probabilities, validate_boroughs
from models.visualize import collect_loss_history, plot_evaluation, plot_grouped_evaluation, plot_loss_curves

LOGGER = logging.getLogger(__name__)
DEFAULT_FINAL = Path(__file__).resolve().parents[2] / "data" / "data" / "final"
COMPLAINT_FEATURES = ("month_of_year", "sr_count", "sr_core_count", "sr_noncore_count")
RODENT_FEATURES = ("rod_initial_count", "rod_initial_active_count", "rod_compliance_count",
                   "rod_compliance_active_count", "rod_treatment_count", "rod_other_count",
                   "rod_nearest_lot_count", "month_of_year", "sr_core_count", "sr_rodent_count")
DEFAULT_STATIC = ("pluto_unitsres", "pluto_unitstotal", "pluto_bldgarea", "pluto_builtfar",
                  "pluto_numfloors", "pluto_yearbuilt", "pluto_latitude", "pluto_longitude")


def _select_lots(pluto, max_lots):
    if pluto.bbl.isna().any() or pluto.bbl.duplicated().any():
        raise ValueError("PLUTO must contain unique, non-null BBLs.")
    pluto["bbl"] = pluto.bbl.astype(str)
    pluto = pluto.sort_values("bbl")
    if max_lots is not None:
        if max_lots < 1:
            raise ValueError("max_lots must be positive, or None for all lots.")
        pluto = pluto.sample(n=min(max_lots, len(pluto)), random_state=42).sort_values("bbl")
    return pluto


def lot_splits(final_dir, max_lots, num_splits):
    if isinstance(num_splits, bool) or not isinstance(num_splits, (int, np.integer)) or num_splits < 1:
        raise ValueError("num_splits must be a positive integer.")
    if num_splits == 1:
        return [None]  # prepare_data selects the existing full cohort.
    lots = _select_lots(pd.read_parquet(Path(final_dir) / "pluto.parquet", columns=["bbl"]), max_lots)
    if num_splits > len(lots):
        raise ValueError("num_splits exceeds the number of selected BBLs.")
    boroughs = lots.bbl.str[0]
    if not boroughs.isin(list("12345")).all():
        raise ValueError("Borough validation requires BBLs starting with a borough digit from 1 to 5.")
    rng = np.random.default_rng(42)
    ordered = np.concatenate([rng.permutation(group.bbl.to_numpy()) for _, group in lots.groupby(boroughs)])
    return [np.sort(ordered[i::num_splits]) for i in range(num_splits)]


def prepare_data(
    final_dir: Path, static_features: tuple[str, ...],
    window: tuple[date, date, date], task: str, *, training: bool = False, max_lots: int | None = None,
    lot_ids=None,
) -> tuple[pd.DataFrame, NDArray]:
    """Return one task's X (n,12*q+s) and y (n,3), with a three-month sample stride."""
    if int(pa.__version__.split(".")[0]) < 21:
        raise RuntimeError("PyArrow >=21 is required for these Parquet files; run pipenv sync.")
    start, end, cutoff = map(pd.Timestamp, window)
    if start > end or any(value.day != 1 for value in (start, end, cutoff)):
        raise ValueError("Use first-of-month dates with start <= end.")
    if task not in {"complaint", "rodent"}:
        raise ValueError("task must be complaint or rodent.")
    dynamic_features = COMPLAINT_FEATURES if task == "complaint" else RODENT_FEATURES
    features = dynamic_features + static_features
    if len(features) != len(set(features)) or any(
            name in {"bbl", "month"} or name.startswith("y_") or "_label_observed_" in name
            for name in features):
        raise ValueError("Features must be unique and exclude keys, labels and label flags.")
    final_dir = Path(final_dir)
    if lot_ids is not None and max_lots is not None:
        raise ValueError("Select max_lots before passing explicit lot_ids.")
    filters = [("bbl", "in", lot_ids)] if lot_ids is not None else None
    pluto = _select_lots(pd.read_parquet(final_dir / "pluto.parquet", columns=["bbl", *static_features],
                                        filters=filters), max_lots)
    origins = pd.date_range(start, end, freq="3MS")
    width = 12 * len(dynamic_features) + len(static_features)
    available_memory = psutil.virtual_memory().available
    dataset = ds.dataset(final_dir / "monthly_panel", format="parquet")
    condition = ((ds.field("month") >= (start - pd.DateOffset(months=11)).date())
                 & (ds.field("month") <= end.date()))
    family, flag = ("sr_core_count", "sr") if task == "complaint" else ("rat_active", "rat")
    labels = [f"y_{family}_next_{h}m" for h in (1, 2, 3)]
    flags = [f"{flag}_label_observed_{h}m" for h in (1, 2, 3)]
    feature_batches, target_batches, prepared_rows = [], [], 0
    for offset in range(0, len(pluto), 5000):
        lots = pluto.iloc[offset:offset + 5000]
        bbl = ds.field("bbl")
        batch_filter = condition & bbl.isin(lots.bbl.tolist())
        scan_options = {}
        if lot_ids is not None:
            batch_filter &= (bbl >= lots.bbl.iloc[0]) & (bbl <= lots.bbl.iloc[-1])
            scan_options = dict(batch_readahead=1, fragment_readahead=1)
        frame = dataset.to_table(columns=["bbl", "month", *dynamic_features, *labels, *flags],
            filter=batch_filter, **scan_options).to_pandas(date_as_object=False)
        if frame.duplicated(["bbl", "month"]).any():
            raise ValueError("The panel contains duplicate BBL-month rows.")
        frame = frame.merge(lots, on="bbl", how="left", validate="many_to_one").sort_values(["bbl", "month"])
        frame[list(dynamic_features)] = frame[list(dynamic_features)].astype("float32")
        if task == "rodent":
            for kind in ("initial", "compliance"):
                # No inspection means an unknown result, not a negative inspection.
                frame.loc[~frame[f"rod_{kind}_count"].gt(0), f"rod_{kind}_active_count"] = np.nan
        calendar = frame.month.dt.year * 12 + frame.month.dt.month
        complete = calendar - calendar.groupby(frame.bbl, sort=False).shift(11) == 11
        keep = complete & frame.month.isin(origins)
        samples = frame.loc[keep]
        y = samples[labels].to_numpy(dtype=float, na_value=np.nan, copy=True)
        for j, h in enumerate((1, 2, 3)):
            observed = samples[flags[j]].fillna(False).to_numpy(dtype=bool, copy=True)
            observed &= (samples.month + pd.DateOffset(months=h) <= cutoff).to_numpy()
            y[~observed, j] = np.nan
        if task == "complaint":
            y = np.where(np.isfinite(y), y > 0, np.nan)
        if training:
            observed = np.isfinite(y).any(axis=1)
            keep.loc[samples.index] = observed
            samples, y = samples.loc[observed], y[observed]
        if samples.empty:
            continue
        prepared_rows += len(samples)
        estimated = prepared_rows * (width * 4 + 80) * 2
        if estimated > available_memory * .7:
            raise MemoryError(f"Estimated {task} feature memory {estimated / 2**30:.1f} GiB. "
                              "Increase num_splits, shorten the training window, or reduce max_lots.")
        grouped = frame.groupby("bbl", sort=False)[list(dynamic_features)]
        blocks = [grouped.shift(lag).loc[keep].rename(
            columns={name: f"{name}_lag_{lag}m" for name in dynamic_features}) for lag in range(11, -1, -1)]
        X = pd.concat([*blocks, samples[list(static_features)]], axis=1).astype("float32")
        X.index = pd.MultiIndex.from_frame(samples[["bbl", "month"]])
        feature_batches.append(X)
        target_batches.append(y)
        LOGGER.debug("Prepared BBL batch %s/%s", min(offset + 5000, len(pluto)), len(pluto))
    if not feature_batches:
        if lot_ids is not None:
            columns = [f"{name}_lag_{lag}m" for lag in range(11, -1, -1) for name in dynamic_features]
            index = pd.MultiIndex.from_arrays([[], []], names=["bbl", "month"])
            return pd.DataFrame(index=index, columns=columns + list(static_features), dtype="float32"), np.empty((0, 3))
        raise ValueError(f"No eligible {task} samples with twelve consecutive monthly rows.")
    X, y = pd.concat(feature_batches), np.vstack(target_batches)
    LOGGER.info("Prepared %s: %s samples, %s features, observed labels %s", task, len(X), X.shape[1],
                np.isfinite(y).sum(axis=0).tolist())
    return X, y


def train_models(
    final_dir: Path, static_features: tuple[str, ...], window: tuple[date, date, date],
    complaint_estimator: BaseEstimator | None = None, rodent_estimator: BaseEstimator | None = None,
    *, max_lots: int | None = None, validation_month: date | None = None, num_splits: int = 1,
    predict_month: date | None = None,
) -> tuple[tuple[ComplaintForecaster, RatActivityForecaster], dict]:
    """Validate each task by borough, then fit its citywide model with optional time validation."""
    models = (ComplaintForecaster(complaint_estimator), RatActivityForecaster(rodent_estimator))
    splits = lot_splits(final_dir, max_lots, num_splits)
    info = {"num_splits": int(num_splits), "training_splits": {}, "training_rows": {},
            "training_labels": {}, "feature_columns": {},
            "boosting_iterations": {}, "loss_history": [], "loss_validation_labels": {},
            "validation_used_for_fit": {}, "estimator_settings": {}, "borough_cv_metrics": [],
            "borough_cv_pooled_metrics": []}
    validation_month = pd.Timestamp(validation_month) if validation_month is not None else None
    if validation_month is not None and (validation_month.day != 1 or validation_month < pd.Timestamp(window[2])):
        raise ValueError("Use a first-of-month validation date on or after label_cutoff.")
    earliest_test = max(map(pd.Timestamp, window[1:]))
    if validation_month is not None:
        earliest_test = max(earliest_test, validation_month + pd.DateOffset(months=3))
    test_month = pd.Timestamp(predict_month) if predict_month is not None else earliest_test
    if test_month.day != 1 or test_month < earliest_test:
        raise ValueError("The backtest origin must follow all training and validation labels.")
    test_window = (test_month, test_month, test_month + pd.DateOffset(months=3))
    if num_splits > 1:
        info["split_initialization"] = {}
    for task, model in zip(("complaint", "rodent"), models):
        load_train = partial(prepare_data, final_dir, static_features, window, task, training=True)
        load_test = partial(prepare_data, final_dir, static_features, test_window, task)
        load_validation = None
        if validation_month is not None:
            validation_window = (validation_month, validation_month, validation_month + pd.DateOffset(months=3))
            load_validation = partial(prepare_data, final_dir, static_features, validation_window, task)
        if num_splits > 1:
            train_split_task(model, task, splits, load_train, load_validation, load_test, info)
        else:
            X, y = load_train(max_lots=max_lots)
            validation = {}
            if load_validation:
                validation["X_val"], validation["y_val"] = load_validation(max_lots=max_lots)
                info["loss_validation_labels"][task] = np.isfinite(validation["y_val"]).sum(axis=0).tolist()
            folds, pooled = validate_boroughs(model, X, y, task, validation, load_test(max_lots=max_lots))
            info["borough_cv_metrics"].extend(folds)
            info["borough_cv_pooled_metrics"].extend(pooled)
            info["training_rows"][task] = len(X)
            info["training_labels"][task] = np.isfinite(y).sum(axis=0).tolist()
            info["training_splits"][task] = [dict(rows=len(X), labels=info["training_labels"][task])]
            info["feature_columns"][task] = X.columns.tolist()
            try:
                model.fit(X, y, **validation)
            except NotImplementedError as exc:
                raise NotImplementedError(f"{type(model).__name__}.fit is not implemented; "
                                          "implement the model before running real evaluation.") from exc
            info["loss_history"].extend(collect_loss_history(model, X, y, task, "train").to_dict("records"))
            del X, y
            if validation:
                info["loss_history"].extend(collect_loss_history(
                    model, validation["X_val"], validation["y_val"], task, "validation").to_dict("records"))
                validation.clear()
        estimator = getattr(model, "model_", None)
        info["estimator_settings"][task] = repr(estimator)
        iterations = getattr(estimator, "best_iteration_", 0) or getattr(estimator, "n_iter_", None)
        info["boosting_iterations"][task] = int(iterations) if iterations is not None else None
        info["validation_used_for_fit"][task] = bool(getattr(model, "validation_used_", False))
        LOGGER.info("%s: fitted %s boosting iterations", task, info["boosting_iterations"][task])
    return models, info


def predict_models(
    models: tuple[ComplaintForecaster, RatActivityForecaster], final_dir: Path,
    static_features: tuple[str, ...], predict_month: date, *, max_lots: int | None = None, num_splits: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare each task separately; return predictions (n,8) and evaluation rows (n,14)."""
    month = pd.Timestamp(predict_month)
    window = (month, month, month + pd.DateOffset(months=3))
    splits = lot_splits(final_dir, max_lots, num_splits)
    parts = []
    for task, model in zip(("complaint", "rodent"), models):
        batches = []
        family, prefix = ("sr_core_any", "sr_core_probability") if task == "complaint" else (
            "rat_active", "rat_active_probability")
        for lots in splits:
            cohort = dict(max_lots=max_lots) if lots is None else dict(lot_ids=lots)
            X, y = prepare_data(final_dir, static_features, window, task, **cohort)
            if len(X):
                values = positive_probabilities(model, X, task)
                part = pd.DataFrame(index=X.index)
                for j, h in enumerate((1, 2, 3)):
                    part[f"pred_{prefix}_next_{h}m"] = values[:, j]
                    part[f"y_{family}_next_{h}m"] = y[:, j]
                batches.append(part)
            del X, y
        if not batches:
            raise ValueError(f"No eligible {task} samples with twelve consecutive monthly rows.")
        parts.append(batches[0] if len(batches) == 1 else pd.concat(batches).sort_index())
    if not parts[0].index.equals(parts[1].index):
        raise ValueError("Prediction tasks must have identical sample keys and row order.")
    evaluation = pd.concat(parts, axis=1).reset_index()
    prediction_columns = ["bbl", "month"] + [name for name in evaluation if name.startswith("pred_")]
    return evaluation[prediction_columns].copy(), evaluation


def forecast_tonnage(tonnage_path: Path, final_dir: Path, output_dir: Path, predict_month) -> dict:
    """Run the tonnage model up to predict_month; return district columns and run details."""
    pluto_columns = set(pq.ParquetFile(Path(final_dir) / "pluto.parquet").schema_arrow.names)
    if "pluto_cd" not in pluto_columns:
        raise ValueError("pluto.parquet needs pluto_cd to attach district tonnage to lots.")
    horizons, last = tonnage_model.horizons_needed(tonnage_path, predict_month)
    LOGGER.info("Forecasting DSNY tonnage from %s, %d months ahead", last.date(), horizons)
    tonnage_dir = output_dir / "tonnage"
    tonnage_model.run(tonnage_path, tonnage_dir, horizons=horizons, end=pd.Timestamp(predict_month))
    columns = tonnage_model.district_columns(pd.read_csv(tonnage_dir / "forecasts.csv"), predict_month)
    return {"columns": columns, "source": str(Path(tonnage_path).resolve()), "output_dir": "tonnage",
            "data_through": str(last.date()), "tonnage_horizons": horizons,
            "unit": "community district total tons", "lot_columns": tonnage_model.LOT_COLUMNS,
            "districts": int(len(columns))}


def add_tonnage_columns(predictions: pd.DataFrame, final_dir: Path, columns: pd.DataFrame) -> pd.DataFrame:
    """Append each lot's district tonnage forecast (NaN where the district has none)."""
    lots = pd.read_parquet(Path(final_dir) / "pluto.parquet", columns=["bbl", "pluto_cd"])
    lots = pd.DataFrame({"bbl": lots.bbl.astype(str), "_cd": pd.to_numeric(lots.pluto_cd, errors="coerce")})
    merged = predictions.merge(lots, on="bbl", how="left", validate="many_to_one")
    merged = merged.merge(columns, left_on="_cd", right_index=True, how="left").drop(columns="_cd")
    if len(merged) != len(predictions) or not merged.bbl.equals(predictions.bbl):
        raise ValueError("Adding tonnage changed the prediction rows.")
    return merged


def main(
    final_dir: Path, static_features: tuple[str, ...],
    train_window: tuple[date, date, date], predict_month: date,
    complaint_estimator: BaseEstimator | None = None, rodent_estimator: BaseEstimator | None = None,
    *, output_dir: Path | None = None, max_lots: int | None = None, run_label: str = "Project models",
    validation_month: date | None = None, num_splits: int = 1, tonnage_path: Path | None = None,
) -> pd.DataFrame:
    """Train each task separately, predict three months per call, evaluate, and save plots.

    With tonnage_path (a clean DSNY tonnage table), the tonnage model also runs, first so
    that a tonnage problem stops the run before training, and predictions.parquet gains
    each lot's community-district tonnage forecast for the same three months.
    """
    final_dir = Path(final_dir)
    start, end, cutoff = map(pd.Timestamp, train_window)
    predict_month = pd.Timestamp(predict_month)
    if not start <= end <= predict_month or cutoff > predict_month:
        raise ValueError("Require train_start <= train_end <= predict_month and label_cutoff <= predict_month.")
    latest_validation = predict_month - pd.DateOffset(months=3)
    if validation_month is None:
        validation_month = latest_validation if latest_validation >= cutoff else None
    else:
        validation_month = pd.Timestamp(validation_month)
        if validation_month.day != 1 or not cutoff <= validation_month <= latest_validation:
            raise ValueError("Require label_cutoff <= validation_month <= predict_month minus three months.")
    output_dir = Path(output_dir) if output_dir is not None else final_dir.parent / "model-results"
    if output_dir.resolve() == final_dir.resolve() or final_dir.resolve() in output_dir.resolve().parents:
        raise ValueError("Use an output directory outside the final input dataset.")
    output_dir.mkdir(parents=True, exist_ok=True)
    tonnage = None
    if tonnage_path is not None:
        tonnage = forecast_tonnage(Path(tonnage_path), final_dir, output_dir, predict_month)
    models, training = train_models(final_dir, static_features, train_window,
        complaint_estimator, rodent_estimator, max_lots=max_lots, validation_month=validation_month,
        num_splits=num_splits, predict_month=predict_month)
    cv_filename = "borough_cv_metrics.csv"
    cv_columns = ["task", "borough_code", "borough", "horizon", "n_train_rows", "n_validation_rows", *BINARY_METRICS]
    pd.DataFrame(training.pop("borough_cv_metrics"), columns=cv_columns).to_csv(output_dir / cv_filename, index=False)
    pooled_filename = "borough_cv_pooled_metrics.csv"
    pd.DataFrame(training.pop("borough_cv_pooled_metrics"), columns=["task", "horizon", *BINARY_METRICS]).to_csv(
        output_dir / pooled_filename, index=False)
    model_files = {"complaint": "complaint_model.joblib", "rodent": "rodent_model.joblib"}
    versions = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__, "joblib": joblib.__version__}
    for (task, filename), model in zip(model_files.items(), models):
        model.feature_names_in_ = np.asarray(training["feature_columns"][task], dtype=object)
        model.n_features_in_ = len(model.feature_names_in_)
        model.training_window_ = tuple(str(value.date()) for value in (start, end, cutoff))
        model.library_versions_ = versions.copy()
        joblib.dump(model, output_dir / filename, compress=3)
        LOGGER.info("Saved fitted %s model to %s", task, output_dir / filename)
    loss_history = pd.DataFrame(training.pop("loss_history"))
    evaluation_cutoff = predict_month + pd.DateOffset(months=3)
    predictions, evaluation = predict_models(models, final_dir, static_features, predict_month,
                                            max_lots=max_lots, num_splits=num_splits)
    if tonnage is not None:
        predictions = add_tonnage_columns(predictions, final_dir, tonnage.pop("columns"))
        tonnage["unmatched_lots"] = int(predictions[tonnage_model.LOT_COLUMNS[0]].isna().sum())
    rows = []
    for h in (1, 2, 3):
        for task, model, family, prefix in (
                ("complaint", models[0], "sr_core_any", "sr_core_probability"),
                ("rodent", models[1], "rat_active", "rat_active_probability")):
            truth = evaluation[f"y_{family}_next_{h}m"].to_numpy()
            pred = predictions[f"pred_{prefix}_next_{h}m"].to_numpy()
            threshold = float(getattr(model, "threshold_", .5))
            rows.append(dict(task=task, horizon=h, run_label=run_label, **binary_metrics(truth, pred, threshold)))
    metrics = pd.DataFrame(rows, columns=["task", "horizon", *BINARY_METRICS, "run_label"])
    predictions.to_parquet(output_dir / "predictions.parquet", index=False)
    evaluation.to_parquet(output_dir / "evaluation.parquet", index=False)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    loss_history.to_csv(output_dir / "loss_history.csv", index=False)
    metadata = {"run_label": run_label, "final_dir": str(final_dir.resolve()), "max_lots": max_lots,
                "sampling_seed": 42, "train_window": [str(value.date()) for value in (start, end, cutoff)],
                "predict_month": str(predict_month.date()), "evaluation_cutoff": str(evaluation_cutoff.date()),
                "loss_validation_month": str(validation_month.date()) if validation_month is not None else None,
                "borough_cv": {"method": "leave_one_borough_out", "metrics_file": cv_filename,
                              "pooled_metrics_file": pooled_filename, "test_origin": str(predict_month.date()),
                              "threshold_selection": "maximum pooled F1 on training boroughs at validation origin"},
                **training, "stride_months": 3, "prediction_rows": len(predictions),
                "dynamic_features": {"complaint": COMPLAINT_FEATURES, "rodent": RODENT_FEATURES},
                "static_features": static_features,
                "complaint_threshold": float(getattr(models[0], "threshold_", .5)),
                "rodent_threshold": float(getattr(models[1], "threshold_", .5)),
                "model_files": model_files, "library_versions": versions,
                "model_classes": [type(model).__name__ for model in models], "tonnage": tonnage}
    (output_dir / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    plot_evaluation(evaluation, metrics, output_dir, title=run_label)
    plot_loss_curves(loss_history, output_dir, title=run_label)
    pluto = pd.read_parquet(final_dir / "pluto.parquet", columns=[
        "bbl", "pluto_latitude", "pluto_longitude", "pluto_unitsres"])
    plot_grouped_evaluation(evaluation, pluto, output_dir)
    LOGGER.info("Saved forecasts, metrics and plots to %s", output_dir)
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-dir", type=Path, default=DEFAULT_FINAL)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--train-start", type=date.fromisoformat, required=True)
    parser.add_argument("--train-end", type=date.fromisoformat, required=True)
    parser.add_argument("--label-cutoff", type=date.fromisoformat, required=True)
    parser.add_argument("--predict-month", type=date.fromisoformat, required=True)
    parser.add_argument("--validation-month", type=date.fromisoformat,
                        help="Time-validation origin for early stopping and both classification thresholds; defaults to predict-month minus three if on or after label-cutoff")
    parser.add_argument("--max-lots", type=int, help="Fixed random BBL cohort, seed 42; omit for all BBLs")
    parser.add_argument("--num-splits", type=int, default=1, help="Number of BBL shards for fixed-tree leaf updates")
    parser.add_argument("--static-features", nargs="*", default=DEFAULT_STATIC)
    parser.add_argument("--tonnage-path", type=Path,
                        help="Clean DSNY tonnage table (data-pipeline transform/tonnage.parquet); also runs the "
                             "tonnage model and adds district tonnage forecasts to predictions.parquet")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main(args.final_dir, tuple(args.static_features), (args.train_start, args.train_end, args.label_cutoff),
         args.predict_month, output_dir=args.output_dir, max_lots=args.max_lots,
         validation_month=args.validation_month, num_splits=args.num_splits, tonnage_path=args.tonnage_path)