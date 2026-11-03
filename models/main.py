"""Prepare twelve-month histories, call model interfaces, and evaluate forecasts."""
import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import psutil
import pyarrow as pa
import pyarrow.dataset as ds
import sklearn
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             mean_absolute_error, mean_squared_error, precision_score,
                             recall_score, roc_auc_score)

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.complaint_model import ComplaintForecaster
from models.rodent_model import RatActivityForecaster
from models.visualize import collect_loss_history, plot_evaluation, plot_loss_curves

LOGGER = logging.getLogger(__name__)
DEFAULT_FINAL = Path(__file__).resolve().parents[2] / "data" / "data" / "final"
COMPLAINT_FEATURES = ("month_of_year", "sr_count", "sr_core_count", "sr_noncore_count")
RODENT_FEATURES = ("rod_initial_count", "rod_initial_active_count", "rod_compliance_count",
                   "rod_compliance_active_count", "rod_treatment_count", "rod_other_count",
                   "rod_nearest_lot_count", "month_of_year", "sr_core_count", "sr_rodent_count")
DEFAULT_STATIC = ("pluto_unitsres", "pluto_unitstotal", "pluto_bldgarea", "pluto_builtfar",
                  "pluto_numfloors", "pluto_yearbuilt", "pluto_latitude", "pluto_longitude")


def prepare_data(
    final_dir: Path, static_features: tuple[str, ...],
    window: tuple[date, date, date], task: str, *, training: bool = False, max_lots: int | None = None,
) -> tuple[pd.DataFrame, NDArray]:
    """Return one task's X (n,12*q+s) and y (n,3), with a three-month sample stride."""
    if int(pa.__version__.split(".")[0]) < 21:
        raise RuntimeError("PyArrow >=21 is required for these Parquet files; use the ai4c-model environment.")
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
    pluto = pd.read_parquet(final_dir / "pluto.parquet", columns=["bbl", *static_features])
    if pluto.bbl.isna().any() or pluto.bbl.duplicated().any():
        raise ValueError("PLUTO must contain unique, non-null BBLs.")
    pluto["bbl"] = pluto.bbl.astype(str)
    pluto = pluto.sort_values("bbl")
    if max_lots is not None:
        if max_lots < 1:
            raise ValueError("max_lots must be positive, or None for all lots.")
        pluto = pluto.sample(n=min(max_lots, len(pluto)), random_state=42).sort_values("bbl")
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
        frame = dataset.to_table(columns=["bbl", "month", *dynamic_features, *labels, *flags],
            filter=condition & ds.field("bbl").isin(lots.bbl.tolist())).to_pandas(date_as_object=False)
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
                              "Use a shorter range or max_lots; no silent sampling.")
        grouped = frame.groupby("bbl", sort=False)[list(dynamic_features)]
        blocks = [grouped.shift(lag).loc[keep].rename(
            columns={name: f"{name}_lag_{lag}m" for name in dynamic_features}) for lag in range(11, -1, -1)]
        X = pd.concat([*blocks, samples[list(static_features)]], axis=1).astype("float32")
        X.index = pd.MultiIndex.from_frame(samples[["bbl", "month"]])
        feature_batches.append(X)
        target_batches.append(y)
        LOGGER.debug("Prepared BBL batch %s/%s", min(offset + 5000, len(pluto)), len(pluto))
    if not feature_batches:
        raise ValueError(f"No eligible {task} samples with twelve consecutive monthly rows.")
    X, y = pd.concat(feature_batches), np.vstack(target_batches)
    LOGGER.info("Prepared %s: %s samples, %s features, observed labels %s", task, len(X), X.shape[1],
                np.isfinite(y).sum(axis=0).tolist())
    return X, y


def train_models(
    final_dir: Path, static_features: tuple[str, ...], window: tuple[date, date, date],
    complaint_estimator: BaseEstimator | None = None, rodent_estimator: BaseEstimator | None = None,
    *, max_lots: int | None = None, validation_month: date | None = None,
) -> tuple[tuple[ComplaintForecaster, RatActivityForecaster], dict]:
    """Fit each task once with observed targets and an optional later validation origin."""
    models = (ComplaintForecaster(complaint_estimator), RatActivityForecaster(rodent_estimator))
    info = {"training_rows": {}, "training_labels": {}, "feature_columns": {},
            "boosting_iterations": {}, "loss_history": [], "loss_validation_labels": {},
            "validation_used_for_fit": {}, "estimator_settings": {}}
    validation_month = pd.Timestamp(validation_month) if validation_month is not None else None
    if validation_month is not None and (validation_month.day != 1 or validation_month < pd.Timestamp(window[2])):
        raise ValueError("Use a first-of-month validation date on or after label_cutoff.")
    for task, model in zip(("complaint", "rodent"), models):
        validation = {}
        if validation_month is not None:
            validation_window = (validation_month, validation_month, validation_month + pd.DateOffset(months=3))
            validation["X_val"], validation["y_val"] = prepare_data(
                final_dir, static_features, validation_window, task, max_lots=max_lots)
            info["loss_validation_labels"][task] = np.isfinite(validation["y_val"]).sum(axis=0).tolist()
        X, y = prepare_data(final_dir, static_features, window, task, training=True, max_lots=max_lots)
        info["training_rows"][task] = len(X)
        info["training_labels"][task] = np.isfinite(y).sum(axis=0).tolist()
        info["feature_columns"][task] = X.columns.tolist()
        try:
            model.fit(X, y, **validation)
        except NotImplementedError as exc:
            raise NotImplementedError(f"{type(model).__name__}.fit is not implemented; "
                                      "implement the model before running real evaluation.") from exc
        estimator = getattr(model, "model_", None)
        info["estimator_settings"][task] = repr(estimator)
        iterations = getattr(estimator, "n_iter_", None)
        info["boosting_iterations"][task] = int(iterations) if iterations is not None else None
        info["validation_used_for_fit"][task] = bool(getattr(model, "validation_used_", False))
        info["loss_history"].extend(collect_loss_history(model, X, y, task, "train").to_dict("records"))
        del X, y
        if validation:
            info["loss_history"].extend(collect_loss_history(
                model, validation["X_val"], validation["y_val"], task, "validation").to_dict("records"))
            validation.clear()
        LOGGER.info("%s: fitted %s boosting iterations", task, info["boosting_iterations"][task])
    return models, info


def predict_models(
    models: tuple[ComplaintForecaster, RatActivityForecaster], final_dir: Path,
    static_features: tuple[str, ...], predict_month: date, *, max_lots: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare each task separately; return predictions (n,8) and evaluation rows (n,14)."""
    month = pd.Timestamp(predict_month)
    window = (month, month, month + pd.DateOffset(months=3))
    parts = []
    for task, model in zip(("complaint", "rodent"), models):
        X, y = prepare_data(final_dir, static_features, window, task, max_lots=max_lots)
        if task == "complaint":
            values = np.asarray(model.predict(X), dtype=float)
            if values.shape != (len(X), 3) or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("Complaint predict must return finite non-negative counts shaped (n,3).")
            family, prefix = "sr_core_count", "sr_core_count"
        else:
            probabilities = [np.asarray(proba, dtype=float) for proba in model.predict_proba(X)]
            if len(probabilities) != 3:
                raise ValueError("Rat predict_proba must return three (n,2) arrays, ordered [0,1].")
            for proba in probabilities:
                if (proba.shape != (len(X), 2) or not np.isfinite(proba).all()
                        or (proba < 0).any() or (proba > 1).any() or not np.allclose(proba.sum(axis=1), 1)):
                    raise ValueError("Rat probabilities must be finite (n,2) arrays summing to one per row.")
            values = np.column_stack([proba[:, 1] for proba in probabilities])
            family, prefix = "rat_active", "rat_active_probability"
        part = pd.DataFrame(index=X.index)
        for j, h in enumerate((1, 2, 3)):
            part[f"pred_{prefix}_next_{h}m"] = values[:, j]
            part[f"y_{family}_next_{h}m"] = y[:, j]
        parts.append(part)
        del X, y
    if not parts[0].index.equals(parts[1].index):
        raise ValueError("Prediction tasks must have identical sample keys and row order.")
    evaluation = pd.concat(parts, axis=1).reset_index()
    prediction_columns = ["bbl", "month"] + [name for name in evaluation if name.startswith("pred_")]
    return evaluation[prediction_columns].copy(), evaluation


def main(
    final_dir: Path, static_features: tuple[str, ...],
    train_window: tuple[date, date, date], predict_month: date,
    complaint_estimator: BaseEstimator | None = None, rodent_estimator: BaseEstimator | None = None,
    *, output_dir: Path | None = None, max_lots: int | None = None, run_label: str = "Project models",
    validation_month: date | None = None,
) -> pd.DataFrame:
    """Train each task separately, predict three months per call, evaluate, and save plots."""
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
    models, training = train_models(final_dir, static_features, train_window,
        complaint_estimator, rodent_estimator, max_lots=max_lots, validation_month=validation_month)
    model_files = {"complaint": "complaint_model.joblib", "rodent": "rodent_model.joblib"}
    versions = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}
    for (task, filename), model in zip(model_files.items(), models):
        model.feature_names_in_ = np.asarray(training["feature_columns"][task], dtype=object)
        model.n_features_in_ = len(model.feature_names_in_)
        model.training_window_ = tuple(str(value.date()) for value in (start, end, cutoff))
        model.library_versions_ = versions.copy()
        joblib.dump(model, output_dir / filename, compress=3)
        LOGGER.info("Saved fitted %s model to %s", task, output_dir / filename)
    loss_history = pd.DataFrame(training.pop("loss_history"))
    evaluation_cutoff = predict_month + pd.DateOffset(months=3)
    predictions, evaluation = predict_models(models, final_dir, static_features, predict_month, max_lots=max_lots)
    rows = []
    for h in (1, 2, 3):
        for task, prefix in (("complaint", "sr_core_count"), ("rodent", "rat_active_probability")):
            family = "sr_core_count" if task == "complaint" else "rat_active"
            truth = evaluation[f"y_{family}_next_{h}m"].to_numpy()
            pred = predictions[f"pred_{prefix}_next_{h}m"].to_numpy()
            valid = np.isfinite(truth)
            observed, forecast = truth[valid], pred[valid]
            row = {"task": task, "horizon": h, "n_rows": int(valid.sum()),
                   "coverage": float(valid.mean()), "run_label": run_label, "reason": ""}
            if not valid.any():
                row["reason"] = "No observed labels"
            elif task == "complaint":
                row.update(mae=mean_absolute_error(observed, forecast),
                           rmse=float(np.sqrt(mean_squared_error(observed, forecast))))
            else:
                threshold = float(getattr(models[1], "threshold_", .5))
                decisions = forecast >= threshold
                row.update(n_positive=int(observed.sum()), brier=brier_score_loss(observed, forecast),
                           log_loss=log_loss(observed, np.column_stack([1 - forecast, forecast]), labels=[0, 1]),
                           threshold=threshold, precision=precision_score(observed, decisions, zero_division=0),
                           recall=recall_score(observed, decisions, zero_division=0),
                           f1=f1_score(observed, decisions, zero_division=0))
                if len(np.unique(observed)) == 2:
                    row.update(roc_auc=roc_auc_score(observed, forecast),
                               average_precision=average_precision_score(observed, forecast))
                else:
                    row.update(roc_auc=np.nan, average_precision=np.nan, reason="Only one observed class")
            rows.append(row)
    metrics = pd.DataFrame(rows).reindex(columns=["task", "horizon", "n_rows", "coverage", "mae", "rmse",
        "n_positive", "brier", "log_loss", "roc_auc", "average_precision", "threshold", "precision",
        "recall", "f1", "reason", "run_label"])
    predictions.to_parquet(output_dir / "predictions.parquet", index=False)
    evaluation.to_parquet(output_dir / "evaluation.parquet", index=False)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    loss_history.to_csv(output_dir / "loss_history.csv", index=False)
    metadata = {"run_label": run_label, "final_dir": str(final_dir.resolve()), "max_lots": max_lots,
                "sampling_seed": 42, "train_window": [str(value.date()) for value in (start, end, cutoff)],
                "predict_month": str(predict_month.date()), "evaluation_cutoff": str(evaluation_cutoff.date()),
                "loss_validation_month": str(validation_month.date()) if validation_month is not None else None,
                **training, "stride_months": 3, "prediction_rows": len(predictions),
                "dynamic_features": {"complaint": COMPLAINT_FEATURES, "rodent": RODENT_FEATURES},
                "static_features": static_features,
                "rodent_threshold": float(getattr(models[1], "threshold_", .5)),
                "model_files": model_files, "library_versions": versions,
                "model_classes": [type(model).__name__ for model in models]}
    (output_dir / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    plot_evaluation(evaluation, metrics, output_dir, title=run_label)
    plot_loss_curves(loss_history, output_dir, title=run_label)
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
                        help="Time-validation origin for early stopping and rat threshold selection; defaults to predict-month minus three if on or after label-cutoff")
    parser.add_argument("--max-lots", type=int, help="Fixed random BBL cohort, seed 42; omit for all BBLs")
    parser.add_argument("--static-features", nargs="*", default=DEFAULT_STATIC)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main(args.final_dir, tuple(args.static_features), (args.train_start, args.train_end, args.label_cutoff),
         args.predict_month, output_dir=args.output_dir, max_lots=args.max_lots,
         validation_month=args.validation_month)
