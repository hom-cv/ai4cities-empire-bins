"""Save evaluation figures without opening desktop windows."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.calibration import calibration_curve
from sklearn.metrics import log_loss, precision_recall_curve, roc_curve


def collect_loss_history(model, X: pd.DataFrame, y: np.ndarray, task: str, split: str) -> pd.DataFrame:
    """Evaluate fitted boosting stages on observed targets, one horizon at a time."""
    estimator = getattr(model, "model_", None)
    method, loss_name = "staged_predict_proba", "log_loss"
    n_labels = int(np.isfinite(y).sum())
    # Native early-stopping scores cover only the initial fit for a sharded model.
    if task == "complaint" and getattr(estimator, "num_splits_", 1) == 1:
        native = getattr(estimator, "evals_result_", {}).get(split, {}).get("binary_logloss")
        if (native is None and getattr(model, "validation_used_", False)
                and getattr(estimator, "scoring", None) == "loss"
                and getattr(estimator, "class_weight", None) is None):
            native = -np.asarray(getattr(estimator, f"{split}_score_", []), dtype=float)[1:]
        if n_labels and native is not None and len(native):
            selected = getattr(estimator, "best_iteration_", 0) or getattr(estimator, "n_iter_", len(native))
            return pd.DataFrame(dict(task=task, split=split, iteration=np.arange(1, len(native) + 1),
                loss=native, n_labels=n_labels, reason="", loss_name=loss_name, selected_iteration=selected))
    reason = "No observed labels" if not n_labels else "No staged predictions (constant or unsupported estimator)"
    if not n_labels or not hasattr(estimator, method):
        return pd.DataFrame([dict(task=task, split=split, iteration=np.nan, loss=np.nan,
                                  n_labels=n_labels, reason=reason, loss_name=loss_name)])
    values = np.asarray(X, dtype=np.float32)
    positive = int(np.flatnonzero(np.asarray(estimator.classes_) == 1)[0])
    totals = {}
    for j in range(3):
        valid = np.isfinite(y[:, j])
        if not valid.any():
            continue
        # Reuse the same fitted model; avoid constructing three copies of the whole input.
        features = np.empty((int(valid.sum()), values.shape[1] + 1), dtype=np.float32)
        features[:, :-1], features[:, -1] = values[valid], j + 1
        target = y[valid, j]
        for iteration, prediction in enumerate(getattr(estimator, method)(features), 1):
            loss = log_loss(target, prediction[:, positive], labels=[0, 1], normalize=False)
            totals[iteration] = totals.get(iteration, 0.) + loss
    return pd.DataFrame([dict(task=task, split=split, iteration=iteration,
                               loss=loss / n_labels,
                               n_labels=n_labels, reason="", loss_name=loss_name)
                         for iteration, loss in totals.items()])


def plot_loss_curves(history: pd.DataFrame, output_dir: Path, *, title: str = "Project models") -> Path:
    """Save fitting-input and independent time-validation loss by boosting iteration."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for axis, task in zip(axes, ("complaint", "rodent")):
        rows = history[history.task == task]
        plotted = []
        for split, name, color in (("train", "Fit inputs", "#207d92"),
                                    ("validation", "Time validation", "#d87539")):
            curve = rows[(rows.split == split) & rows.loss.notna()].sort_values("iteration")
            if len(curve):
                axis.plot(curve.iteration, curve.loss, color=color,
                          label=f"{name} (n={int(curve.n_labels.iloc[0]):,})")
                plotted.append(split)
        if plotted and "selected_iteration" in rows:
            selected = rows.selected_iteration.dropna()
            if len(selected):
                axis.axvline(int(selected.iloc[0]), color="0.5", linestyle=":", label="Selected iteration")
        if plotted:
            axis.legend()
        else:
            note = rows.reason.dropna().iloc[0] if len(rows) else "No loss history"
            axis.text(.5, .5, note, transform=axis.transAxes, ha="center", wrap=True)
        if "validation" not in plotted:
            axis.text(.02, .98, "No independent validation curve", transform=axis.transAxes,
                      fontsize=9, va="top")
        axis.set(title=task.capitalize(), xlabel="Boosting iteration", ylabel="Log loss")
        axis.grid(alpha=.2)
    figure.suptitle(f"{title} | Loss on observed target entries")
    path = output_dir / "loss_curves.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def plot_evaluation(evaluation: pd.DataFrame, metrics: pd.DataFrame, output_dir: Path,
                    *, title: str = "Project models") -> list[Path]:
    """Plot binary probability scores, complaint-positive totals, and both tasks' curves."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        for task, task_axes in zip(("complaint", "rodent"), axes):
            values = metrics[metrics.task == task].set_index("horizon").reindex([1, 2, 3])
            for axis, metric in zip(task_axes, ("brier", "log_loss")):
                axis.bar([1, 2, 3], values[metric], color="#207d92")
                axis.margins(y=.18)
                axis.set(title=f"{task.capitalize()} {metric.replace('_', ' ')}", xlabel="Months ahead",
                         xticks=[1, 2, 3], ylabel="Error (lower is better)")
                for h, row in values.iterrows():
                    axis.text(h, .97, f"n={int(row.n_rows):,}", transform=axis.get_xaxis_transform(), ha="center", va="top")
        figure.suptitle(f"{title} | Observed-label evaluation")
        path = output_dir / "errors.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)

        figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        for h, axis in enumerate(axes, 1):
            truth = evaluation[f"y_sr_core_any_next_{h}m"]
            valid = truth.notna()
            values = evaluation.loc[valid, ["month", f"pred_sr_core_probability_next_{h}m"]].copy()
            values["Actual"] = truth[valid]
            values = values.rename(columns={f"pred_sr_core_probability_next_{h}m": "Expected"})
            totals = values.groupby("month")[["Actual", "Expected"]].sum()
            if len(totals) == 1:
                axis.bar(["Actual", "Expected"], totals.iloc[0], color=["#207d92", "#d87539"])
            elif len(totals):
                totals.plot(ax=axis, color=["#207d92", "#d87539"])
            else:
                axis.text(.5, .5, "No observed labels", transform=axis.transAxes, ha="center")
            axis.set(title=f"+{h} month | n={int(valid.sum()):,}", ylabel="Lots with core complaints")
        figure.suptitle(f"{title} | Complaint-positive lots: actual vs expected (sum of probabilities)")
        path = output_dir / "complaint_positive_totals.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)

        for task, family, prefix, description in (
                ("complaint", "sr_core_any", "sr_core_probability", "Core complaint occurrence"),
                ("rodent", "rat_active", "rat_active_probability", "Rat activity among lots with initial inspections")):
            figure, axes = plt.subplots(3, 3, figsize=(13, 10), layout="constrained")
            for j, h in enumerate((1, 2, 3)):
                truth = evaluation[f"y_{family}_next_{h}m"]
                valid = truth.notna()
                y = truth[valid].to_numpy()
                p = evaluation.loc[valid, f"pred_{prefix}_next_{h}m"].to_numpy()
                for axis in axes[:, j]:
                    axis.set_title(f"+{h} month | n={len(y):,}")
                if len(y):
                    actual, predicted = calibration_curve(y, p, n_bins=8, strategy="uniform")
                    axes[0, j].plot(predicted, actual, "o-", color="#207d92")
                else:
                    axes[0, j].text(.5, .5, "No observed labels", transform=axes[0, j].transAxes, ha="center")
                axes[0, j].plot([0, 1], [0, 1], "--", color="0.6")
                axes[0, j].set(xlabel="Predicted probability", ylabel="Observed positive rate", xlim=(0, 1), ylim=(0, 1))
                if len(np.unique(y)) == 2:
                    fpr, tpr, _ = roc_curve(y, p)
                    precision, recall, _ = precision_recall_curve(y, p)
                    axes[1, j].plot(fpr, tpr, color="#207d92")
                    axes[2, j].step(recall, precision, where="post", color="#207d92")
                    axes[2, j].axhline(y.mean(), color="0.6", linestyle="--")
                else:
                    for axis in axes[1:, j]:
                        axis.text(.5, .5, "Requires both labels 0 and 1", transform=axis.transAxes, ha="center")
                axes[1, j].plot([0, 1], [0, 1], "--", color="0.6")
                axes[1, j].set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1))
                axes[2, j].set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
            figure.suptitle(f"{title} | {description}")
            path = output_dir / f"{task}_probability.png"
            figure.savefig(path, dpi=160)
            plt.close(figure)
            paths.append(path)
    return paths


def assign_nearby_groups(lots: pd.DataFrame, group_size: int) -> pd.Series:
    """Group each BBL with its nearest unassigned neighbors; omit missing coordinates."""
    if group_size < 1:
        raise ValueError("group_size must be positive.")
    lots = lots.sort_values("bbl")
    valid = lots.pluto_latitude.between(-90, 90) & lots.pluto_longitude.between(-180, 180)
    lots = lots.loc[valid.fillna(False)]
    latitude, longitude = np.deg2rad(lots[["pluto_latitude", "pluto_longitude"]].to_numpy(dtype=float)).T
    # Chord distance on the unit sphere preserves great-circle nearest-neighbor order.
    points = np.column_stack([np.cos(latitude) * np.cos(longitude),
                              np.cos(latitude) * np.sin(longitude), np.sin(latitude)])
    labels = np.full(len(lots), -1, dtype=int)
    remaining, group = len(lots), 0
    tree_indices = np.arange(len(lots))
    tree = cKDTree(points)
    for seed in range(len(lots)):
        if labels[seed] >= 0:
            continue
        if remaining <= group_size:
            labels[labels < 0] = group
            break
        count = min(group_size, tree.n)
        while True:
            _, neighbors = tree.query(points[seed], k=count)
            candidates = tree_indices[np.atleast_1d(neighbors)]
            candidates = candidates[(labels[candidates] < 0) & (candidates != seed)]
            if len(candidates) >= group_size - 1:
                break
            count = min(2 * count, tree.n)
        members = np.r_[seed, candidates[:group_size - 1]]
        labels[members] = group
        remaining -= len(members)
        group += 1
        if remaining < tree.n / 2:
            tree_indices = np.flatnonzero(labels < 0)
            tree = cKDTree(points[tree_indices])
    return pd.Series(labels, index=pd.Index(lots.bbl, name="bbl"), name="group")


def aggregate_group_totals(evaluation: pd.DataFrame, groups: pd.Series, task: str) -> pd.DataFrame:
    """Sum probabilities and binary labels over identical observed BBLs in each group."""
    family, prefix = {"complaint": ("sr_core_any", "sr_core_probability"),
                      "rodent": ("rat_active", "rat_active_probability")}[task]
    keys = evaluation[["month"]].assign(group=evaluation.bbl.map(groups)).dropna(subset="group")
    rows = []
    for horizon in (1, 2, 3):
        truth = evaluation[f"y_{family}_next_{horizon}m"]
        expected = evaluation[f"pred_{prefix}_next_{horizon}m"].where(truth.notna())
        values = keys.assign(actual=truth, expected=expected)
        grouped = values.groupby(["month", "group"], observed=True)
        totals = grouped[["actual", "expected"]].sum(min_count=1)
        totals["n_lots"], totals["n_observed"] = grouped.size(), grouped.actual.count()
        totals["error"] = totals.expected - totals.actual
        totals["absolute_error"] = totals.error.abs()
        totals["absolute_percentage_error_pct"] = 100 * totals.absolute_error / totals.actual.replace(0, np.nan)
        rows.append(totals.reset_index().assign(task=task, horizon=horizon))
    return pd.concat(rows, ignore_index=True)


def plot_grouped_evaluation(evaluation: pd.DataFrame, pluto: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Save nearby-group mean errors and unit-group probabilities using observed labels."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lots = pluto.set_index("bbl").reindex(pd.Index(evaluation.bbl.unique(), name="bbl")).reset_index()
    sizes, tasks = (100, 200, 500, 1000, 2000, 5000), ("complaint", "rodent")
    rows = []
    for size in sizes:
        groups = assign_nearby_groups(lots, size)
        for task in tasks:
            rows.append(aggregate_group_totals(evaluation, groups, task).assign(group_size=size))
    nearby = pd.concat(rows, ignore_index=True)
    nearby.to_csv(output_dir / "nearby_group_totals.csv", index=False)
    keys = ["task", "horizon", "group_size"]
    # Each row is one small group; average the absolute error of its two count sums.
    summary = nearby.groupby(keys).agg(
        n_groups=("group", "size"), n_observed_groups=("absolute_error", "count"),
        n_observed=("n_observed", "sum"), actual=("actual", "sum"), expected=("expected", "sum"),
        mae=("absolute_error", "mean"), total_absolute_error=("absolute_error", "sum"))
    summary = summary.reindex(pd.MultiIndex.from_product([tasks, (1, 2, 3), sizes], names=keys))
    no_labels = summary.n_observed_groups.fillna(0).eq(0)
    summary.loc[no_labels, ["actual", "expected", "total_absolute_error"]] = np.nan
    summary["absolute_error_pct"] = 100 * summary.total_absolute_error / summary.actual.replace(0, np.nan)
    summary["n_lots_total"] = len(lots)
    summary["excluded_missing_coordinates"] = len(lots) - len(groups)
    summary = summary.reset_index()
    summary.to_csv(output_dir / "nearby_group_metrics.csv", index=False)

    unit_labels = ["0", "1", "2-4", "5-9", "10-19", "20-49", "50-99", "100+", "Unknown"]
    units = pd.cut(lots.pluto_unitsres, [-1, 0, 1, 4, 9, 19, 49, 99, np.inf], labels=unit_labels[:-1])
    units = units.cat.add_categories("Unknown").fillna("Unknown")
    unit_groups = pd.Series(units.array, index=lots.bbl, name="group")
    unit_totals = pd.concat([aggregate_group_totals(evaluation, unit_groups, task) for task in tasks],
                            ignore_index=True)
    denominator = unit_totals.n_observed.replace(0, np.nan)
    unit_totals["actual_rate"] = unit_totals.actual / denominator
    unit_totals["expected_rate"] = unit_totals.expected / denominator
    unit_totals.to_csv(output_dir / "units_group_totals.csv", index=False)

    paths = []
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        figure, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
        for axis, horizon in zip(axes, (1, 2, 3)):
            for task, color in zip(tasks, ("#207d92", "#d87539")):
                values = summary[(summary.task == task) & (summary.horizon == horizon)]
                axis.plot(range(len(sizes)), values.absolute_error_pct, "o-", color=color, label=task.capitalize())
            axis.set(title=f"+{horizon} month", xlabel="BBLs per group", ylabel="Absolute error (%)",
                     xticks=range(len(sizes)), xticklabels=sizes)
            axis.grid(alpha=.2)
            axis.legend()
            if not summary.loc[summary.horizon == horizon, "absolute_error_pct"].notna().any():
                axis.text(.5, .5, "No evaluable labels / denominator", transform=axis.transAxes, ha="center")
        figure.suptitle("Nearby BBL errors")
        path = output_dir / "nearby_group_errors.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)

        figure, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
        for i, task in enumerate(tasks):
            for j, horizon in enumerate((1, 2, 3)):
                axis = axes[i, j]
                values = unit_totals[(unit_totals.task == task) & (unit_totals.horizon == horizon)]
                values = values.groupby("group", observed=True)[["actual", "expected", "n_observed"]].sum(min_count=1)
                values = values.reindex(unit_labels)
                values = values[["actual", "expected"]].div(values.n_observed.replace(0, np.nan), axis=0)
                for column, name, color in (("actual", "Observed positive rate", "#207d92"),
                                             ("expected", "Mean predicted probability", "#d87539")):
                    axis.plot(range(len(unit_labels)), values[column], "o-", label=name, color=color)
                axis.set(title=f"{task.capitalize()} | +{horizon} month", xlabel="Residential units per BBL",
                         ylabel="Probability",
                         xticks=range(len(unit_labels)), xticklabels=unit_labels)
                axis.tick_params(axis="x", labelrotation=35)
                axis.set_ylim(bottom=0)
                axis.yaxis.set_major_formatter(PercentFormatter(1))
                axis.grid(alpha=.2)
                axis.legend()
                if not values.notna().any().any():
                    axis.text(.5, .5, "No observed labels", transform=axis.transAxes, ha="center")
        figure.suptitle("Probability by residential units")
        path = output_dir / "units_positive_rates.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)
    return paths


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Add grouped plots to saved results without training.")
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.results_dir / "run.json").read_text(encoding="utf-8"))
    evaluation = pd.read_parquet(args.results_dir / "evaluation.parquet")
    pluto = pd.read_parquet(Path(metadata["final_dir"]) / "pluto.parquet", columns=[
        "bbl", "pluto_latitude", "pluto_longitude", "pluto_unitsres"])
    for path in plot_grouped_evaluation(evaluation, pluto, args.results_dir):
        print(f"Saved {path}", flush=True)
