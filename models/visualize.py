"""Save evaluation figures without opening desktop windows."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve


def plot_evaluation(evaluation: pd.DataFrame, metrics: pd.DataFrame, output_dir: Path,
                    *, title: str = "Project models") -> list[Path]:
    """Plot count errors and inspection-conditioned rat probability performance."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        for axis, task, metric, label in zip(axes, ("complaint", "complaint", "rodent"),
                ("mae", "rmse", "brier"), ("Complaint MAE", "Complaint RMSE", "Rat probability Brier score")):
            values = metrics[metrics.task == task].set_index("horizon").reindex([1, 2, 3])
            axis.bar([1, 2, 3], values[metric], color="#207d92")
            axis.margins(y=.18)
            axis.set(title=label, xlabel="Months ahead", xticks=[1, 2, 3], ylabel="Error (lower is better)")
            for h, row in values.iterrows():
                axis.text(h, .97, f"n={int(row.n_rows):,}", transform=axis.get_xaxis_transform(), ha="center", va="top")
        figure.suptitle(f"{title} | Observed-label evaluation")
        path = output_dir / "errors.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)

        figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        for h, axis in enumerate(axes, 1):
            truth = evaluation[f"y_sr_core_count_next_{h}m"]
            valid = truth.notna()
            values = evaluation.loc[valid, ["month", f"pred_sr_core_count_next_{h}m"]].copy()
            values["Actual"] = truth[valid]
            values = values.rename(columns={f"pred_sr_core_count_next_{h}m": "Predicted"})
            totals = values.groupby("month")[["Actual", "Predicted"]].sum()
            if len(totals) == 1:
                axis.bar(["Actual", "Predicted"], totals.iloc[0], color=["#207d92", "#d87539"])
            elif len(totals):
                totals.plot(ax=axis, color=["#207d92", "#d87539"])
            else:
                axis.text(.5, .5, "No observed labels", transform=axis.transAxes, ha="center")
            axis.set(title=f"+{h} month | n={int(valid.sum()):,}", ylabel="Total core complaints")
        figure.suptitle(f"{title} | Same observed lots for actual and predicted totals")
        path = output_dir / "complaint_totals.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)

        figure, axes = plt.subplots(3, 3, figsize=(13, 10), layout="constrained")
        for j, h in enumerate((1, 2, 3)):
            truth = evaluation[f"y_rat_active_next_{h}m"]
            valid = truth.notna()
            y = truth[valid].to_numpy()
            p = evaluation.loc[valid, f"pred_rat_active_probability_next_{h}m"].to_numpy()
            for axis in axes[:, j]:
                axis.set_title(f"+{h} month | n={len(y):,}")
            if len(y):
                actual, predicted = calibration_curve(y, p, n_bins=8, strategy="uniform")
                axes[0, j].plot(predicted, actual, "o-", color="#207d92")
            else:
                axes[0, j].text(.5, .5, "No observed labels", transform=axes[0, j].transAxes, ha="center")
            axes[0, j].plot([0, 1], [0, 1], "--", color="0.6")
            axes[0, j].set(xlabel="Predicted probability", ylabel="Observed activity rate", xlim=(0, 1), ylim=(0, 1))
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
        figure.suptitle(f"{title} | Rat activity among lots with initial inspections")
        path = output_dir / "rodent_probability.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)
    return paths
