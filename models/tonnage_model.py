"""Forecast DSNY monthly tonnage per community district, one to several months ahead.

One global LightGBM model per horizon is trained across every district and tonnage
stream (refuse, paper, MGP, ...). Each stream is converted to tons per collection day
(days in the month that are not Sundays) and divided by its own average over the last
12 months, so the model learns seasonal shape and short-term movement rather than each
district's size; forecasts are scaled back to tons afterwards.

The model is judged against two baselines computed on the same rows:
  seasonal_naive  same month last year, adjusted for collection days
  last_value      the origin month's tons per collection day

Usage (from the repository root):
  pipenv run python -m models.tonnage_model --output-dir ../data/data/model-results/tonnage

Writes
  backtest_predictions.csv  every rolling-origin backtest forecast and baseline
  metrics.csv               WAPE, MAE, MAPE and skill versus seasonal naive by stream/horizon
  forecasts.csv             forecasts for the months after the data ends, with 80% intervals
  backtest_citywide.png     citywide backtest totals: actual, model, seasonal naive
  run.json                  settings and data range
"""
import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LOGGER = logging.getLogger(__name__)
DEFAULT_TONNAGE = Path(__file__).resolve().parents[2] / "data" / "data" / "final" / "tonnage.parquet"
DEFAULT_TARGETS = ("dsny_refuse_tons", "dsny_paper_tons", "dsny_mgp_tons")
BOROUGHS = {1: "Manhattan", 2: "Bronx", 3: "Brooklyn", 4: "Queens", 5: "Staten Island"}
# Spring-December 2020 changed household waste abruptly; those months are not used as targets.
COVID_MONTHS = ("2020-03-01", "2020-12-01")
DEFAULT_PARAMS = dict(objective="regression_l1", learning_rate=.03, n_estimators=600, num_leaves=15,
                      min_child_samples=30, reg_lambda=1, colsample_bytree=.9, subsample=.9,
                      subsample_freq=1, random_state=42, n_jobs=2, verbosity=-1)
LABELS = {"dsny_refuse_tons": "Refuse", "dsny_paper_tons": "Paper recycling",
          "dsny_mgp_tons": "Metal, glass & plastic recycling", "dsny_organics_tons": "Organics"}
LAGS = 12
INTERVAL = (.1, .9)


def collection_days(months: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Days in each month that are not Sundays (DSNY collects Monday-Saturday)."""
    starts = pd.DatetimeIndex(months).values.astype("datetime64[D]")
    ends = (pd.DatetimeIndex(months) + pd.offsets.MonthBegin(1)).values.astype("datetime64[D]")
    return np.busday_count(starts, ends, weekmask="1111110")


def load_series(path: Path, targets: tuple[str, ...], start: date | None = None,
                end: date | None = None) -> pd.DataFrame:
    """Return a complete monthly grid: rows (cd, stream, month), columns tons and cdays."""
    table = pd.read_parquet(path)
    missing = {"cd", "month", *targets} - set(table)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}.")
    table["month"] = pd.to_datetime(table.month).dt.to_period("M").dt.to_timestamp()
    table["cd"] = pd.to_numeric(table.cd, errors="coerce").astype("Int64")
    table = table.dropna(subset=["cd"])
    if table.duplicated(["cd", "month"]).any():
        raise ValueError("Tonnage must have unique (cd, month) rows.")
    if start is not None:
        table = table[table.month >= pd.Timestamp(start)]
    if end is not None:
        table = table[table.month <= pd.Timestamp(end)]
    if table.empty:
        raise ValueError("No tonnage rows in the selected date range.")
    months = pd.date_range(table.month.min(), table.month.max(), freq="MS")
    grid = pd.MultiIndex.from_product([sorted(table.cd.unique()), months], names=["cd", "month"])
    wide = table.set_index(["cd", "month"])[list(targets)].reindex(grid)
    long = wide.rename_axis(columns="stream").stack(future_stack=True).rename("tons").reset_index()
    long["tons"] = pd.to_numeric(long.tons, errors="coerce").where(lambda v: v >= 0)
    long["cdays"] = collection_days(long.month)
    return long.sort_values(["stream", "cd", "month"], ignore_index=True)


def build_samples(series: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Rows (cd, stream, origin) with features known at the origin and the horizon target."""
    frames = []
    for (stream, cd), group in series.groupby(["stream", "cd"], sort=False):
        daily = (group.tons / group.cdays).to_numpy(dtype=float)
        months = group.month.to_numpy()
        n = len(daily)
        if n < 2 * LAGS + 1:
            continue
        window = np.lib.stride_tricks.sliding_window_view(daily, LAGS)  # window i ends at i+11
        base_all = np.full(n, np.nan)
        counts = np.isfinite(window).sum(axis=1)
        means = np.where(counts >= 9, np.nansum(window, axis=1) / np.maximum(counts, 1), np.nan)
        base_all[LAGS - 1:] = means
        origins = np.arange(2 * LAGS - 1, n)
        base = base_all[origins]
        frame = {"stream": stream, "cd": int(cd), "origin": months[origins],
                 "log_base": np.log(base), "yoy": base / base_all[origins - LAGS]}
        for lag in range(LAGS):
            frame[f"lag_{lag}"] = daily[origins - lag] / base
        target_index = origins + horizon
        inside = target_index < n  # the last origins have no observed target yet
        frame["ratio"] = np.where(inside, daily[np.minimum(target_index, n - 1)], np.nan) / base
        frame["seasonal_daily"] = daily[origins + horizon - 12] if horizon <= 12 else np.nan
        frames.append(pd.DataFrame(frame))
    samples = pd.concat(frames, ignore_index=True)
    samples["origin"] = pd.to_datetime(samples.origin)
    samples["target_month"] = samples.origin + pd.DateOffset(months=horizon)
    samples["horizon"] = horizon
    samples["target_cdays"] = collection_days(samples.target_month)
    samples["target_moy"] = samples.target_month.dt.month
    samples["borough"] = samples.cd // 100
    samples["base"] = np.exp(samples.log_base)
    samples = samples[np.isfinite(samples.base) & (samples.base > 0)]
    return samples.reset_index(drop=True)


FEATURES = ["stream", "cd", "borough", "target_moy", "log_base", "yoy", *[f"lag_{lag}" for lag in range(LAGS)]]
CATEGORICAL = ["stream", "cd", "borough", "target_moy"]


def model_frame(samples: pd.DataFrame, streams: list[str]) -> pd.DataFrame:
    X = samples[FEATURES].copy()
    X["stream"] = pd.Categorical(X.stream, categories=streams)
    for name in ("cd", "borough", "target_moy"):
        X[name] = X[name].astype("int32")
    return X


def fit(samples: pd.DataFrame, streams: list[str], params: dict | None = None) -> LGBMRegressor:
    train = samples[np.isfinite(samples.ratio)]
    model = LGBMRegressor(**{**DEFAULT_PARAMS, **(params or {})})
    model.fit(model_frame(train, streams), train.ratio, categorical_feature=CATEGORICAL)
    return model


def predict(model: LGBMRegressor, samples: pd.DataFrame, streams: list[str]) -> pd.DataFrame:
    """Model and baseline forecasts in tons for each sample row."""
    ratio = np.clip(model.predict(model_frame(samples, streams)), 0, None)
    return pd.DataFrame({
        "cd": samples.cd.to_numpy(), "borough": samples.borough.map(BOROUGHS).to_numpy(),
        "stream": samples.stream.to_numpy(), "origin": samples.origin.to_numpy(),
        "horizon": samples.horizon.to_numpy(), "month": samples.target_month.to_numpy(),
        "actual": (samples.ratio * samples.base * samples.target_cdays).to_numpy(),
        "model": ratio * samples.base.to_numpy() * samples.target_cdays.to_numpy(),
        "seasonal_naive": (samples.seasonal_daily * samples.target_cdays).to_numpy(),
        "last_value": (samples.lag_0 * samples.base * samples.target_cdays).to_numpy(),
    })


def training_rows(samples: pd.DataFrame, origin: pd.Timestamp, exclude_covid: bool) -> pd.DataFrame:
    """Rows whose target was already observed at `origin`, so no future data is used."""
    keep = samples.target_month <= origin
    if exclude_covid:
        keep &= ~samples.target_month.between(*map(pd.Timestamp, COVID_MONTHS))
    return samples[keep]


def score(frame: pd.DataFrame, column: str) -> dict:
    rows = frame.dropna(subset=["actual", column])
    error = (rows[column] - rows.actual).abs()
    nonzero = rows.actual > 0
    return {"n": len(rows), "wape": error.sum() / rows.actual.abs().sum() if len(rows) else np.nan,
            "mae": error.mean(), "mape": (error[nonzero] / rows.actual[nonzero]).mean()}


def metrics_table(backtest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [(("all", h), part) for h, part in backtest.groupby("horizon")]
    groups += list(backtest.groupby(["stream", "horizon"]))
    for (stream, horizon), part in groups:
        both = part.dropna(subset=["actual", "model", "seasonal_naive", "last_value"])
        baseline = score(both, "seasonal_naive")["wape"]
        for method in ("model", "seasonal_naive", "last_value"):
            result = score(both, method)
            rows.append({"stream": stream, "horizon": horizon, "method": method, **result,
                         "wape_skill_vs_seasonal_naive": 1 - result["wape"] / baseline if baseline else np.nan})
    return pd.DataFrame(rows)


def plot_citywide(backtest: pd.DataFrame, path: Path) -> None:
    one = backtest[backtest.horizon == backtest.horizon.min()].dropna(subset=["actual", "seasonal_naive"])
    totals = one.groupby(["stream", "month"])[["actual", "model", "seasonal_naive"]].sum().reset_index()
    streams = [s for s in dict.fromkeys(backtest.stream) if s in set(totals.stream)]
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    styles = {"actual": dict(color=ink, lw=2, label="Actual"),
              "model": dict(color="#2a78d6", lw=2, marker="o", ms=4, label="Model"),
              "seasonal_naive": dict(color="#eb6834", lw=2, ls="--", label="Same month last year")}
    fig, axes = plt.subplots(len(streams), 1, figsize=(9, 2.6 * len(streams)), sharex=True, squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, stream in zip(axes[:, 0], streams):
        part = totals[totals.stream == stream]
        for column, style in styles.items():
            ax.plot(part.month, part[column] / 1000, **style)
        ax.set_facecolor("#fcfcfb")
        ax.set_title(LABELS.get(stream, stream.removeprefix("dsny_").replace("_", " ").capitalize()), loc="left",
                     fontsize=11, color=ink)
        ax.set_ylabel("Thousand tons", color=muted, fontsize=9)
        ax.grid(axis="y", color=grid, lw=.8)
        ax.tick_params(colors=muted, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
    axes[0, 0].legend(loc="upper left", bbox_to_anchor=(0, 1.32), ncol=3, frameon=False, fontsize=9,
                      labelcolor=muted)
    fig.suptitle(f"Citywide backtest, {int(backtest.horizon.min())}-month-ahead forecasts",
                 x=.01, ha="left", fontsize=12, color=ink, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(tonnage_path: Path, output_dir: Path, *, targets: tuple[str, ...] = DEFAULT_TARGETS,
        horizons: int = 3, backtest_origins: int = 12, start: date | None = date(2012, 1, 1),
        exclude_covid: bool = True, params: dict | None = None, end: date | None = None) -> dict:
    """Backtest, fit on all data, forecast, and write outputs. Returns the metrics table."""
    if horizons < 1 or horizons > 12:
        raise ValueError("horizons must be between 1 and 12.")
    if backtest_origins < 1:
        raise ValueError("backtest_origins must be at least 1.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    series = load_series(Path(tonnage_path), tuple(targets), start, end)
    streams = list(targets)
    last = series.month.max()
    samples = {h: build_samples(series, h) for h in range(1, horizons + 1)}

    # Rolling-origin backtest: refit at each origin on targets observed by then.
    first = last - pd.DateOffset(months=backtest_origins)
    origins = pd.date_range(first, last - pd.DateOffset(months=1), freq="MS")
    backtest = []
    for origin in origins:
        for h, data in samples.items():
            test = data[(data.origin == origin) & np.isfinite(data.ratio)]
            if test.empty:
                continue
            train = training_rows(data, origin, exclude_covid)
            backtest.append(predict(fit(train, streams, params), test, streams))
        LOGGER.info("Backtest origin %s done", origin.date())
    if not backtest:
        raise ValueError("No backtest rows; the tonnage history is too short for these settings.")
    backtest = pd.concat(backtest, ignore_index=True)
    backtest["stream"] = pd.Categorical(backtest.stream, categories=streams)
    backtest = backtest.sort_values(["stream", "horizon", "origin", "cd"], ignore_index=True)
    backtest["stream"] = backtest.stream.astype(str)
    backtest.to_csv(output_dir / "backtest_predictions.csv", index=False)
    metrics = metrics_table(backtest)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    plot_citywide(backtest, output_dir / "backtest_citywide.png")

    # Final forecasts from the last observed month, with intervals from backtest errors.
    log_error = np.log(backtest.actual / backtest.model).replace([np.inf, -np.inf], np.nan)
    spread = log_error.groupby([backtest.stream, backtest.horizon]).quantile(list(INTERVAL)).unstack()
    forecasts = []
    for h, data in samples.items():
        rows = data[data.origin == last]
        if rows.empty:
            continue
        result = predict(fit(training_rows(data, last, exclude_covid), streams, params), rows, streams)
        result = result.drop(columns=["actual", "last_value"]).rename(columns={"model": "forecast"})
        bounds = spread.reindex(pd.MultiIndex.from_arrays([result.stream, result.horizon])).to_numpy()
        result["lower_80"] = result.forecast * np.exp(bounds[:, 0])
        result["upper_80"] = result.forecast * np.exp(bounds[:, 1])
        forecasts.append(result)
    forecasts = pd.concat(forecasts, ignore_index=True) if forecasts else pd.DataFrame()
    forecasts.to_csv(output_dir / "forecasts.csv", index=False)

    summary = metrics[(metrics.stream == "all")].pivot(index="horizon", columns="method", values="wape")
    (output_dir / "run.json").write_text(json.dumps({
        "tonnage_path": str(Path(tonnage_path).resolve()), "targets": streams, "horizons": horizons,
        "end": str(end) if end else None,
        "backtest_origins": [str(o.date()) for o in origins], "start": str(start) if start else None,
        "data_months": [str(series.month.min().date()), str(last.date())],
        "districts": int(series.cd.nunique()), "exclude_covid": exclude_covid,
        "covid_months": list(COVID_MONTHS) if exclude_covid else None,
        "params": {**DEFAULT_PARAMS, **(params or {})},
        "wape_by_horizon": {str(h): row.to_dict() for h, row in summary.iterrows()},
    }, indent=2, default=str), encoding="utf-8")
    for h, row in summary.iterrows():
        LOGGER.info("Horizon %d WAPE: model %.2f%%, same month last year %.2f%%, last value %.2f%%",
                    h, 100 * row.model, 100 * row.seasonal_naive, 100 * row.last_value)
    LOGGER.info("Saved backtest, metrics, forecasts and plot to %s", output_dir)
    return metrics


LOT_STREAMS = {"dsny_refuse_tons": "refuse", "dsny_paper_tons": "paper", "dsny_mgp_tons": "mgp"}
LOT_COLUMNS = [f"pred_district_{name}_tons_next_{h}m" for name in LOT_STREAMS.values() for h in (1, 2, 3)]


def horizons_needed(tonnage_path: Path, predict_month: date) -> tuple[int, pd.Timestamp]:
    """Horizons that reach predict_month + 3 from the last tonnage month on or before predict_month."""
    origin = pd.Timestamp(predict_month)
    months = pd.to_datetime(pd.read_parquet(tonnage_path, columns=["month"]).month).dt.to_period("M").dt.to_timestamp()
    available = months[months <= origin]
    if available.empty:
        raise ValueError(f"No tonnage data on or before {origin.date()}.")
    last = available.max()
    needed = (origin.year - last.year) * 12 + origin.month - last.month + 3
    if needed > 12:
        raise ValueError(f"Tonnage data ends {last:%Y-%m}, too long before {origin:%Y-%m} to forecast "
                         f"{origin + pd.DateOffset(months=3):%Y-%m}; refresh it with extract.py dsny-tonnage.")
    return needed, last


def district_columns(forecasts: pd.DataFrame, predict_month: date) -> pd.DataFrame:
    """One row per district (index cd) with LOT_COLUMNS for the 3 months after predict_month."""
    origin = pd.Timestamp(predict_month)
    data = forecasts[forecasts.stream.isin(LOT_STREAMS)].copy()
    data["month"] = pd.to_datetime(data.month)
    data["h"] = (data.month.dt.year - origin.year) * 12 + data.month.dt.month - origin.month
    data = data[data.h.between(1, 3)]
    if set(data.h) != {1, 2, 3}:
        raise ValueError(f"Tonnage forecasts do not cover the 3 months after {origin:%Y-%m}.")
    data["column"] = "pred_district_" + data.stream.map(LOT_STREAMS) + "_tons_next_" + data.h.astype(str) + "m"
    return data.pivot(index="cd", columns="column", values="forecast").reindex(columns=LOT_COLUMNS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tonnage-path", type=Path, default=DEFAULT_TONNAGE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS,
                        help="Tonnage columns to forecast, e.g. dsny_refuse_tons dsny_paper_tons dsny_mgp_tons")
    parser.add_argument("--horizons", type=int, default=3, help="Forecast 1..N months ahead (max 12)")
    parser.add_argument("--backtest-origins", type=int, default=12,
                        help="Number of most recent monthly origins to backtest")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2012, 1, 1),
                        help="Ignore tonnage before this month")
    parser.add_argument("--keep-covid", action="store_true",
                        help="Also train on March-December 2020 targets")
    parser.add_argument("--params", type=Path, help="JSON file of LightGBM overrides")
    parser.add_argument("--end", type=date.fromisoformat, help="Ignore tonnage after this month")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(args.tonnage_path, args.output_dir, targets=tuple(args.targets), horizons=args.horizons,
        backtest_origins=args.backtest_origins, start=args.start, exclude_covid=not args.keep_covid, end=args.end,
        params=json.loads(args.params.read_text()) if args.params else None)