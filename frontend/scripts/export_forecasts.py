"""Export model predictions and PLUTO locations for the decision-support map.

Requires pandas and pyarrow. Does not train models or invent tract aggregates.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import gzip
import json
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

PREDICTIONS = [f"pred_{family}_next_{h}m" for family in
               ("sr_core_probability", "rat_active_probability") for h in (1, 2, 3)]
TONNAGE_STREAMS = ("refuse", "paper", "mgp")
TONNAGE_SOURCE = [f"pred_district_{stream}_tons_next_{h}m" for stream in TONNAGE_STREAMS for h in (1, 2, 3)]
TONNAGE_TOTAL = [f"pred_district_total_tons_next_{h}m" for h in (1, 2, 3)]
PLUTO = ["bbl", "pluto_latitude", "pluto_longitude", "pluto_address", "pluto_unitsres", "pluto_bct2020"]
CONTEXT = ["sr_core_count_12m", "rod_initial_count_12m", "rod_initial_active_rate_12m"]
COUNTIES = {"1": "061", "2": "005", "3": "047", "4": "081", "5": "085"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tract_id(value):
    """PLUTO BCT2020 = borough digit + six-digit tract; Census GEOID = 36+county+tract."""
    if pd.isna(value):
        return None
    value = str(value)
    if len(value) != 7 or not value.isdigit() or value[0] not in COUNTIES:
        return None
    return "36" + COUNTIES[value[0]] + value[1:]


def export_forecasts(predictions_path, final_dir, run_path, boundaries_path, output):
    run = json.loads(run_path.read_text())
    if not run.get("run_label") or not run.get("predict_month"):
        raise ValueError("run.json must identify the model run and prediction month")
    if run.get("mock") or any(word in run["run_label"].lower() for word in ("dummy", "mock", "synthetic")):
        raise ValueError("Dummy or synthetic runs cannot be exported as project predictions")
    available_cols = set(pq.ParquetFile(predictions_path).schema_arrow.names)
    has_tonnage = all(col in available_cols for col in TONNAGE_SOURCE)
    read_cols = ["bbl", "month", *PREDICTIONS, *(TONNAGE_SOURCE if has_tonnage else ())]
    predictions = pd.read_parquet(predictions_path, columns=read_cols)
    if predictions.empty:
        raise ValueError("Prediction file is empty")
    if predictions.bbl.isna().any() or not predictions.bbl.astype(str).str.fullmatch(r"\d{10}").all() or predictions.bbl.duplicated().any():
        raise ValueError("Expected one prediction row per unique 10-digit BBL")
    origin = pd.Timestamp(run["predict_month"])
    if origin.day != 1 or not pd.to_datetime(predictions.month).eq(origin).all():
        raise ValueError("Predictions must share the run's first-of-month origin")
    for name in PREDICTIONS:
        values = pd.to_numeric(predictions[name], errors="raise")
        if values.isna().any() or not values.between(0, 1, inclusive="both").all() or values.isin([float("inf")]).any():
            raise ValueError(f"Invalid forecast values in {name}")
        predictions[name] = values
    exported_tonnage = []
    if has_tonnage:
        for h in (1, 2, 3):
            total_col = f"pred_district_total_tons_next_{h}m"
            stream_cols = [f"pred_district_{s}_tons_next_{h}m" for s in TONNAGE_STREAMS]
            total = sum(pd.to_numeric(predictions[c], errors="coerce") for c in stream_cols)
            if total.dropna().lt(0).any() or total.isin([float("inf"), float("-inf")]).any():
                raise ValueError(f"Invalid tonnage forecast values in {total_col}")
            predictions[total_col] = total
            exported_tonnage.append(total_col)
    pluto = pd.read_parquet(final_dir / "pluto.parquet", columns=PLUTO)
    if pluto.bbl.isna().any() or pluto.bbl.duplicated().any():
        raise ValueError("PLUTO BBLs must be unique and non-null")
    predictions["bbl"] = predictions.bbl.astype(str)
    pluto["bbl"] = pluto.bbl.astype(str)
    frame = predictions.merge(pluto, on="bbl", how="left", validate="one_to_one")
    panel = ds.dataset(final_dir / "monthly_panel", format="parquet")
    context = panel.to_table(columns=["bbl", *CONTEXT], filter=ds.field("month") == origin.date()).to_pandas()
    context["bbl"] = context.bbl.astype(str)
    frame = frame.merge(context, on="bbl", how="left", validate="one_to_one")
    boundaries = json.loads(boundaries_path.read_text())
    ids = {f["properties"].get("area_id") or f["properties"].get("GEOID") or f["properties"].get("geoid") for f in boundaries["features"]}
    if not ids or any(not isinstance(v, str) or len(v) != 11 or not v.startswith("36") or not v.isdigit() for v in ids):
        raise ValueError("Boundaries require NYC Census tract GEOIDs")
    frame["tract_id"] = frame.pluto_bct2020.map(tract_id)
    frame.loc[~frame.tract_id.isin(ids), "tract_id"] = None
    mapped = (frame.pluto_latitude.between(40.45, 40.95) & frame.pluto_longitude.between(-74.3, -73.65)).fillna(False)
    kept = frame.loc[mapped].copy()
    if kept.empty:
        raise ValueError("No predictions have usable NYC PLUTO coordinates")
    kept = kept.rename(columns={"pluto_address": "address", "pluto_unitsres": "res_units"})
    properties = ["bbl", "tract_id", "address", "res_units", *PREDICTIONS, *exported_tonnage, *CONTEXT]
    evaluation_dir = Path(run.get("evaluation_source_run") or run_path.parent)
    evaluation_run = json.loads((evaluation_dir / "run.json").read_text())
    evaluation_path = evaluation_dir / "metrics.csv"
    evaluation = json.loads(pd.read_csv(evaluation_path).to_json(orient="records")) if evaluation_path.exists() else []
    tonnage_metrics_path = evaluation_dir / "tonnage" / "metrics.csv"
    tonnage_evaluation = []
    if tonnage_metrics_path.exists():
        tm = pd.read_csv(tonnage_metrics_path)
        tm = tm[(tm["stream"] == "all") & (tm["method"] == "model")]
        tonnage_evaluation = json.loads(tm.to_json(orient="records"))
    meta = {"mock": False, "run_label": run["run_label"], "predict_month": origin.date().isoformat(),
            "generated": datetime.now(timezone.utc).isoformat(), "unit": "tax_lot", "aggregation": None,
            "input_rows": len(frame), "mapped_rows": len(kept), "unmapped_rows": int((~mapped).sum()),
            "unmatched_tract_rows": int(kept.tract_id.isna().sum()),
            "evaluation": evaluation, "tonnage_evaluation": tonnage_evaluation, "evaluation_origin": evaluation_run["predict_month"],
            "model_classes": run.get("model_classes"), "train_window": run.get("train_window"),
            "max_lots": run.get("max_lots"), "training_max_lots": run.get("training_max_lots", run.get("max_lots")), "prediction_sha256": digest(predictions_path),
            "boundary_source": str(boundaries_path), "boundary_sha256": digest(boundaries_path)}
    # Column names occur once instead of being repeated for every lot. Keep one
    # compressed artifact and let the browser materialize only visible markers.
    kept = kept.rename(columns={"pluto_latitude": "latitude", "pluto_longitude": "longitude"})
    columns = [*properties, "latitude", "longitude"]
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as stream:
        stream.write('{"schema":1,"meta":')
        json.dump(meta, stream, separators=(",", ":"), allow_nan=False)
        stream.write(',"columns":')
        json.dump(columns, stream)
        stream.write(',"rows":')
        kept[columns].to_json(stream, orient="values", double_precision=10)
        stream.write('}')
    temp.replace(output)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--final-dir", type=Path, required=True)
    parser.add_argument("--boundaries", type=Path, default=Path("frontend/public/data/areas.geojson"))
    parser.add_argument("--output", type=Path, default=Path("frontend/public/data/forecast.json.gz"))
    args = parser.parse_args()
    print(json.dumps(export_forecasts(args.predictions, args.final_dir, args.run, args.boundaries, args.output), indent=2))
