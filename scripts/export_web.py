"""Export the *original* saved model and aggregate-only market data for the website."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export_model(model, metadata, defaults, categories, destination):
    if not isinstance(model, CatBoostRegressor):
        raise TypeError("Expected the final CatBoost model")
    # Supply every training category so CatBoost can export the exact categorical
    # string-to-hash mapping. These synthetic rows do not train or change the model.
    rows = [{**defaults, key: val} for key in metadata["categorical_features"]
            for val in categories[key]]
    pool = Pool(pd.DataFrame(rows, columns=metadata["features"]),
                cat_features=metadata["categorical_features"])
    with tempfile.TemporaryDirectory(prefix="stayprice-export-") as tmp:
        path = Path(tmp) / "model_export.py"
        model.save_model(str(path), format="python", pool=pool)
        spec = importlib.util.spec_from_file_location("model_export", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        def convert(value):
            if isinstance(value, dict):
                return {str(k): convert(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return [convert(v) for v in value]
            if type(value).__module__ == module.__name__:
                return {k: str(v) if k == "base_hash" else convert(v)
                        for k, v in vars(value).items()}
            return value

        def decode(key):
            try:
                return key.encode("latin1").decode("utf8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                return key

        out = {k: convert(v) for k, v in vars(module.catboost_model).items()
               if not k.startswith("_")}
        out["hashes"] = {decode(k): v for k, v in module.cat_features_hashes.items()}
        destination.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False),
                               encoding="utf-8")


def export_web(artifacts, market_path, output, raw_count=13327, empty_amenities=9374):
    metadata = read_json(artifacts / "metadata.json")
    defaults = read_json(artifacts / "defaults.json")
    categories = read_json(artifacts / "categories.json")
    model = joblib.load(artifacts / "model.joblib")
    market = pd.read_csv(market_path)
    locations = pd.read_csv(artifacts / "locations.csv")
    def records(frame):
        return json.loads(frame.to_json(orient="records"))
    def group(cols):
        return market.groupby(cols).price.agg(["count", "median", "mean"]).reset_index()
    out = {
        "features": metadata["features"],
        "numerical": metadata["numerical_features"],
        "categorical": metadata["categorical_features"],
        "defaults": defaults,
        "categories": categories,
        "locations": records(locations),
        "districts": records(group("neighbourhood_group_cleansed").sort_values("median", ascending=False)),
        "rooms": records(group("room_type")),
        "market": records(group(["neighbourhood_group_cleansed", "room_type"])),
        "metrics": metadata["test_metrics"],
        "baseline": metadata["baseline_metrics"],
        "counts": {"raw": raw_count, "valid": len(market),
                   "train": metadata["training_observations"], "test": metadata["test_observations"]},
        "amenities_empty_count": empty_amenities,
        "model_name": metadata["model_name"],
        "model_comparison": records(pd.read_csv(artifacts / "model_comparison.csv").sort_values("CV MAE")),
        "feature_importance": records(pd.read_csv(artifacts / "feature_importance.csv")),
        "sensitivity": records(pd.read_csv(artifacts / "sensitivity_analysis.csv").astype({"Price Limit": str})),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "data.json").write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    export_model(model, metadata, defaults, categories, output / "model.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    p.add_argument("--market", type=Path, default=ROOT / "data" / "market_data.csv")
    p.add_argument("--output", type=Path, default=ROOT / "docs")
    a = p.parse_args()
    export_web(a.artifacts, a.market, a.output)
