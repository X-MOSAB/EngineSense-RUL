"""Export trained LogisticRegression champion weights to JSON for serverless inference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
OUTPUT_PATH = ROOT / "web" / "src" / "data" / "model_weights.json"


def main() -> int:
    bundle_path = MODEL_DIR / "champion_bundle.joblib"
    meta_path = MODEL_DIR / "champion_metadata.json"
    if not bundle_path.exists() or not meta_path.exists():
        print("Missing models/champion_bundle.joblib or champion_metadata.json. Run training first.")
        return 1

    bundle = joblib.load(bundle_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = bundle["model"]
    pipe = bundle["preprocessing_pipeline"]

    if not hasattr(model, "coef_") or not hasattr(model, "intercept_"):
        print(f"Champion model ({type(model).__name__}) is not linear; export only supports linear models.")
        return 1

    scaler = pipe.named_steps.get("scaler")
    imputer = pipe.named_steps.get("imputer")

    payload = {
        "model_name": meta.get("model_name"),
        "model_version": meta.get("model_version"),
        "dataset_id": meta.get("dataset_id"),
        "data_version": meta.get("data_version"),
        "threshold": float(meta["threshold"]),
        "active_sensors": list(bundle["active_sensors"]),
        "feature_cols": list(bundle["feature_cols"]),
        "coef": [float(v) for v in model.coef_[0]],
        "intercept": float(model.intercept_[0]),
        "scaler_mean": [float(v) for v in scaler.mean_] if scaler is not None else [],
        "scaler_scale": [float(v) for v in scaler.scale_] if scaler is not None else [],
        "imputer_medians": [float(v) for v in imputer.statistics_] if imputer is not None else [],
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Exported {len(payload['feature_cols'])} weights to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
