"""Quick FD001-only vs FD001+FD003 RUL generalization comparison.

Evaluates the existing production FD001-only XGBoost RUL model and a freshly
trained FD001+FD003 XGBoost RUL model (same causal feature pipeline & hyperparameters)
on the official last-cycle test benchmarks (100 engines each, RUL capped at 125).

Does NOT overwrite models/rul_bundle.joblib.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import load_cmapss_fd001, load_cmapss_subset
from src.features.pipeline import build_causal_features, build_preprocessing_pipeline

RAW_DIR = PROJECT_ROOT / "data" / "raw"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_PATH = PROJECT_ROOT / "reports" / "generalization_fd001_fd003.json"
RUL_MAX = 125


def _eval_last_cycle(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    y_pred = np.clip(y_pred, 0.0, float(RUL_MAX))
    return {
        "engines": int(len(y_true)),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "over_predicted": int(np.sum(y_pred > y_true)),
    }


def _build_features_for_df(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    return build_causal_features(
        df,
        sensor_cols=bundle["active_sensors"],
        groups=tuple(bundle["feature_groups"]),
        rolling_windows=tuple(bundle["rolling_windows"]),
        ema_spans=tuple(bundle["ema_spans"]),
        fft_window=int(bundle.get("fft_window", 30)),
    )


def main() -> int:
    bundle = joblib.load(MODEL_DIR / "rul_bundle.joblib")
    fcols = list(bundle["feature_cols"])

    print("Loading FD001 and FD003...")
    train_1, test_1, _ = load_cmapss_fd001(RAW_DIR, "FD001", failure_horizon=30)
    train_3, test_3, _ = load_cmapss_subset(RAW_DIR, "FD003", failure_horizon=30)

    print("Building causal features...")
    X_te1_df = _build_features_for_df(test_1, bundle)
    X_te3_df = _build_features_for_df(test_3, bundle)

    last_idx_1 = test_1.groupby("unit_id")["cycle"].idxmax().sort_index()
    last_idx_3 = test_3.groupby("unit_id")["cycle"].idxmax().sort_index()

    y_te1 = np.minimum(test_1.loc[last_idx_1, "rul"].to_numpy(dtype=np.float64), float(RUL_MAX))
    y_te3 = np.minimum(test_3.loc[last_idx_3, "rul"].to_numpy(dtype=np.float64), float(RUL_MAX))

    X_te1 = X_te1_df.loc[last_idx_1, fcols].to_numpy(dtype=np.float64)
    X_te3 = X_te3_df.loc[last_idx_3, fcols].to_numpy(dtype=np.float64)

    # 1. Existing FD001-only production RUL model
    base_pipe = bundle["preprocessing_pipeline"]
    base_model = bundle["model"]
    fd001_only_results = {
        "FD001": _eval_last_cycle(y_te1, base_model.predict(base_pipe.transform(X_te1))),
        "FD003": _eval_last_cycle(y_te3, base_model.predict(base_pipe.transform(X_te3))),
    }

    # 2. Combined FD001 + FD003 XGBoost RUL model (same hyperparameters)
    print("Training FD001+FD003 XGBoost RUL model...")
    train_3_shifted = train_3.copy()
    train_3_shifted["unit_id"] = train_3_shifted["unit_id"] + 1000
    train_combo = pd.concat([train_1, train_3_shifted], ignore_index=True)

    X_tr_df = _build_features_for_df(train_combo, bundle)
    X_tr = X_tr_df[fcols].to_numpy(dtype=np.float64)
    y_tr = np.minimum(train_combo["rul"].to_numpy(dtype=np.float64), float(RUL_MAX))

    combo_pipe = build_preprocessing_pipeline()
    X_tr_s = combo_pipe.fit_transform(X_tr)
    combo_model = XGBRegressor(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=2,
    )
    combo_model.fit(X_tr_s, y_tr)

    combo_results = {
        "FD001": _eval_last_cycle(y_te1, combo_model.predict(combo_pipe.transform(X_te1))),
        "FD003": _eval_last_cycle(y_te3, combo_model.predict(combo_pipe.transform(X_te3))),
    }

    report = {
        "rul_max": RUL_MAX,
        "n_features": len(fcols),
        "fd001_only_model": fd001_only_results,
        "fd001_plus_fd003_model": combo_results,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Last-Cycle Test Comparison (100 engines each, RUL_MAX=125) ===")
    print(f"FD001-only -> FD001: MAE={fd001_only_results['FD001']['mae']}, RMSE={fd001_only_results['FD001']['rmse']}, Over={fd001_only_results['FD001']['over_predicted']}")
    print(f"FD001-only -> FD003: MAE={fd001_only_results['FD003']['mae']}, RMSE={fd001_only_results['FD003']['rmse']}, Over={fd001_only_results['FD003']['over_predicted']}")
    print(f"FD001+003  -> FD001: MAE={combo_results['FD001']['mae']}, RMSE={combo_results['FD001']['rmse']}, Over={combo_results['FD001']['over_predicted']}")
    print(f"FD001+003  -> FD003: MAE={combo_results['FD003']['mae']}, RMSE={combo_results['FD003']['rmse']}, Over={combo_results['FD003']['over_predicted']}")
    print(f"\nSaved: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
