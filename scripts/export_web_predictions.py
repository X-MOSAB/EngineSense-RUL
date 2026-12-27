"""Precompute real model outputs for every FD001 test cycle, for the web app.
All features are causal, so a row computed on the full trajectory equals the prefix-only result."""
import json, sys, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from src.anomaly import AnomalyDetectionService
from src.data.loader import load_cmapss_fd001
from src.features import build_causal_features
from src.inference import PredictiveMaintenanceService
from src.rul import RULPredictionService

_, test, _ = load_cmapss_fd001(ROOT / "data/raw")
clf, rul, ano = (C(ROOT / "models") for C in (PredictiveMaintenanceService, RULPredictionService, AnomalyDetectionService))
for s in (clf, rul, ano): s.load()

def feats(s, g):
    return build_causal_features(g, s.active_sensors, s.rolling_windows, s.ema_spans, s.fft_window, s.feature_groups)

units = {}
for uid, g in test.groupby("unit_id"):
    g = g.sort_values("cycle").reset_index(drop=True)
    F = feats(clf, g)[clf.feature_cols]
    X = clf.pipeline.transform(F.to_numpy(float))
    p = clf.model.predict_proba(X)[:, 1]
    r = np.clip(rul.model.predict(rul.pipeline.transform(feats(rul, g)[rul.feature_cols].to_numpy(float))), 0, None)
    raw = -ano.model.decision_function(ano.pipeline.transform(g[ano.active_sensors].to_numpy(float)))
    a = np.clip((raw - ano.score_min) / max(ano.score_max - ano.score_min, 1e-6), 0, 1)
    C = X * clf.model.coef_[0]  # exact linear SHAP (zero background in scaled space)
    top = [[[clf.feature_cols[j], round(float(F.iat[i, j]), 4), round(float(C[i, j]), 3)]
            for j in np.argsort(-np.abs(C[i]))[:5]] for i in range(len(g))]
    units[int(uid)] = {"p": [round(float(v), 6) for v in p], "r": [round(float(v), 2) for v in r],
                       "a": [round(float(v), 4) for v in a], "s": top}
out = ROOT / "web/src/data/predictions.json"
out.write_text(json.dumps(units, separators=(",", ":")))

u = units[31]
print("engine 31 @196:", u["p"][195], u["r"][195], u["a"][195])
rec = test[test.unit_id == 31].drop(columns=["rul", "label", "unit_id"]).to_dict("records")
for n in (171, 196):  # parity with the serving code
    assert abs(clf.predict_window(31, rec[:n])["failure_probability"] - u["p"][n-1]) < 1e-5
    assert abs(rul.predict_window(31, rec[:n])["predicted_rul_cycles"] - u["r"][n-1]) < 0.02
    assert abs(ano.detect_window(31, rec[:n])["anomaly_score"] - u["a"][n-1]) < 1e-3
print("parity OK; size", out.stat().st_size)
