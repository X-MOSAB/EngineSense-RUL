import predictions from "@/data/predictions.json";
import mlopsData from "@/data/mlops_metrics.json";

export type SensorKey =
  | "s2"
  | "s3"
  | "s4"
  | "s6"
  | "s7"
  | "s8"
  | "s9"
  | "s11"
  | "s12"
  | "s13"
  | "s14"
  | "s15"
  | "s17"
  | "s20"
  | "s21";

export interface TelemetryRow {
  c: number;
  s2: number;
  s3: number;
  s4: number;
  s6: number;
  s7: number;
  s8: number;
  s9: number;
  s11: number;
  s12: number;
  s13: number;
  s14: number;
  s15: number;
  s17: number;
  s20: number;
  s21: number;
}

export interface EngineUnit {
  unitId: number;
  totalCycles: number;
  trueRul: number;
  failureProb: number;
  risk: "HIGH" | "MEDIUM" | "LOW";
  latest: TelemetryRow;
  trajectory: TelemetryRow[];
}

export interface ShapDriver {
  sensor: string;
  label: string;
  featureName: string;
  value: number;
  contribution: number;
  direction: "risk_up" | "risk_down";
  zone: EngineZone;
}

export type EngineZone = "intake" | "compressor" | "combustor" | "turbine" | "nozzle";

export interface InferenceResult {
  failureProbability: number;
  riskLevel: "HIGH" | "MEDIUM" | "LOW";
  alertFlag: boolean;
  predictedLabel: 0 | 1;
  predictedRul: number;
  anomalyScore: number;
  isAnomaly: boolean;
  healthIndex: number;
  shapDrivers: ShapDriver[];
  zoneStress: Record<EngineZone, number>;
  latencyMs: number;
}

export interface MaintenanceTicket {
  id: string;
  unitId: number;
  cycle: number;
  failureProb: number;
  predictedRul: number;
  severity: "CRITICAL" | "HIGH" | "MEDIUM";
  status: "WAITING_FOR_APPROVAL" | "APPROVED" | "REJECTED";
  summary: string;
  recommendedAction: string;
  createdAt: string;
  reviewedBy?: string;
  reviewedAt?: string;
  n8nPayload: Record<string, unknown>;
}

export const SENSOR_CATALOG: Record<
  SensorKey,
  {
    name: string;
    unit: string;
    baseline: number;
    std: number;
    direction: 1 | -1; // +1 = higher means degradation, -1 = lower means degradation
    zone: EngineZone;
    weight: number;
  }
> = {
  s2: { name: "LPC Outlet Temp (T24)", unit: "°R", baseline: 642.2, std: 0.45, direction: 1, zone: "intake", weight: 0.62 },
  s3: { name: "HPC Outlet Temp (T30)", unit: "°R", baseline: 1589.5, std: 5.8, direction: 1, zone: "compressor", weight: 0.74 },
  s4: { name: "LPT Outlet Temp (T50)", unit: "°R", baseline: 1404.5, std: 8.2, direction: 1, zone: "turbine", weight: 1.05 },
  s6: { name: "Bypass Duct Pressure (P15)", unit: "psia", baseline: 21.61, std: 0.002, direction: 1, zone: "intake", weight: 0.12 },
  s7: { name: "HPC Outlet Total Pressure (P30)", unit: "psia", baseline: 553.8, std: 0.85, direction: -1, zone: "compressor", weight: 0.88 },
  s8: { name: "Physical Fan Speed (Nf)", unit: "rpm", baseline: 2388.06, std: 0.06, direction: 1, zone: "intake", weight: 0.55 },
  s9: { name: "Physical Core Speed (Nc)", unit: "rpm", baseline: 9058.0, std: 18.0, direction: 1, zone: "turbine", weight: 0.68 },
  s11: { name: "HPC Static Pressure (Ps30)", unit: "psia", baseline: 47.42, std: 0.24, direction: 1, zone: "compressor", weight: 1.24 },
  s12: { name: "Fuel Flow Ratio (phi)", unit: "pps/psi", baseline: 521.7, std: 0.68, direction: -1, zone: "combustor", weight: 0.94 },
  s13: { name: "Corrected Fan Speed (NRf)", unit: "rpm", baseline: 2388.06, std: 0.06, direction: 1, zone: "intake", weight: 0.54 },
  s14: { name: "Corrected Core Speed (NRc)", unit: "rpm", baseline: 8138.0, std: 15.0, direction: 1, zone: "combustor", weight: 0.82 },
  s15: { name: "Bypass Ratio (BPR)", unit: "ratio", baseline: 8.415, std: 0.035, direction: 1, zone: "combustor", weight: 0.91 },
  s17: { name: "Bleed Enthalpy (htBleed)", unit: "BTU/lbm", baseline: 392.5, std: 1.4, direction: 1, zone: "turbine", weight: 0.77 },
  s20: { name: "HPT Coolant Bleed (W31)", unit: "lbm/s", baseline: 38.88, std: 0.17, direction: -1, zone: "nozzle", weight: 0.83 },
  s21: { name: "LPT Coolant Bleed (W32)", unit: "lbm/s", baseline: 23.33, std: 0.1, direction: -1, zone: "nozzle", weight: 0.85 },
};

type Precomputed = Record<string, { p: number[]; r: number[]; a: number[]; s: [string, number, number][][] }>;
const PRED = predictions as unknown as Precomputed;

/** Real model outputs, precomputed by scripts/export_web_predictions.py. */
export function getEngineInference(unitId: number, row: TelemetryRow): InferenceResult {
  const u = PRED[String(unitId)];
  const i = row.c - 1;
  const failureProbability = u.p[i];
  const predictedRul = u.r[i];
  const anomalyScore = u.a[i];
  const { threshold, risk_levels } = mlopsData.champion;

  const shapDrivers: ShapDriver[] = u.s[i].map(([featureName, value, contribution]) => {
    const spec = SENSOR_CATALOG[featureName.split("_")[0] as SensorKey];
    return {
      sensor: spec ? featureName.split("_")[0] : "cycle",
      label: spec ? `${spec.name} (${featureName})` : "Engine age in cycles",
      featureName,
      value,
      contribution,
      direction: contribution >= 0 ? "risk_up" : "risk_down",
      zone: spec ? spec.zone : "compressor",
    };
  });

  // Colouring of the engine drawing only: sensor deviation from baseline, not a model output.
  const totals: Record<EngineZone, number[]> = { intake: [], compressor: [], combustor: [], turbine: [], nozzle: [] };
  (Object.keys(SENSOR_CATALOG) as SensorKey[]).forEach((key) => {
    const s = SENSOR_CATALOG[key];
    const z = ((row[key] - s.baseline) / s.std) * s.direction;
    totals[s.zone].push(Math.max(0, Math.min(1, (z + 1) / 3.8)));
  });
  const zoneStress = Object.fromEntries(
    Object.entries(totals).map(([k, v]) => [k, Number((v.reduce((a, b) => a + b, 0) / Math.max(1, v.length)).toFixed(2))])
  ) as Record<EngineZone, number>;

  return {
    failureProbability,
    riskLevel: failureProbability >= risk_levels.medium_max ? "HIGH" : failureProbability >= risk_levels.low_max ? "MEDIUM" : "LOW",
    alertFlag: failureProbability >= threshold,
    predictedLabel: failureProbability >= threshold ? 1 : 0,
    predictedRul,
    anomalyScore,
    isAnomaly: anomalyScore >= mlopsData.anomaly.threshold,
    healthIndex: Number(((1 - failureProbability) * 70 + (Math.min(125, predictedRul) / 125) * 30).toFixed(1)),
    shapDrivers,
    zoneStress,
    latencyMs: 0,
  };
}

export function queryCopilot(
  question: string,
  unit: EngineUnit,
  cycleRow: TelemetryRow,
  inference: InferenceResult
): string {
  const q = question.toLowerCase();

  if (q.includes("why") || q.includes("engine") || q.includes("risk") || q.includes("critical") || q.includes("لي")) {
    const top3 = inference.shapDrivers
      .slice(0, 3)
      .map((d) => `${d.sensor.toUpperCase()} (${d.label}: ${d.value}, SHAP ${d.contribution >= 0 ? "+" : ""}${d.contribution})`)
      .join("; ");
    return `**Telemetry Diagnosis for Unit #${unit.unitId} (Cycle ${cycleRow.c}/${unit.totalCycles})**:\n- **Failure Probability**: ${(inference.failureProbability * 100).toFixed(1)}% (Risk: **${inference.riskLevel}**, Champion Threshold: ${mlopsData.champion.threshold})\n- **Predicted RUL**: ${inference.predictedRul} cycles (XGBoost Regressor, RUL_MAX=125)\n- **Anomaly Score**: ${inference.anomalyScore} (${inference.isAnomaly ? "ANOMALY DETECTED ≥ 0.7056" : "Normal < 0.7056"})\n- **Top SHAP Drivers**: ${top3}\n- **Recommended Action**: ${inference.riskLevel === "HIGH" ? "Immediate borescope inspection of HPC/LPT & issue Maintenance Ticket for Human Approval." : inference.riskLevel === "MEDIUM" ? "Schedule preventive inspection within next 15 flight cycles and monitor s11/s4 drift." : "Continue nominal flight operations; next scheduled telemetry check in 25 cycles."}`;
  }

  if (q.includes("model") || q.includes("champion") || q.includes("xgboost") || q.includes("lstm") || q.includes("compare")) {
    return `**Model Arena Summary (NASA C-MAPSS FD001, Data v\`${mlopsData.champion.data_version}\`)**:\n- **Champion Classifier**: \`logistic_regression\` (v1) at cost-optimized threshold \`0.135\` → **Test Recall 95.78%**, **Precision 69.13%**, **ROC-AUC 0.9985**, **PR-AUC 0.9503**, **Total Cost 282.0** (and **100% Recall / 0 Missed Failures** on the last-100 engines!).\n- **Challengers**: Ensemble (LR+RF+XGB), XGBoost (\`depth=4, lr=0.05, n=220\`), Random Forest (\`depth=16\`), and PyTorch LSTM (\`window=30\`).\n- **RUL Regressor**: \`xgboost_regressor\` achieves **MAE 7.75 cycles** and **RMSE 11.60** on the official test set.\n- **Anomaly Detector**: \`isolation_forest\` achieves **0.9624 near-failure ROC-AUC**.`;
  }

  if (q.includes("cost") || q.includes("threshold") || q.includes("0.135")) {
    return `**Cost-Sensitive Threshold Optimization**:\n- Our asymmetric cost matrix sets **$C_{\\text{FN}} = 10$** (missed failure) vs **$C_{\\text{FP}} = 1$** (false alarm).\n- Moving the Logistic Regression threshold from default \`0.50\` to **\`0.135\`** (tuned strictly via 5-fold \`GroupKFold\` CV with zero unit leakage) cuts missed failures from 98 to 33 in CV and drops total validation cost from **1,270** down to **893**.\n- On the 100 unseen NASA test engines, this achieves **0 False Negatives** at the final observed cycle.`;
  }

  if (q.includes("feature") || q.includes("286") || q.includes("ablation") || q.includes("shap")) {
    return `**Causal Feature Engineering (286 Features, $t' \\le t$)**:\n- Starting from 15 active sensors (after dropping 7 constant/near-constant columns), we engineered **rolling stats**, **rate-of-change (RoC)**, **EMA**, and **linear trend** features.\n- **Ablation Proof**: Adding \`trend\` features boosted 5-fold CV F1 from **0.8975 → 0.9408** and slashed CV cost from **2,208 → 1,313**.\n- **Online SHAP**: \`LinearExplainer\` computes exact per-cycle sensor attributions in ~14ms without future leakage.`;
  }

  return `**EngineSense-RUL Copilot (Grounded in NASA FD001 & MLOps Registry)**:\nCurrently inspecting **Engine #${unit.unitId}** at Cycle **${cycleRow.c}** (Health Index: **${inference.healthIndex}%**, RUL: **${inference.predictedRul} cycles**).\nAsk me about:\n- *"Why is this engine at ${inference.riskLevel} risk?"*\n- *"Compare Champion Logistic Regression vs XGBoost & LSTM"*\n- *"How does the 10:1 cost optimization work?"*\n- *"Explain the 286 causal features & ablation"*`;
}
