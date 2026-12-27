import { NextResponse } from "next/server";
import nasaData from "@/data/nasa_fd001.json";
import mlopsData from "@/data/mlops_metrics.json";
import { getEngineInference, EngineUnit } from "@/lib/predictx-engine";

export async function POST(request: Request) {
  const body = await request.json().catch(() => null);
  const unit = (nasaData.fleet as EngineUnit[]).find((u) => u.unitId === Number(body?.unit_id));
  if (!unit) return NextResponse.json({ error: "Unknown unit_id (1-100)" }, { status: 404 });
  const row = body.cycle ? unit.trajectory.find((t) => t.c === Number(body.cycle)) : unit.latest;
  if (!row) return NextResponse.json({ error: "Cycle not observed for this unit" }, { status: 404 });
  const r = getEngineInference(unit.unitId, row);
  return NextResponse.json({
    unit_id: unit.unitId,
    cycle: row.c,
    failure_probability: r.failureProbability,
    risk_level: r.riskLevel,
    alert_flag: r.alertFlag,
    predicted_rul: r.predictedRul,
    anomaly_score: r.anomalyScore,
    is_anomaly: r.isAnomaly,
    threshold_used: mlopsData.champion.threshold,
    mode: "precomputed",
    top_shap_drivers: r.shapDrivers,
  });
}
