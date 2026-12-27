import { NextResponse } from "next/server";
import nasaData from "@/data/nasa_fd001.json";
import mlopsData from "@/data/mlops_metrics.json";
import { computeEngineInference, EngineUnit } from "@/lib/predictx-engine";

const BACKEND_API_URL = (process.env.BACKEND_API_URL || process.env.NEXT_PUBLIC_API_URL || "").replace(/\/$/, "");

export async function POST(request: Request) {
  try {
    const body = await request.json();

    // Proxy to live FastAPI backend when configured
    if (BACKEND_API_URL && Array.isArray(body.cycles) && body.cycles.length > 0) {
      const upstream = await fetch(`${BACKEND_API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          unit_id: Number(body.unit_id ?? 31),
          cycles: body.cycles,
        }),
        cache: "no-store",
      });
      if (!upstream.ok) {
        return NextResponse.json(
          { error: `Backend inference failed (HTTP ${upstream.status})` },
          { status: upstream.status }
        );
      }
      const data = await upstream.json();
      return NextResponse.json({ ...data, mode: "live_backend" });
    }

    const unitId = Number(body.unit_id ?? 31);
    const fleet = nasaData.fleet as EngineUnit[];
    const unit = fleet.find((u) => u.unitId === unitId) ?? fleet[0];
    const cycle = body.cycle
      ? unit.trajectory.find((t) => t.c >= Number(body.cycle)) ?? unit.latest
      : unit.latest;

    const result = computeEngineInference(
      cycle,
      unit.totalCycles,
      body.perturbations
    );

    return NextResponse.json({
      unit_id: unit.unitId,
      cycle: cycle.c,
      window_length: unit.totalCycles,
      failure_probability: result.failureProbability,
      risk_level: result.riskLevel,
      alert_flag: result.alertFlag,
      predicted_label: result.predictedLabel,
      predicted_rul: result.predictedRul,
      anomaly_score: result.anomalyScore,
      is_anomaly: result.isAnomaly,
      threshold_used: mlopsData.champion.threshold,
      model_name: "demo_sensor_heuristic",
      model_version: "demo-no-leak",
      mode: "serverless_demo",
      latency_ms: result.latencyMs,
      top_shap_drivers: result.shapDrivers.slice(0, 5),
    });
  } catch {
    return NextResponse.json({ error: "Invalid prediction payload" }, { status: 400 });
  }
}
