import { NextResponse } from "next/server";
import mlopsData from "@/data/mlops_metrics.json";

const BACKEND_API_URL = (process.env.BACKEND_API_URL || process.env.NEXT_PUBLIC_API_URL || "").replace(/\/$/, "");

export async function GET() {
  if (BACKEND_API_URL) {
    try {
      const res = await fetch(`${BACKEND_API_URL}/health`, { cache: "no-store" });
      if (res.ok) {
        const upstream = await res.json();
        return NextResponse.json({
          ...upstream,
          mode: "live_backend",
          backend_url: BACKEND_API_URL,
          timestamp: new Date().toISOString(),
        });
      }
      return NextResponse.json(
        {
          status: "degraded",
          mode: "live_backend",
          model_loaded: false,
          error: `Upstream returned HTTP ${res.status}`,
          timestamp: new Date().toISOString(),
        },
        { status: 502 }
      );
    } catch {
      return NextResponse.json(
        {
          status: "offline",
          mode: "live_backend",
          model_loaded: false,
          error: "Unable to reach configured FastAPI backend",
          timestamp: new Date().toISOString(),
        },
        { status: 503 }
      );
    }
  }

  return NextResponse.json({
    status: "ok",
    mode: "serverless_demo",
    service: "EngineSense-RUL Serverless Demo API",
    model_loaded: false,
    model_name: mlopsData.champion.model_name,
    model_version: mlopsData.champion.model_version,
    dataset_id: mlopsData.champion.dataset_id,
    data_version: mlopsData.champion.data_version,
    threshold: mlopsData.champion.threshold,
    rul_model: mlopsData.rul.model_name,
    anomaly_model: mlopsData.anomaly.model_name,
    note: "No BACKEND_API_URL configured; serving sensor-only demo inference.",
    timestamp: new Date().toISOString(),
  });
}
