import { NextResponse } from "next/server";
import mlopsData from "@/data/mlops_metrics.json";

export async function GET() {
  return NextResponse.json({
    status: "ok",
    mode: "precomputed",
    model_name: mlopsData.champion.model_name,
    data_version: mlopsData.champion.data_version,
  });
}
