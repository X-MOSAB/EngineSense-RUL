"""Pre-demo smoke test for EngineSense-RUL.

Checks:
1. Threshold consistency across models/champion_metadata.json,
   web/src/data/mlops_metrics.json, README.md, and reports/evaluation_report.md.
2. Optional live FastAPI checks (--api-url http://localhost:8000) for
   /health, /ready, /model-info, /telemetry/summary, /telemetry/predictions,
   /telemetry/sensors, and /cost/analysis.

Usage:
    python scripts/smoke_test.py --offline
    python scripts/smoke_test.py --api-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def check_thresholds() -> tuple[bool, float]:
    champ_path = PROJECT_ROOT / "models" / "champion_metadata.json"
    champ = json.loads(champ_path.read_text(encoding="utf-8"))
    expected = float(champ["threshold"])
    expected_str = f"{expected:.3f}" if len(str(expected).split(".")[-1]) >= 3 else str(expected)

    ok = True
    mlops_path = PROJECT_ROOT / "web" / "src" / "data" / "mlops_metrics.json"
    if mlops_path.exists():
        mlops = json.loads(mlops_path.read_text(encoding="utf-8"))
        web_thr = float(mlops["champion"]["threshold"])
        if abs(web_thr - expected) > 1e-9:
            print(f"[FAIL] web/src/data/mlops_metrics.json threshold={web_thr} != {expected}")
            ok = False
        else:
            print(f"[PASS] web/src/data/mlops_metrics.json threshold={web_thr}")

    for rel in (
        "README.md",
        "reports/evaluation_report.md",
        "reports/final_report.md",
        "reports/mlops_report.md",
        "docs/presentation_slides.md",
    ):
        p = PROJECT_ROOT / rel
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        if expected_str not in text:
            print(f"[FAIL] {rel} does not mention champion threshold {expected_str}")
            ok = False
        else:
            print(f"[PASS] {rel} references {expected_str}")

    return ok, expected


def check_live_api(api_url: str, expected_threshold: float) -> bool:
    base = api_url.rstrip("/")
    ok = True
    endpoints = [
        "/health",
        "/ready",
        "/model-info",
        "/telemetry/summary",
        "/telemetry/predictions",
        "/telemetry/sensors",
        "/cost/analysis",
    ]
    for ep in endpoints:
        url = f"{base}{ep}"
        try:
            r = requests.get(url, timeout=10)
            if r.status_code != 200:
                print(f"[FAIL] GET {ep} -> HTTP {r.status_code}")
                ok = False
                continue
            data = r.json()
            if ep == "/model-info":
                api_thr = float(data.get("threshold", -1))
                if abs(api_thr - expected_threshold) > 1e-9:
                    print(f"[FAIL] GET /model-info threshold={api_thr} != {expected_threshold}")
                    ok = False
                else:
                    print(f"[PASS] GET /model-info (threshold={api_thr})")
            else:
                print(f"[PASS] GET {ep} -> 200 OK")
        except Exception as exc:
            print(f"[FAIL] GET {ep} -> {exc}")
            ok = False
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="EngineSense-RUL pre-demo smoke test")
    parser.add_argument("--api-url", default="http://localhost:8000", help="FastAPI base URL")
    parser.add_argument("--offline", action="store_true", help="Skip live HTTP checks")
    args = parser.parse_args()

    print("=== Threshold & Metadata Parity ===")
    thr_ok, expected = check_thresholds()

    api_ok = True
    if not args.offline:
        print(f"\n=== Live API Checks ({args.api_url}) ===")
        api_ok = check_live_api(args.api_url, expected)

    if thr_ok and api_ok:
        print("\nALL SMOKE CHECKS PASSED.")
        return 0
    print("\nSMOKE CHECKS FAILED.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
