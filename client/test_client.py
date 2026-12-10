from __future__ import annotations

import argparse
import sys
import time
from typing import Any, Dict, List, Tuple

import httpx

VALID_PAYLOADS: List[Dict[str, float]] = [
    {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.984127,
        "AveBedrms": 1.02381,
        "Population": 322.0,
        "AveOccup": 2.555556,
        "Latitude": 37.88,
        "Longitude": -122.23,
    },
    {
        "MedInc": 3.8462,
        "HouseAge": 52.0,
        "AveRooms": 6.281853,
        "AveBedrms": 1.081081,
        "Population": 565.0,
        "AveOccup": 2.181467,
        "Latitude": 37.85,
        "Longitude": -122.25,
    },
    {
        "MedInc": 5.6431,
        "HouseAge": 52.0,
        "AveRooms": 5.817352,
        "AveBedrms": 1.073059,
        "Population": 558.0,
        "AveOccup": 2.547945,
        "Latitude": 37.85,
        "Longitude": -122.25,
    },
]

INVALID_PAYLOAD: Dict[str, float] = {
    "MedInc": -1.5,
    "HouseAge": 30.0,
    "AveRooms": 5.0,
    "AveBedrms": 1.0,
    "Population": 500.0,
    "AveOccup": 2.5,
    "Latitude": 37.85,
    "Longitude": -122.25,
}


def run_check(
    client: httpx.Client,
    name: str,
    method: str,
    path: str,
    expected_status: int,
    payload: Dict[str, Any] | None = None,
) -> Tuple[bool, str, int, float, str]:
    start = time.perf_counter()
    resp = client.request(method, path, json=payload)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    passed = resp.status_code == expected_status
    detail = ""
    try:
        body = resp.json()
        if path == "/predict" and resp.status_code == 200:
            detail = (
                f"val={body.get('predicted_median_value')}, "
                f"v={body.get('model_version')}, src={body.get('inference_source')}"
            )
        elif path == "/predict/batch" and resp.status_code == 200:
            summary = body.get("summary", {})
            detail = f"count={summary.get('count')}, mean={summary.get('mean')}"
        elif path == "/health" and resp.status_code == 200:
            detail = f"loaded={body.get('model_loaded')}, v={body.get('model_version')}"
        elif path == "/model/info" and resp.status_code == 200:
            detail = f"{body.get('model_family')} v{body.get('model_version')} R2={body.get('r2')}"
        elif path == "/stats" and resp.status_code == 200:
            detail = (
                f"served={body.get('total_predictions_served')}, "
                f"mean_ms={body.get('mean_latency_ms')}"
            )
        elif path == "/model/reload" and resp.status_code == 200:
            detail = f"{body.get('previous_model_version')} -> {body.get('new_model_version')}"
        elif resp.status_code == 422:
            detail = "validation rejected as expected"
    except ValueError:
        detail = resp.text[:80]

    return passed, name, resp.status_code, latency_ms, detail


def run_suite(base_url: str) -> int:
    url = base_url.rstrip("/")
    checks = [
        ("GET /health", "GET", "/health", 200, None),
        ("GET /model/info", "GET", "/model/info", 200, None),
        ("POST /predict (valid #1)", "POST", "/predict", 200, VALID_PAYLOADS[0]),
        ("POST /predict (valid #2)", "POST", "/predict", 200, VALID_PAYLOADS[1]),
        ("POST /predict (valid #3)", "POST", "/predict", 200, VALID_PAYLOADS[2]),
        ("POST /predict (invalid 422)", "POST", "/predict", 422, INVALID_PAYLOAD),
        (
            "POST /predict/batch (3 records)",
            "POST",
            "/predict/batch",
            200,
            {"records": VALID_PAYLOADS},
        ),
        ("GET /stats", "GET", "/stats", 200, None),
        ("POST /model/reload", "POST", "/model/reload", 200, None),
    ]

    print(f"Target Base URL: {url}")
    print("-" * 96)
    print(f"{'Result':<8} {'Test Case':<32} {'Status':<8} {'Latency (ms)':<14} {'Details'}")
    print("-" * 96)

    failures = 0
    with httpx.Client(base_url=url, timeout=30.0) as client:
        for name, method, path, expected, payload in checks:
            try:
                passed, label, status, latency_ms, detail = run_check(
                    client, name, method, path, expected, payload
                )
            except httpx.RequestError as exc:
                passed, label, status, latency_ms, detail = (
                    False,
                    name,
                    0,
                    0.0,
                    str(exc),
                )
            tag = "PASS" if passed else "FAIL"
            if not passed:
                failures += 1
            print(f"{tag:<8} {label:<32} {status:<8} {latency_ms:<14.2f} {detail}")

    print("-" * 96)
    total = len(checks)
    print(f"Summary: {total - failures}/{total} passed")
    return 0 if failures == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated verification client for the PropVal FastAPI service."
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8000",
        help="Target FastAPI base URL (default: http://127.0.0.1:8000).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_suite(args.base_url))
