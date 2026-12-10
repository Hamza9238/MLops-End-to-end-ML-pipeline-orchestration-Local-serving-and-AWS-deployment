from __future__ import annotations

import base64
import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict

logger = logging.getLogger()
logger.setLevel(logging.INFO)

REQUIRED_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


def build_response(status_code: int, body: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }


def extract_payload(event: Dict[str, Any]) -> Dict[str, Any]:
    if "body" in event and event["body"] is not None:
        raw_body = event["body"]
        if event.get("isBase64Encoded"):
            raw_body = base64.b64decode(raw_body).decode("utf-8")
        if isinstance(raw_body, str):
            data = json.loads(raw_body)
        elif isinstance(raw_body, dict):
            data = raw_body
        else:
            raise ValueError("Request body must be a JSON object.")
    elif isinstance(event, dict):
        data = event
    else:
        raise ValueError("Invalid event format.")

    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")
    return data


def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    ec2_api_url = os.environ.get("EC2_API_URL", "").strip().rstrip("/")
    if not ec2_api_url:
        logger.error("EC2_API_URL environment variable is not configured.")
        return build_response(500, {"error": "EC2_API_URL environment variable is not configured."})

    try:
        payload = extract_payload(event)
    except (ValueError, json.JSONDecodeError) as exc:
        logger.warning("Invalid JSON payload: %s", exc)
        return build_response(400, {"error": f"Invalid JSON body: {exc}"})

    missing_keys = [key for key in REQUIRED_FEATURES if key not in payload or payload[key] is None]
    if missing_keys:
        logger.warning("Validation failed, missing keys: %s", missing_keys)
        return build_response(
            400,
            {
                "error": "Missing required housing feature keys.",
                "missing_keys": missing_keys,
                "required_keys": REQUIRED_FEATURES,
            },
        )

    target_url = f"{ec2_api_url}/predict"
    encoded_body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        target_url,
        data=encoded_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            upstream_status = resp.getcode()
            upstream_body = json.loads(resp.read().decode("utf-8"))
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.info(
            "Proxy success status=%d round_trip_latency_ms=%.2f target=%s",
            upstream_status,
            latency_ms,
            target_url,
        )
        return build_response(
            upstream_status,
            {
                "prediction": upstream_body,
                "proxy_metadata": {
                    "upstream_status": upstream_status,
                    "round_trip_latency_ms": latency_ms,
                    "target_url": target_url,
                },
            },
        )
    except urllib.error.HTTPError as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        raw_err = exc.read().decode("utf-8", errors="replace")
        try:
            err_body: Any = json.loads(raw_err)
        except json.JSONDecodeError:
            err_body = raw_err
        logger.warning(
            "Upstream HTTP error status=%d round_trip_latency_ms=%.2f body=%s",
            exc.code,
            latency_ms,
            raw_err,
        )
        return build_response(
            exc.code,
            {
                "error": "Upstream FastAPI returned an error.",
                "upstream_detail": err_body,
                "proxy_metadata": {
                    "upstream_status": exc.code,
                    "round_trip_latency_ms": latency_ms,
                },
            },
        )
    except urllib.error.URLError as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.error(
            "Failed to reach upstream EC2 API round_trip_latency_ms=%.2f reason=%s",
            latency_ms,
            exc.reason,
        )
        return build_response(
            502,
            {
                "error": f"Failed to reach upstream EC2 API: {exc.reason}",
                "proxy_metadata": {"round_trip_latency_ms": latency_ms},
            },
        )
