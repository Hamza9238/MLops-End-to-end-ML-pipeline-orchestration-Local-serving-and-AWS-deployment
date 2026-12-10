from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException

from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    BatchSummary,
    HealthResponse,
    HousingFeatures,
    ModelInfoResponse,
    PredictResponse,
    ReloadResponse,
    StatsResponse,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("propval.api")

FEATURE_ORDER = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


class ModelServiceState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.model: Any = None
        self.metadata: Dict[str, Any] = {}
        self.model_loaded: bool = False
        self.startup_time: str = datetime.now(timezone.utc).isoformat()
        self.sagemaker_client: Any = None

        self.model_path = Path(os.getenv("MODEL_PATH", "artifacts/champion/model.joblib"))
        self.metadata_path = Path(os.getenv("METADATA_PATH", "artifacts/champion/metrics.json"))
        self.batch_stats_path = Path(os.getenv("BATCH_STATS_PATH", "artifacts/batch_stats.json"))
        self.prediction_log_path = Path(
            os.getenv("PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl")
        )
        self.inference_mode = os.getenv("INFERENCE_MODE", "local").strip().lower()
        self.sagemaker_endpoint_name = os.getenv("SAGEMAKER_ENDPOINT_NAME", "").strip()
        self.aws_region = os.getenv("AWS_REGION", "us-east-1").strip()

    def load_artifacts(self) -> None:
        if self.inference_mode not in {"local", "sagemaker"}:
            raise ValueError(
                f"Invalid INFERENCE_MODE '{self.inference_mode}'. Must be 'local' or 'sagemaker'."
            )

        if not self.metadata_path.exists():
            logger.error("Champion metadata file not found: %s", self.metadata_path)
            raise FileNotFoundError(f"Champion metadata file not found: {self.metadata_path}")

        loaded_metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

        loaded_model = None
        if self.inference_mode == "local":
            if not self.model_path.exists():
                logger.error("Champion model file not found: %s", self.model_path)
                raise FileNotFoundError(f"Champion model file not found: {self.model_path}")
            loaded_model = joblib.load(self.model_path)
        else:
            if not self.sagemaker_endpoint_name:
                raise ValueError(
                    "SAGEMAKER_ENDPOINT_NAME must be set when INFERENCE_MODE=sagemaker."
                )
            import boto3

            self.sagemaker_client = boto3.client(
                "sagemaker-runtime",
                region_name=self.aws_region,
            )
            if self.model_path.exists():
                loaded_model = joblib.load(self.model_path)

        with self.lock:
            self.model = loaded_model
            self.metadata = loaded_metadata
            self.model_loaded = True

        logger.info(
            "Loaded champion v%s (%s) in '%s' mode.",
            self.metadata.get("model_version", "unknown"),
            self.metadata.get("model_family", "unknown"),
            self.inference_mode,
        )

    def predict_records(self, records: List[Dict[str, float]]) -> tuple[List[float], str]:
        if self.inference_mode == "sagemaker":
            payload = json.dumps({"instances": records}).encode("utf-8")
            response = self.sagemaker_client.invoke_endpoint(
                EndpointName=self.sagemaker_endpoint_name,
                ContentType="application/json",
                Body=payload,
            )
            body = json.loads(response["Body"].read().decode("utf-8"))
            if isinstance(body, dict) and "predictions" in body:
                preds = [float(x) for x in body["predictions"]]
            elif isinstance(body, list):
                preds = [float(x) for x in body]
            else:
                raise RuntimeError(f"Unexpected SageMaker response format: {body}")
            return preds, "sagemaker"

        with self.lock:
            model = self.model
        if model is None:
            raise RuntimeError("Model is not loaded.")

        df = pd.DataFrame(records, columns=FEATURE_ORDER)
        preds = [float(x) for x in model.predict(df)]
        return preds, "local"

    def append_audit_log(self, entry: Dict[str, Any]) -> None:
        self.prediction_log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry) + "\n"
        with self.log_lock:
            with self.prediction_log_path.open("a", encoding="utf-8") as fp:
                fp.write(line)

    def read_serving_stats(self) -> tuple[int, float]:
        if not self.prediction_log_path.exists():
            return 0, 0.0

        total_predictions = 0
        latencies: List[float] = []
        with self.log_lock:
            lines = self.prediction_log_path.read_text(encoding="utf-8").splitlines()

        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("timestamp", "") < self.startup_time:
                continue
            total_predictions += int(record.get("batch_size", 1))
            if "latency_ms" in record:
                latencies.append(float(record["latency_ms"]))

        mean_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        return total_predictions, mean_latency

    def read_batch_stats(self) -> Optional[Dict[str, Any]]:
        if not self.batch_stats_path.exists():
            return None
        try:
            return json.loads(self.batch_stats_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None


state = ModelServiceState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.load_artifacts()
    yield


app = FastAPI(
    title="PropVal Analytics Valuation API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    with state.lock:
        version = str(state.metadata.get("model_version", "unknown"))
        loaded = state.model_loaded
    return HealthResponse(
        status="ok",
        model_loaded=loaded,
        model_version=version,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(
    payload: HousingFeatures,
    background_tasks: BackgroundTasks,
) -> PredictResponse:
    start = time.perf_counter()
    try:
        preds, source = state.predict_records([payload.model_dump()])
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    predicted_value = round(preds[0], 4)

    with state.lock:
        version = str(state.metadata.get("model_version", "unknown"))

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": "/predict",
        "model_version": version,
        "latency_ms": latency_ms,
        "predicted_value": predicted_value,
        "batch_size": 1,
        "inference_source": source,
    }
    background_tasks.add_task(state.append_audit_log, log_entry)

    return PredictResponse(
        predicted_median_value=predicted_value,
        model_version=version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(
    payload: BatchPredictRequest,
    background_tasks: BackgroundTasks,
) -> BatchPredictResponse:
    start = time.perf_counter()
    records = [item.model_dump() for item in payload.records]
    try:
        preds, source = state.predict_records(records)
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    rounded_preds = [round(p, 4) for p in preds]
    summary = BatchSummary(
        count=len(rounded_preds),
        mean=round(sum(rounded_preds) / len(rounded_preds), 4),
        min=round(min(rounded_preds), 4),
        max=round(max(rounded_preds), 4),
    )

    with state.lock:
        version = str(state.metadata.get("model_version", "unknown"))

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": "/predict/batch",
        "model_version": version,
        "latency_ms": latency_ms,
        "batch_size": len(rounded_preds),
        "inference_source": source,
    }
    background_tasks.add_task(state.append_audit_log, log_entry)

    return BatchPredictResponse(
        predictions=rounded_preds,
        summary=summary,
        model_version=version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    with state.lock:
        meta = dict(state.metadata)
    return ModelInfoResponse(
        model_version=str(meta["model_version"]),
        model_family=str(meta["model_family"]),
        feature_names=list(meta.get("feature_names", FEATURE_ORDER)),
        rmse=float(meta["rmse"]),
        mae=float(meta["mae"]),
        r2=float(meta["r2"]),
        trained_at=str(meta["trained_at"]),
        promoted_at=str(meta.get("promoted_at", meta["trained_at"])),
    )


@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    total_preds, mean_latency = state.read_serving_stats()
    batch_stats = state.read_batch_stats()
    return StatsResponse(
        total_predictions_served=total_preds,
        mean_latency_ms=mean_latency,
        latest_batch_stats=batch_stats,
    )


@app.post("/model/reload", response_model=ReloadResponse)
def reload_model() -> ReloadResponse:
    with state.lock:
        previous_version = str(state.metadata.get("model_version", "unknown"))

    try:
        state.load_artifacts()
    except Exception as exc:
        logger.exception("Model reload failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    with state.lock:
        new_version = str(state.metadata.get("model_version", "unknown"))

    return ReloadResponse(
        status="reloaded",
        previous_model_version=previous_version,
        new_model_version=new_version,
        reloaded_at=datetime.now(timezone.utc).isoformat(),
    )
