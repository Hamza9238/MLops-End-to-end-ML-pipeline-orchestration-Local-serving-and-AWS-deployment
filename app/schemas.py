from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class HousingFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    MedInc: float = Field(..., gt=0.0, le=50.0)
    HouseAge: float = Field(..., ge=0.0, le=100.0)
    AveRooms: float = Field(..., gt=0.0, le=200.0)
    AveBedrms: float = Field(..., gt=0.0, le=50.0)
    Population: float = Field(..., gt=0.0, le=50000.0)
    AveOccup: float = Field(..., gt=0.0, le=2000.0)
    Latitude: float = Field(..., ge=32.0, le=42.5)
    Longitude: float = Field(..., ge=-125.0, le=-114.0)


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: List[HousingFeatures] = Field(..., min_length=1, max_length=50)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class PredictResponse(BaseModel):
    predicted_median_value: float
    model_version: str
    latency_ms: float
    inference_source: str


class BatchSummary(BaseModel):
    count: int
    mean: float
    min: float
    max: float


class BatchPredictResponse(BaseModel):
    predictions: List[float]
    summary: BatchSummary
    model_version: str
    latency_ms: float
    inference_source: str


class ModelInfoResponse(BaseModel):
    model_version: str
    model_family: str
    feature_names: List[str]
    rmse: float
    mae: float
    r2: float
    trained_at: str
    promoted_at: Optional[str] = None


class StatsResponse(BaseModel):
    total_predictions_served: int
    mean_latency_ms: float
    latest_batch_stats: Optional[Dict[str, Any]] = None


class ReloadResponse(BaseModel):
    status: str
    previous_model_version: str
    new_model_version: str
    reloaded_at: str
