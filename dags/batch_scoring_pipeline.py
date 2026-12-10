from __future__ import annotations

import json
import logging
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from airflow.sdk import dag, get_current_context, task

from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
STAGING_DIR = ARTIFACTS_DIR / "staging"
BATCH_STATS_PATH = ARTIFACTS_DIR / "batch_stats.json"

logger = logging.getLogger(__name__)


def sanitize_run_id(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id).strip("_")


@dag(
    dag_id="batch_scoring_pipeline",
    schedule="0 */6 * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={
        "owner": "propval",
        "retries": 2,
        "retry_delay": timedelta(seconds=30),
    },
    tags=["propval", "batch-scoring", "monitoring"],
)
def batch_scoring_pipeline():
    @task
    def check_inputs_and_model() -> Dict[str, Any]:
        model_path = CHAMPION_DIR / "model.joblib"
        metrics_path = CHAMPION_DIR / "metrics.json"
        scoring_path = DATA_DIR / "incoming_scoring.csv"

        if not model_path.exists():
            raise FileNotFoundError(f"Champion model not found: {model_path}")
        if not metrics_path.exists():
            raise FileNotFoundError(f"Champion metrics not found: {metrics_path}")
        if not scoring_path.exists():
            raise FileNotFoundError(f"Incoming scoring CSV not found: {scoring_path}")

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if "model_version" not in metrics:
            raise ValueError("Champion metrics.json is missing 'model_version'.")

        df_scoring = pd.read_csv(scoring_path)
        validate_dataframe(df_scoring, require_target=False)

        logger.info(
            "Pre-flight checks passed: model v%s, %d incoming records.",
            metrics["model_version"],
            len(df_scoring),
        )
        return {
            "model_path": str(model_path),
            "metrics_path": str(metrics_path),
            "scoring_path": str(scoring_path),
            "model_version": str(metrics["model_version"]),
            "record_count": int(len(df_scoring)),
        }

    @task
    def run_batch_inference(preflight: Dict[str, Any]) -> Dict[str, Any]:
        context = get_current_context()
        raw_run_id = str(context.get("run_id", datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
        safe_run_id = sanitize_run_id(raw_run_id)

        model = joblib.load(preflight["model_path"])
        df_scoring = pd.read_csv(preflight["scoring_path"])
        preds = model.predict(df_scoring[FEATURE_COLUMNS])

        scored_df = df_scoring.copy()
        scored_df["predicted_median_value"] = preds
        scored_df["model_version"] = preflight["model_version"]
        scored_df["scored_at"] = datetime.now(timezone.utc).isoformat()

        STAGING_DIR.mkdir(parents=True, exist_ok=True)
        staged_path = STAGING_DIR / f"batch_{safe_run_id}.csv"
        scored_df.to_csv(staged_path, index=False)

        logger.info(
            "Completed batch inference for %d records -> %s",
            len(scored_df),
            staged_path,
        )
        return {
            "staged_path": str(staged_path),
            "safe_run_id": safe_run_id,
            "model_version": preflight["model_version"],
        }

    @task
    def save_batch_predictions(inference_info: Dict[str, Any]) -> str:
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        dest_path = PREDICTIONS_DIR / f"batch_{inference_info['safe_run_id']}.csv"
        shutil.copy2(inference_info["staged_path"], dest_path)
        logger.info("Saved timestamped batch predictions to %s", dest_path)
        return str(dest_path)

    @task
    def compute_monitoring_stats(inference_info: Dict[str, Any]) -> Dict[str, Any]:
        scored_df = pd.read_csv(inference_info["staged_path"])
        preds = scored_df["predicted_median_value"]
        extreme_count = int(((preds < 0.5) | (preds > 5.0)).sum())

        stats = {
            "record_count": int(len(preds)),
            "mean_prediction": round(float(preds.mean()), 4),
            "min_prediction": round(float(preds.min()), 4),
            "max_prediction": round(float(preds.max()), 4),
            "extreme_prediction_count": extreme_count,
            "model_version": inference_info["model_version"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        BATCH_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
        BATCH_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        logger.info("Computed monitoring stats -> %s: %s", BATCH_STATS_PATH, json.dumps(stats))
        return stats

    preflight = check_inputs_and_model()
    inference_info = run_batch_inference(preflight)
    save_batch_predictions(inference_info)
    compute_monitoring_stats(inference_info)


batch_scoring_pipeline()
