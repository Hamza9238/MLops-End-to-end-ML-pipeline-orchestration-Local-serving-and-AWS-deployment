from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from airflow.sdk import TriggerRule, dag, task

from include.ml.evaluate import evaluate_model
from include.ml.preprocess import validate_dataframe
from include.ml.train import train_model

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
ARCHIVE_DIR = ARTIFACTS_DIR / "archive"
CANDIDATES_DIR = ARTIFACTS_DIR / "candidates"
STAGING_DIR = ARTIFACTS_DIR / "staging"

MIN_R2_THRESHOLD = 0.78
MIN_R2_IMPROVEMENT = 0.005

logger = logging.getLogger(__name__)


def increment_major_version(version: str) -> str:
    parts = version.strip().split(".")
    try:
        major = int(parts[0]) + 1
    except (ValueError, IndexError):
        major = 2
    return f"{major}.0.0"


@dag(
    dag_id="retrain_and_promote_pipeline",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={
        "owner": "propval",
        "retries": 2,
        "retry_delay": timedelta(minutes=1),
    },
    tags=["propval", "retraining", "champion-challenger"],
)
def retrain_and_promote_pipeline():
    @task
    def ingest_and_validate() -> str:
        baseline_path = DATA_DIR / "baseline_train.csv"
        new_batch_path = DATA_DIR / "new_batch.csv"

        if not baseline_path.exists():
            raise FileNotFoundError(f"Missing baseline dataset: {baseline_path}")
        if not new_batch_path.exists():
            raise FileNotFoundError(f"Missing new batch dataset: {new_batch_path}")

        df_base = pd.read_csv(baseline_path)
        df_new = pd.read_csv(new_batch_path)
        merged_df = pd.concat([df_base, df_new], ignore_index=True)

        validate_dataframe(merged_df, require_target=True)

        STAGING_DIR.mkdir(parents=True, exist_ok=True)
        merged_path = STAGING_DIR / "merged_train.csv"
        merged_df.to_csv(merged_path, index=False)

        logger.info(
            "Merged and validated %d training rows -> %s",
            len(merged_df),
            merged_path,
        )
        return str(merged_path)

    @task
    def train_random_forest(merged_data_path: str) -> Dict[str, str]:
        CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
        model_path = CANDIDATES_DIR / "random_forest.joblib"
        train_model(
            data_path=merged_data_path,
            output_path=model_path,
            model_name="random_forest",
            random_state=42,
        )
        return {
            "model_name": "random_forest",
            "model_family": "RandomForestRegressor",
            "model_path": str(model_path),
        }

    @task
    def train_hist_gb(merged_data_path: str) -> Dict[str, str]:
        CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
        model_path = CANDIDATES_DIR / "hist_gb.joblib"
        train_model(
            data_path=merged_data_path,
            output_path=model_path,
            model_name="hist_gb",
            random_state=42,
        )
        return {
            "model_name": "hist_gb",
            "model_family": "HistGradientBoostingRegressor",
            "model_path": str(model_path),
        }

    @task
    def evaluate_candidates(
        rf_info: Dict[str, str],
        hgb_info: Dict[str, str],
    ) -> Dict[str, Any]:
        eval_path = DATA_DIR / "eval_holdout.csv"
        if not eval_path.exists():
            raise FileNotFoundError(f"Missing evaluation holdout dataset: {eval_path}")

        rf_metrics = evaluate_model(
            model_path=rf_info["model_path"],
            eval_path=eval_path,
            metrics_path=None,
            model_version="candidate",
            model_family=rf_info["model_family"],
            random_state=42,
        )
        hgb_metrics = evaluate_model(
            model_path=hgb_info["model_path"],
            eval_path=eval_path,
            metrics_path=None,
            model_version="candidate",
            model_family=hgb_info["model_family"],
            random_state=42,
        )

        rf_summary = {**rf_info, **rf_metrics}
        hgb_summary = {**hgb_info, **hgb_metrics}
        best = rf_summary if rf_summary["r2"] >= hgb_summary["r2"] else hgb_summary

        logger.info(
            "Candidate comparison -> RF R2=%.4f | HistGB R2=%.4f | Best=%s",
            rf_summary["r2"],
            hgb_summary["r2"],
            best["model_family"],
        )
        return {
            "random_forest": rf_summary,
            "hist_gb": hgb_summary,
            "best_challenger": best,
        }

    @task.branch
    def decide_promotion(eval_results: Dict[str, Any]) -> str:
        champion_metrics_path = CHAMPION_DIR / "metrics.json"
        if not champion_metrics_path.exists():
            raise FileNotFoundError(
                f"Missing current champion metrics: {champion_metrics_path}"
            )

        current_champion = json.loads(
            champion_metrics_path.read_text(encoding="utf-8")
        )
        current_r2 = float(current_champion["r2"])
        best = eval_results["best_challenger"]
        best_r2 = float(best["r2"])
        delta_r2 = best_r2 - current_r2

        logger.info(
            "Champion-vs-Challenger -> Champion (%s v%s) R2=%.4f | Best Challenger (%s) R2=%.4f | Delta=%.4f",
            current_champion.get("model_family"),
            current_champion.get("model_version"),
            current_r2,
            best["model_family"],
            best_r2,
            delta_r2,
        )

        if best_r2 >= MIN_R2_THRESHOLD and delta_r2 >= MIN_R2_IMPROVEMENT:
            return "promote_challenger"
        return "keep_current_champion"

    @task
    def promote_challenger(eval_results: Dict[str, Any]) -> Dict[str, Any]:
        champion_model_path = CHAMPION_DIR / "model.joblib"
        champion_metrics_path = CHAMPION_DIR / "metrics.json"

        current_champion = json.loads(
            champion_metrics_path.read_text(encoding="utf-8")
        )
        old_version = str(current_champion.get("model_version", "1.0.0"))
        new_version = increment_major_version(old_version)

        archive_target = ARCHIVE_DIR / f"v{old_version}"
        archive_target.mkdir(parents=True, exist_ok=True)
        if champion_model_path.exists():
            shutil.copy2(champion_model_path, archive_target / "model.joblib")
        shutil.copy2(champion_metrics_path, archive_target / "metrics.json")

        best = eval_results["best_challenger"]
        CHAMPION_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best["model_path"], champion_model_path)

        now_iso = datetime.now(timezone.utc).isoformat()
        promoted_metadata = {
            "model_version": new_version,
            "model_family": best["model_family"],
            "feature_names": best["feature_names"],
            "eval_rows": best["eval_rows"],
            "rmse": best["rmse"],
            "mae": best["mae"],
            "r2": best["r2"],
            "random_state": best["random_state"],
            "trained_at": best["trained_at"],
            "promoted_at": now_iso,
        }
        champion_metrics_path.write_text(
            json.dumps(promoted_metadata, indent=2),
            encoding="utf-8",
        )

        logger.info(
            "Promoted %s as Champion v%s (archived v%s to %s)",
            best["model_family"],
            new_version,
            old_version,
            archive_target,
        )
        return {
            "action": "promoted",
            "previous_version": old_version,
            "new_version": new_version,
            "model_family": best["model_family"],
            "r2": best["r2"],
        }

    @task
    def keep_current_champion(eval_results: Dict[str, Any]) -> Dict[str, Any]:
        champion_metrics_path = CHAMPION_DIR / "metrics.json"
        current_champion = json.loads(
            champion_metrics_path.read_text(encoding="utf-8")
        )
        best = eval_results["best_challenger"]
        current_r2 = float(current_champion["r2"])
        best_r2 = float(best["r2"])
        delta_r2 = best_r2 - current_r2

        reason = (
            f"Best challenger ({best['model_family']}, R2={best_r2:.4f}, delta={delta_r2:.4f}) "
            f"did not satisfy R2 >= {MIN_R2_THRESHOLD} and delta >= {MIN_R2_IMPROVEMENT}."
        )
        logger.info("Keeping current champion v%s: %s", current_champion["model_version"], reason)
        return {
            "action": "kept_current_champion",
            "active_version": current_champion["model_version"],
            "active_r2": current_r2,
            "best_challenger_r2": best_r2,
            "reason": reason,
        }

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary(eval_results: Dict[str, Any]) -> Dict[str, Any]:
        champion_metrics_path = CHAMPION_DIR / "metrics.json"
        active_champion = json.loads(
            champion_metrics_path.read_text(encoding="utf-8")
        )
        summary = {
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "active_champion_version": active_champion["model_version"],
            "active_champion_family": active_champion["model_family"],
            "active_champion_r2": active_champion["r2"],
            "candidate_rf_r2": eval_results["random_forest"]["r2"],
            "candidate_hist_gb_r2": eval_results["hist_gb"]["r2"],
        }
        logger.info("Pipeline summary: %s", json.dumps(summary))
        return summary

    merged_path = ingest_and_validate()
    rf_info = train_random_forest(merged_path)
    hgb_info = train_hist_gb(merged_path)
    eval_results = evaluate_candidates(rf_info, hgb_info)
    branch_decision = decide_promotion(eval_results)
    promoted = promote_challenger(eval_results)
    kept = keep_current_champion(eval_results)
    summary = log_pipeline_summary(eval_results)

    branch_decision >> [promoted, kept] >> summary


retrain_and_promote_pipeline()
