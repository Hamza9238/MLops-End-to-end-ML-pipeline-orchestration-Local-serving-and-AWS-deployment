from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN = "MedHouseVal"


def build_pipeline(random_state: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "preprocessor",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
            ),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.06,
                    max_depth=8,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=random_state,
                ),
            ),
        ]
    )


def model_fn(model_dir: str) -> Any:
    model_path = Path(model_dir) / "model.joblib"
    return joblib.load(model_path)


def input_fn(request_body: str | bytes, request_content_type: str = "application/json") -> pd.DataFrame:
    if request_content_type != "application/json":
        raise ValueError(f"Unsupported content type: {request_content_type}")

    text = request_body.decode("utf-8") if isinstance(request_body, bytes) else request_body
    payload = json.loads(text)

    if isinstance(payload, dict) and "instances" in payload:
        records = payload["instances"]
    elif isinstance(payload, dict):
        records = [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("JSON body must be a feature dict, list of dicts, or {'instances': [...]}.")

    df = pd.DataFrame(records)
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    return df[FEATURE_COLUMNS].astype(float)


def predict_fn(input_data: pd.DataFrame, model: Any) -> np.ndarray:
    return model.predict(input_data)


def output_fn(prediction: np.ndarray, response_content_type: str = "application/json") -> str:
    if response_content_type != "application/json":
        raise ValueError(f"Unsupported accept type: {response_content_type}")
    values = [round(float(x), 4) for x in prediction]
    return json.dumps({"predictions": values})


def load_training_frame(train_dir: Path) -> pd.DataFrame:
    csv_files = sorted(train_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {train_dir}")
    frames = [pd.read_csv(f) for f in csv_files]
    return pd.concat(frames, ignore_index=True)


def train(train_dir: Path, model_dir: Path, eval_dir: Path | None, seed: int) -> None:
    df_train = load_training_frame(train_dir)
    X_train = df_train[FEATURE_COLUMNS]
    y_train = df_train[TARGET_COLUMN]

    pipeline = build_pipeline(random_state=seed)
    pipeline.fit(X_train, y_train)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    joblib.dump(pipeline, model_path)
    print(f"Saved SageMaker model to {model_path} ({len(X_train)} training rows)")

    if eval_dir and eval_dir.exists():
        eval_csvs = sorted(eval_dir.glob("*.csv"))
        if eval_csvs:
            df_eval = pd.read_csv(eval_csvs[0])
            preds = pipeline.predict(df_eval[FEATURE_COLUMNS])
            rmse = float(np.sqrt(mean_squared_error(df_eval[TARGET_COLUMN], preds)))
            mae = float(mean_absolute_error(df_eval[TARGET_COLUMN], preds))
            r2 = float(r2_score(df_eval[TARGET_COLUMN], preds))
            print(f"Validation RMSE={rmse:.4f} | MAE={mae:.4f} | R2={r2:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-dir",
        type=str,
        default=os.environ.get("SM_CHANNEL_TRAIN", "data"),
    )
    parser.add_argument(
        "--eval-dir",
        type=str,
        default=os.environ.get("SM_CHANNEL_EVAL", ""),
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    eval_path = Path(args.eval_dir) if args.eval_dir else None
    train(
        train_dir=Path(args.train_dir),
        model_dir=Path(args.model_dir),
        eval_dir=eval_path,
        seed=args.seed,
    )
