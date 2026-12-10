from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing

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


def export_and_partition_data(
    output_dir: str | Path = "data",
    seed: int = 42,
) -> Dict[str, Path]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dataset = fetch_california_housing(as_frame=True)
    df: pd.DataFrame = dataset.frame.copy()

    expected_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    rng = np.random.default_rng(seed)
    shuffled_idx = rng.permutation(len(df))
    df = df.iloc[shuffled_idx].reset_index(drop=True)

    n = len(df)
    n_base = int(n * 0.60)
    n_new = int(n * 0.20)
    n_eval = int(n * 0.10)

    baseline_df = df.iloc[:n_base]
    new_batch_df = df.iloc[n_base : n_base + n_new]
    eval_holdout_df = df.iloc[n_base + n_new : n_base + n_new + n_eval]
    incoming_scoring_df = df.iloc[n_base + n_new + n_eval :][FEATURE_COLUMNS]

    paths = {
        "baseline_train": out_path / "baseline_train.csv",
        "new_batch": out_path / "new_batch.csv",
        "eval_holdout": out_path / "eval_holdout.csv",
        "incoming_scoring": out_path / "incoming_scoring.csv",
    }

    baseline_df.to_csv(paths["baseline_train"], index=False)
    new_batch_df.to_csv(paths["new_batch"], index=False)
    eval_holdout_df.to_csv(paths["eval_holdout"], index=False)
    incoming_scoring_df.to_csv(paths["incoming_scoring"], index=False)

    print(f"Exported California Housing splits to '{out_path.resolve()}':")
    print(
        f"  baseline_train.csv   : {len(baseline_df):,} rows "
        f"(target mean={baseline_df[TARGET_COLUMN].mean():.4f}, std={baseline_df[TARGET_COLUMN].std():.4f})"
    )
    print(
        f"  new_batch.csv        : {len(new_batch_df):,} rows "
        f"(target mean={new_batch_df[TARGET_COLUMN].mean():.4f}, std={new_batch_df[TARGET_COLUMN].std():.4f})"
    )
    print(
        f"  eval_holdout.csv     : {len(eval_holdout_df):,} rows "
        f"(target mean={eval_holdout_df[TARGET_COLUMN].mean():.4f}, std={eval_holdout_df[TARGET_COLUMN].std():.4f})"
    )
    print(f"  incoming_scoring.csv : {len(incoming_scoring_df):,} rows (features only)")
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export and partition the California Housing dataset."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data",
        help="Directory where CSV splits will be written (default: data).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic partitioning (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_and_partition_data(output_dir=args.output_dir, seed=args.seed)
