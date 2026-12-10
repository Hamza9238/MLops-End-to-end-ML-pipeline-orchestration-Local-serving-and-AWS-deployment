from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.impute import SimpleImputer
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


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> None:
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    expected = FEATURE_COLUMNS + ([TARGET_COLUMN] if require_target else [])
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    null_counts = df[expected].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Null values detected in columns: {cols_with_nulls}")

    non_numeric = [
        col for col in expected if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric columns detected: {non_numeric}")

    violations = []
    if (df["MedInc"] <= 0).any():
        violations.append("MedInc must be > 0")
    if (df["HouseAge"] < 0).any():
        violations.append("HouseAge must be >= 0")
    if (df["AveRooms"] <= 0).any():
        violations.append("AveRooms must be > 0")
    if (df["AveBedrms"] <= 0).any():
        violations.append("AveBedrms must be > 0")
    if (df["Population"] <= 0).any():
        violations.append("Population must be > 0")
    if (df["AveOccup"] <= 0).any():
        violations.append("AveOccup must be > 0")
    if ((df["Latitude"] < 32.0) | (df["Latitude"] > 42.5)).any():
        violations.append("Latitude must be in [32.0, 42.5]")
    if ((df["Longitude"] < -125.0) | (df["Longitude"] > -114.0)).any():
        violations.append("Longitude must be in [-125.0, -114.0]")
    if require_target and (df[TARGET_COLUMN] <= 0).any():
        violations.append("MedHouseVal must be > 0")

    if violations:
        raise ValueError(f"Domain-range validation failed: {'; '.join(violations)}")


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    validate_dataframe(df, require_target=True)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
