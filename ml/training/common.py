"""Shared preprocessing, imputation defaults, and path helpers for TA2EER ML training."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def get_root() -> Path:
    return Path(os.environ.get("TA2EER_ROOT", Path(__file__).resolve().parents[2]))


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build ColumnTransformer with median+scaler for numeric and most_frequent+OHE for categoricals."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def compute_imputation_defaults(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    """Compute column medians/modes from training table for manifest documentation & safe fallbacks."""
    defaults: dict[str, Any] = {}
    for col in feature_cols:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        if pd.api.types.is_numeric_dtype(df[col]):
            defaults[col] = round(float(series.median()), 4) if len(series) else 0.0
        else:
            mode_vals = series.mode()
            defaults[col] = str(mode_vals.iloc[0]) if len(mode_vals) else ""
    return defaults
