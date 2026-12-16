"""Mutually leak-free training for gym experience level & calories burned models."""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from ml.training.common import build_preprocessor, compute_imputation_defaults

warnings.filterwarnings("ignore")

GYM_RAW_REL = "data/raw/kaggle_gym_members/gym_members_exercise_tracking.csv"

TIER_MAP: dict[int, str] = {
    1: "beginner",
    2: "intermediate",
    3: "advanced",
}


def train_gym_models(root: Path, models_dir: Path) -> dict[str, Any]:
    """Train gym_experience_model (excl. Calories_Burned) and calories_burned_model (excl. Experience_Level)."""
    src = root / GYM_RAW_REL
    df = pd.read_csv(src)

    gym_features = [c for c in df.columns if c not in ("Experience_Level", "Calories_Burned")]
    assert len(gym_features) == 13, f"Expected 13 mutually leak-free features, got {len(gym_features)}"
    X_gym = df[gym_features]
    defaults = compute_imputation_defaults(df, gym_features)

    # 1. Gym Experience Level Classifier (StratifiedKFold 5)
    y_exp = df["Experience_Level"].to_numpy(dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_exp = np.zeros(len(df), dtype=int)
    for tr_idx, va_idx in skf.split(X_gym, y_exp):
        pipe = Pipeline([
            ("prep", build_preprocessor(X_gym.iloc[tr_idx])),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ])
        pipe.fit(X_gym.iloc[tr_idx], y_exp[tr_idx])
        oof_exp[va_idx] = pipe.predict(X_gym.iloc[va_idx])

    exp_metrics = {
        "accuracy": round(float(accuracy_score(y_exp, oof_exp)), 4),
        "macro_f1": round(float(f1_score(y_exp, oof_exp, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_exp, oof_exp, average="weighted")), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_exp, oof_exp)), 4),
    }

    final_exp_pipe = Pipeline([
        ("prep", build_preprocessor(X_gym)),
        (
            "clf",
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])
    final_exp_pipe.fit(X_gym, y_exp)

    exp_artifact = {
        "model": final_exp_pipe,
        "features": gym_features,
        "classes": [1, 2, 3],
        "tier_map": TIER_MAP,
        "imputation_defaults": defaults,
        "metrics": exp_metrics,
    }
    joblib.dump(exp_artifact, models_dir / "gym_experience_model.joblib", compress=3)

    # 2. Calories Burned Regressor (KFold 5)
    y_cal = df["Calories_Burned"].to_numpy(dtype=float)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_cal = np.zeros(len(df), dtype=float)
    for tr_idx, va_idx in kf.split(X_gym, y_cal):
        pipe = Pipeline([
            ("prep", build_preprocessor(X_gym.iloc[tr_idx])),
            (
                "reg",
                LGBMRegressor(
                    n_estimators=200,
                    learning_rate=0.05,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ])
        pipe.fit(X_gym.iloc[tr_idx], y_cal[tr_idx])
        oof_cal[va_idx] = pipe.predict(X_gym.iloc[va_idx])

    cal_metrics = {
        "r2": round(float(r2_score(y_cal, oof_cal)), 4),
        "mae": round(float(mean_absolute_error(y_cal, oof_cal)), 4),
    }

    final_cal_pipe = Pipeline([
        ("prep", build_preprocessor(X_gym)),
        (
            "reg",
            LGBMRegressor(
                n_estimators=200,
                learning_rate=0.05,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
        ),
    ])
    final_cal_pipe.fit(X_gym, y_cal)

    cal_artifact = {
        "model": final_cal_pipe,
        "features": gym_features,
        "imputation_defaults": defaults,
        "metrics": cal_metrics,
    }
    joblib.dump(cal_artifact, models_dir / "calories_burned_model.joblib", compress=3)

    return {
        "gym_experience_model": {
            "path": "models/gym_experience_model.joblib",
            "task": "multiclass_classification",
            "target": "Experience_Level",
            "classes": [1, 2, 3],
            "tier_map": {str(k): v for k, v in TIER_MAP.items()},
            "dataset": GYM_RAW_REL,
            "cv_strategy": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
            "features": gym_features,
            "metrics": exp_metrics,
            "imputation_defaults": defaults,
        },
        "calories_burned_model": {
            "path": "models/calories_burned_model.joblib",
            "task": "regression",
            "target": "Calories_Burned",
            "dataset": GYM_RAW_REL,
            "cv_strategy": "KFold(n_splits=5, shuffle=True, random_state=42)",
            "features": gym_features,
            "metrics": cal_metrics,
            "imputation_defaults": defaults,
        },
    }
