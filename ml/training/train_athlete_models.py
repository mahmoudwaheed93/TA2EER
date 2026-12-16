"""Leak-free GroupKFold(5) training for athlete risk, performance/fatigue, and RL policy models."""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ml.training.common import build_preprocessor, compute_imputation_defaults

warnings.filterwarnings("ignore")

ATHLETE_RAW_REL = "data/raw/kaggle_athlete_sports/Longitudinal_Athlete_Sports_Performance_RL_Dataset.csv"

LEAKY_AND_META_COLS = [
    "Athlete_ID",
    "Session_ID",
    "Next_Performance",
    "Next_Fatigue_Score",
    "Next_Recovery_Score",
    "Performance_Gain",
    "Training_Efficiency",
    "Multi_Objective_Reward",
    "Training_Risk_Level",
    "Training_Type",
]

PRE_ACC_9 = [
    "Sport",
    "Previous_Performance",
    "Previous_Training_Load",
    "Sleep_Duration_hr",
    "Rest_Duration_hr",
    "Training_Load",
    "Training_Frequency_per_Week",
    "Fatigue_Score",
    "Readiness_Score",
]

PRE_ACC_PERF_12 = PRE_ACC_9 + [
    "Training_Action_ID",
    "Training_Intensity_pct",
    "Training_Duration_min",
]

RL_STATE_15 = [
    "Sport",
    "Previous_Performance",
    "Previous_Training_Load",
    "Resting_Heart_Rate_bpm",
    "Heart_Rate_Variability_ms",
    "Oxygen_Saturation_pct",
    "Body_Temperature_C",
    "Sleep_Duration_hr",
    "Sleep_Quality_Score",
    "Rest_Duration_hr",
    "Training_Load",
    "Training_Frequency_per_Week",
    "Fatigue_Score",
    "Recovery_Score",
    "Readiness_Score",
]

ACTION_MAP: dict[int, str] = {
    0: "Recovery",
    1: "Endurance",
    2: "Strength",
    3: "Speed",
    4: "Mixed",
}

TAU_HIGH_DEFAULT = 0.25


def _apply_risk_threshold(probs: np.ndarray, classes: list[str], tau_high: float) -> np.ndarray:
    high_idx = classes.index("High")
    low_idx = classes.index("Low")
    mod_idx = classes.index("Moderate")
    preds = np.empty(len(probs), dtype=int)
    for i, p in enumerate(probs):
        if p[high_idx] >= tau_high:
            preds[i] = high_idx
        else:
            preds[i] = low_idx if p[low_idx] >= p[mod_idx] else mod_idx
    return preds


def _eval_risk_oof(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: pd.Series,
    classes: list[str],
    tau_high: float,
) -> dict[str, Any]:
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros((len(X), len(classes)), dtype=float)
    for tr_idx, va_idx in gkf.split(X, y, groups):
        pipe = Pipeline([
            ("prep", build_preprocessor(X.iloc[tr_idx])),
            (
                "clf",
                CalibratedClassifierCV(
                    LGBMClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                    method="isotonic",
                    cv=3,
                ),
            ),
        ])
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        oof_probs[va_idx] = pipe.predict_proba(X.iloc[va_idx])

    preds = _apply_risk_threshold(oof_probs, classes, tau_high)
    recalls = recall_score(y, preds, average=None, labels=[0, 1, 2], zero_division=0)
    high_idx = classes.index("High")
    low_idx = classes.index("Low")
    mod_idx = classes.index("Moderate")
    high_prec = precision_score(y == high_idx, preds == high_idx, zero_division=0)
    high_f1 = f1_score(y == high_idx, preds == high_idx, zero_division=0)

    return {
        "macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y, preds, average="weighted")), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, preds)), 4),
        "high_recall": round(float(recalls[high_idx]), 4),
        "low_recall": round(float(recalls[low_idx]), 4),
        "moderate_recall": round(float(recalls[mod_idx]), 4),
        "high_precision": round(float(high_prec), 4),
        "high_f1": round(float(high_f1), 4),
    }


def _fit_risk_pipeline(X: pd.DataFrame, y: np.ndarray) -> Pipeline:
    pipe = Pipeline([
        ("prep", build_preprocessor(X)),
        (
            "clf",
            CalibratedClassifierCV(
                LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                ),
                method="isotonic",
                cv=3,
            ),
        ),
    ])
    pipe.fit(X, y)
    return pipe


def _eval_ridge_oof(X: pd.DataFrame, y: pd.Series, groups: pd.Series, alpha: float = 1.0) -> dict[str, float]:
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(X), dtype=float)
    for tr_idx, va_idx in gkf.split(X, y, groups):
        pipe = Pipeline([
            ("prep", build_preprocessor(X.iloc[tr_idx])),
            ("reg", Ridge(alpha=alpha)),
        ])
        pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[va_idx] = pipe.predict(X.iloc[va_idx])
    return {
        "r2": round(float(r2_score(y, oof)), 4),
        "mae": round(float(mean_absolute_error(y, oof)), 4),
    }


def _fit_ridge_pipeline(X: pd.DataFrame, y: pd.Series, alpha: float = 1.0) -> Pipeline:
    pipe = Pipeline([
        ("prep", build_preprocessor(X)),
        ("reg", Ridge(alpha=alpha)),
    ])
    pipe.fit(X, y)
    return pipe


def train_athlete_models(root: Path, models_dir: Path) -> dict[str, Any]:
    """Train injury_risk_model, performance_predictor, and rl_training_policy on raw athlete RL CSV."""
    src = root / ATHLETE_RAW_REL
    df = pd.read_csv(src)
    groups = df["Athlete_ID"]

    full_features = [c for c in df.columns if c not in LEAKY_AND_META_COLS]
    assert len(full_features) == 26, f"Expected 26 full features, got {len(full_features)}"

    X_full = df[full_features]
    X_acc = df[PRE_ACC_9]
    X_acc_perf = df[PRE_ACC_PERF_12]
    X_rl = df[RL_STATE_15]

    # 1. Injury Risk Model (Dual-tier: full 26 + accessible 9)
    le = LabelEncoder()
    y_risk = le.fit_transform(df["Training_Risk_Level"])
    classes = [str(c) for c in le.classes_]

    risk_full_metrics = _eval_risk_oof(X_full, y_risk, groups, classes, TAU_HIGH_DEFAULT)
    risk_acc_metrics = _eval_risk_oof(X_acc, y_risk, groups, classes, TAU_HIGH_DEFAULT)

    full_risk_pipe = _fit_risk_pipeline(X_full, y_risk)
    acc_risk_pipe = _fit_risk_pipeline(X_acc, y_risk)
    risk_defaults = compute_imputation_defaults(df, full_features)

    risk_artifact = {
        "classes": classes,
        "full_features": full_features,
        "accessible_features": PRE_ACC_9,
        "full_pipeline": full_risk_pipe,
        "accessible_pipeline": acc_risk_pipe,
        "full_tau_high": TAU_HIGH_DEFAULT,
        "accessible_tau_high": TAU_HIGH_DEFAULT,
        "decision_rule": "High if P(High) >= tau_high else argmax(Low, Moderate)",
        "imputation_defaults": risk_defaults,
        "metrics": {"full": risk_full_metrics, "accessible": risk_acc_metrics},
    }
    risk_path = models_dir / "injury_risk_model.joblib"
    joblib.dump(risk_artifact, risk_path, compress=3)

    # 2. Performance & Fatigue Predictor (Full 26 + Accessible 12)
    y_perf = df["Next_Performance"]
    y_fat = df["Next_Fatigue_Score"]

    perf_full_metrics = _eval_ridge_oof(X_full, y_perf, groups, alpha=1.0)
    fat_full_metrics = _eval_ridge_oof(X_full, y_fat, groups, alpha=1.0)
    perf_acc_metrics = _eval_ridge_oof(X_acc_perf, y_perf, groups, alpha=1.0)
    fat_acc_metrics = _eval_ridge_oof(X_acc_perf, y_fat, groups, alpha=1.0)

    perf_artifact = {
        "features": full_features,
        "accessible_features": PRE_ACC_PERF_12,
        "next_performance_model": _fit_ridge_pipeline(X_full, y_perf, alpha=1.0),
        "next_fatigue_model": _fit_ridge_pipeline(X_full, y_fat, alpha=1.0),
        "accessible_next_performance_model": _fit_ridge_pipeline(X_acc_perf, y_perf, alpha=1.0),
        "accessible_next_fatigue_model": _fit_ridge_pipeline(X_acc_perf, y_fat, alpha=1.0),
        "imputation_defaults": risk_defaults,
        "metrics": {
            "next_performance": perf_full_metrics,
            "next_fatigue": fat_full_metrics,
            "accessible_next_performance": perf_acc_metrics,
            "accessible_next_fatigue": fat_acc_metrics,
        },
    }
    perf_path = models_dir / "performance_predictor.joblib"
    joblib.dump(perf_artifact, perf_path, compress=3)

    # 3. RL Training Policy (5-arm T-learner Ridge(alpha=10.0) on 15 pre-session state features)
    gkf = GroupKFold(n_splits=5)
    actions = df["Training_Action_ID"].to_numpy(dtype=int)
    rewards = df["Multi_Objective_Reward"].to_numpy(dtype=float)
    oof_best_actions = np.zeros(len(df), dtype=int)
    oof_pred_rewards = np.zeros((len(df), len(ACTION_MAP)), dtype=float)

    for tr_idx, va_idx in gkf.split(X_rl, rewards, groups):
        X_tr = X_rl.iloc[tr_idx]
        X_va = X_rl.iloc[va_idx]
        a_tr = actions[tr_idx]
        r_tr = rewards[tr_idx]
        for action_id in ACTION_MAP:
            mask = a_tr == action_id
            arm_pipe = _fit_ridge_pipeline(X_tr[mask], pd.Series(r_tr[mask]), alpha=10.0)
            oof_pred_rewards[va_idx, action_id] = arm_pipe.predict(X_va)
        oof_best_actions[va_idx] = np.argmax(oof_pred_rewards[va_idx], axis=1)

    matched_mask = actions == oof_best_actions
    oof_matched_reward = float(rewards[matched_mask].mean()) if matched_mask.any() else 0.0
    oof_mismatched_reward = float(rewards[~matched_mask].mean()) if (~matched_mask).any() else 0.0
    oof_lift = oof_matched_reward - oof_mismatched_reward
    action_counts = {int(k): int(v) for k, v in zip(*np.unique(oof_best_actions, return_counts=True))}

    reward_models: dict[int, Pipeline] = {}
    perf_gain_models: dict[int, Pipeline] = {}
    fatigue_models: dict[int, Pipeline] = {}
    for action_id in ACTION_MAP:
        mask = df["Training_Action_ID"] == action_id
        reward_models[action_id] = _fit_ridge_pipeline(X_rl[mask], df.loc[mask, "Multi_Objective_Reward"], alpha=10.0)
        perf_gain_models[action_id] = _fit_ridge_pipeline(X_rl[mask], df.loc[mask, "Performance_Gain"], alpha=10.0)
        fatigue_models[action_id] = _fit_ridge_pipeline(X_rl[mask], df.loc[mask, "Next_Fatigue_Score"], alpha=10.0)

    rl_defaults = compute_imputation_defaults(df, RL_STATE_15)
    rl_metrics = {
        "oof_matched_reward": round(oof_matched_reward, 4),
        "oof_mismatched_reward": round(oof_mismatched_reward, 4),
        "oof_reward_lift": round(oof_lift, 4),
        "oof_best_action_counts": action_counts,
    }
    rl_artifact = {
        "action_map": ACTION_MAP,
        "state_features": RL_STATE_15,
        "reward_models": reward_models,
        "perf_gain_models": perf_gain_models,
        "fatigue_models": fatigue_models,
        "imputation_defaults": rl_defaults,
        "metrics": rl_metrics,
    }
    rl_path = models_dir / "rl_training_policy.joblib"
    joblib.dump(rl_artifact, rl_path, compress=3)

    return {
        "injury_risk_model": {
            "path": "models/injury_risk_model.joblib",
            "task": "multiclass_classification",
            "target": "Training_Risk_Level",
            "classes": classes,
            "dataset": ATHLETE_RAW_REL,
            "cv_strategy": "GroupKFold(n_splits=5, group=Athlete_ID)",
            "features": full_features,
            "accessible_features": PRE_ACC_9,
            "thresholds": {"full_tau_high": TAU_HIGH_DEFAULT, "accessible_tau_high": TAU_HIGH_DEFAULT},
            "metrics": risk_artifact["metrics"],
            "imputation_defaults": risk_defaults,
        },
        "performance_predictor": {
            "path": "models/performance_predictor.joblib",
            "task": "regression",
            "target": ["Next_Performance", "Next_Fatigue_Score"],
            "dataset": ATHLETE_RAW_REL,
            "cv_strategy": "GroupKFold(n_splits=5, group=Athlete_ID)",
            "features": full_features,
            "accessible_features": PRE_ACC_PERF_12,
            "metrics": perf_artifact["metrics"],
            "imputation_defaults": risk_defaults,
        },
        "rl_training_policy": {
            "path": "models/rl_training_policy.joblib",
            "task": "contextual_t_learner_policy",
            "target": "Multi_Objective_Reward (Training_Action_ID 0..4)",
            "action_map": {str(k): v for k, v in ACTION_MAP.items()},
            "dataset": ATHLETE_RAW_REL,
            "cv_strategy": "GroupKFold(n_splits=5, group=Athlete_ID)",
            "features": RL_STATE_15,
            "metrics": rl_metrics,
            "imputation_defaults": rl_defaults,
        },
    }
