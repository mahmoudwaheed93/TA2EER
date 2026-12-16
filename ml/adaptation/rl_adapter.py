"""Weekly progress adaptation: Readiness, ACWR, ML performance forecasting, RL policy, and PHV/ROM guardrails."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("TA2EER_ROOT", Path(__file__).resolve().parents[2]))

FULL_ONLY_PERF_KEYS: frozenset[str] = frozenset({
    "Days_From_Start",
    "Resting_Heart_Rate_bpm",
    "Heart_Rate_Variability_ms",
    "Oxygen_Saturation_pct",
    "Body_Temperature_C",
    "Sleep_Quality_Score",
    "Recovery_Score",
    "Speed_Score",
    "Strength_Score",
    "Endurance_Score",
    "Accuracy_Score",
    "Completion_Time_sec",
    "Current_Performance",
    "Training_Volume",
})


@lru_cache(maxsize=1)
def _load_perf_artifact() -> dict[str, Any]:
    return joblib.load(ROOT / "models" / "performance_predictor.joblib")


@lru_cache(maxsize=1)
def _load_rl_artifact() -> dict[str, Any]:
    return joblib.load(ROOT / "models" / "rl_training_policy.joblib")


@lru_cache(maxsize=1)
def _load_safety_guardrails() -> dict[str, Any]:
    path = ROOT / "data" / "knowledge_graph" / "safety_guardrails.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_phv_stage(phv_stage: str | None) -> str:
    s = str(phv_stage or "Post-PHV").strip().lower().replace("_", "-")
    if "pre" in s:
        return "Pre-PHV"
    if "circa" in s:
        return "Circa-PHV"
    return "Post-PHV"


def _normalize_sport(sport: str | None) -> str:
    s = str(sport or "Football").strip()
    return (s[:1].upper() + s[1:]) if s else "Football"


def _action_name(action_map: dict[Any, str], action_id: int) -> str:
    if action_id in action_map:
        return str(action_map[action_id])
    if str(action_id) in action_map:
        return str(action_map[str(action_id)])
    return "Recovery"


def compute_adaptation(
    sleep_hrs: float = 7.5,
    soreness_1_10: int = 3,
    rpe_avg: float = 7.0,
    acute_load: float = 400.0,
    chronic_load: float = 380.0,
    phv_stage: str = "Post-PHV",
    sport: str = "Football",
    previous_performance: float | None = None,
    training_frequency_per_week: float | None = None,
    training_intensity_pct: float | None = None,
    training_duration_min: float | None = None,
    resting_hr_bpm: float | None = None,
    hrv_ms: float | None = None,
    rom_completion_rate: float | None = None,
    rejected_reps: int = 0,
    extra_features: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute ACWR, Readiness (0-100), RL training type, ML next performance/fatigue, and guarded load delta."""
    guardrails = _load_safety_guardrails()
    acwr_rules = guardrails["acwr_and_fatigue_guardrails"]
    phv_norm = _normalize_phv_stage(phv_stage)
    phv_rule = guardrails["mirwald_phv_guardrails"][phv_norm]
    sport_norm = _normalize_sport(sport)

    acwr = round(float(acute_load) / max(float(chronic_load), 1.0), 2)
    sleep_score = min(100.0, max(0.0, (float(sleep_hrs) / 8.0) * 100.0))
    soreness_score = max(0.0, min(100.0, (10.0 - float(soreness_1_10)) * 10.0))
    rpe_score = max(0.0, min(100.0, (10.0 - float(rpe_avg)) * 10.0))
    readiness = round(0.45 * sleep_score + 0.35 * soreness_score + 0.20 * rpe_score, 1)

    fatigue_est = round(
        min(95.0, max(10.0, 0.45 * (float(soreness_1_10) * 10.0) + 0.35 * (float(rpe_avg) * 10.0) + 0.20 * (100.0 - sleep_score))),
        2,
    )
    recovery_est = round(min(100.0, max(0.0, 0.6 * sleep_score + 0.4 * soreness_score)), 2)

    # 1. Contextual RL Policy Evaluation (5-arm counterfactual rewards + safety masking)
    rl_art = _load_rl_artifact()
    rl_features = list(rl_art["state_features"])
    rl_row: dict[str, Any] = {col: rl_art["imputation_defaults"][col] for col in rl_features}
    rl_row["Sport"] = sport_norm
    rl_row["Training_Load"] = float(acute_load)
    rl_row["Previous_Training_Load"] = float(chronic_load)
    rl_row["Sleep_Duration_hr"] = float(sleep_hrs)
    rl_row["Fatigue_Score"] = fatigue_est
    rl_row["Recovery_Score"] = recovery_est
    rl_row["Readiness_Score"] = readiness

    if previous_performance is not None and "Previous_Performance" in rl_row:
        rl_row["Previous_Performance"] = float(previous_performance)
    if training_frequency_per_week is not None and "Training_Frequency_per_Week" in rl_row:
        rl_row["Training_Frequency_per_Week"] = float(training_frequency_per_week)
    if resting_hr_bpm is not None and "Resting_Heart_Rate_bpm" in rl_row:
        rl_row["Resting_Heart_Rate_bpm"] = float(resting_hr_bpm)
    if hrv_ms is not None and "Heart_Rate_Variability_ms" in rl_row:
        rl_row["Heart_Rate_Variability_ms"] = float(hrv_ms)
    if extra_features:
        for k, v in extra_features.items():
            if k in rl_row and v is not None:
                rl_row[k] = v

    rl_df = pd.DataFrame([rl_row], columns=rl_features)
    action_map = rl_art["action_map"]
    rewards_by_id: dict[int, float] = {}
    for raw_aid, model in rl_art["reward_models"].items():
        aid = int(raw_aid)
        rewards_by_id[aid] = float(model.predict(rl_df)[0])

    danger_acwr = float(acwr_rules["acwr_danger_threshold"])
    caution_acwr = float(acwr_rules["acwr_caution_threshold"])
    deload_readiness = float(acwr_rules["readiness_deload_threshold"])
    caution_readiness = float(acwr_rules["readiness_caution_threshold"])
    progress_readiness = float(acwr_rules["readiness_progress_threshold"])

    # Safety action masking
    poor_rom = (rom_completion_rate is not None and rom_completion_rate < 0.6) or int(rejected_reps) >= 3
    if acwr > danger_acwr or readiness < deload_readiness or fatigue_est >= 75.0:
        allowed_ids = [0]
    elif acwr > caution_acwr or readiness < caution_readiness or poor_rom:
        allowed_ids = [aid for aid in (0, 1, 4) if aid in rewards_by_id] or [0]
    else:
        allowed_ids = sorted(rewards_by_id.keys())

    best_action_id = max(allowed_ids, key=lambda aid: rewards_by_id[aid])

    # 2. Performance & Fatigue Predictor (accessible vs full routing + [0, 100] clamping)
    perf_art = _load_perf_artifact()
    has_full_signals = (
        resting_hr_bpm is not None
        or hrv_ms is not None
        or bool(extra_features and any(k in FULL_ONLY_PERF_KEYS and extra_features[k] is not None for k in extra_features))
    )
    if has_full_signals:
        perf_features = list(perf_art["features"])
        perf_model = perf_art["next_performance_model"]
        fat_model = perf_art["next_fatigue_model"]
        model_source = "ml_performance_and_rl_policy_full"
    else:
        perf_features = list(perf_art["accessible_features"])
        perf_model = perf_art["accessible_next_performance_model"]
        fat_model = perf_art["accessible_next_fatigue_model"]
        model_source = "ml_performance_and_rl_policy_accessible"

    perf_row: dict[str, Any] = {col: perf_art["imputation_defaults"][col] for col in perf_features}
    for k, v in rl_row.items():
        if k in perf_row:
            perf_row[k] = v
    perf_row["Training_Action_ID"] = int(best_action_id)
    perf_row["Training_Intensity_pct"] = float(
        training_intensity_pct if training_intensity_pct is not None else min(95.0, max(20.0, float(rpe_avg) * 10.0))
    )
    if training_duration_min is not None and "Training_Duration_min" in perf_row:
        perf_row["Training_Duration_min"] = float(training_duration_min)
    if extra_features:
        for k, v in extra_features.items():
            if k in perf_row and v is not None:
                perf_row[k] = v

    perf_df = pd.DataFrame([perf_row], columns=perf_features)
    pred_perf = round(float(np.clip(perf_model.predict(perf_df)[0], 0.0, 100.0)), 2)
    pred_fatigue = round(float(np.clip(fat_model.predict(perf_df)[0], 0.0, 100.0)), 2)

    # 3. Deterministic Safety Guardrails (always supersede ML/RL)
    guardrail_reasons: list[str] = []
    if acwr > danger_acwr or readiness < deload_readiness:
        action = "deload"
        delta_load_pct = float(acwr_rules["deload_load_delta_pct"])
        guardrail_reasons.append("acwr_or_readiness_deload")
    elif acwr > caution_acwr or readiness < caution_readiness:
        action = "maintain_or_reduce"
        delta_load_pct = float(acwr_rules["caution_load_delta_pct"])
        guardrail_reasons.append("acwr_or_readiness_caution")
    elif readiness >= progress_readiness and phv_norm == "Post-PHV":
        action = "progress"
        delta_load_pct = float(acwr_rules["progress_delta_pct"])
    else:
        action = "steady_progress"
        delta_load_pct = float(acwr_rules["steady_progress_delta_pct"])

    # Predicted overtraining feedback from performance_predictor
    if pred_fatigue >= 85.0 and action != "deload":
        action = "deload"
        delta_load_pct = float(acwr_rules["deload_load_delta_pct"])
        best_action_id = 0
        guardrail_reasons.append("predicted_high_fatigue")
    elif pred_fatigue >= 75.0 and action in ("progress", "steady_progress"):
        action = "maintain_or_reduce"
        delta_load_pct = float(acwr_rules["caution_load_delta_pct"])
        safe_ids = [aid for aid in (0, 1, 4) if aid in rewards_by_id] or [0]
        best_action_id = max(safe_ids, key=lambda aid: rewards_by_id[aid])
        guardrail_reasons.append("predicted_elevated_fatigue")

    # Camera ROM closed-loop feedback
    if poor_rom:
        if delta_load_pct > 0.0:
            action = "maintain_or_reduce"
            severe_rom = (rom_completion_rate is not None and rom_completion_rate < 0.5) or int(rejected_reps) >= 4
            delta_load_pct = -5.0 if severe_rom else 0.0
        guardrail_reasons.append("poor_camera_rom")
    elif (rom_completion_rate is not None and rom_completion_rate < 0.8) or int(rejected_reps) >= 1:
        if delta_load_pct > 2.5:
            delta_load_pct = 2.5
            action = "steady_progress"
        guardrail_reasons.append("moderate_rom_cap")

    # Mirwald PHV progression cap (Pre-PHV & Circa-PHV capped at <= 2.5%, never +5.0%)
    phv_cap = float(phv_rule["progression_pct_cap"])
    if phv_norm in ("Pre-PHV", "Circa-PHV") and delta_load_pct > phv_cap:
        delta_load_pct = phv_cap
        action = "steady_progress"
        guardrail_reasons.append("phv_progression_cap")

    recommended_training_type = _action_name(action_map, best_action_id)
    counterfactual_rewards = {_action_name(action_map, aid): round(val, 4) for aid, val in sorted(rewards_by_id.items())}

    return {
        "readiness_score": readiness,
        "acwr": acwr,
        "fatigue_state": "High" if readiness < 50 else ("Moderate" if readiness < 75 else "Fresh"),
        "recommended_action": action,
        "delta_load_pct": float(delta_load_pct),
        "deload_flag": action == "deload",
        "predicted_next_performance": pred_perf,
        "predicted_next_fatigue": pred_fatigue,
        "recommended_training_type": recommended_training_type,
        "recommended_action_id": int(best_action_id),
        "counterfactual_rewards": counterfactual_rewards,
        "model_source": model_source,
        "guardrail_reasons": guardrail_reasons,
    }
