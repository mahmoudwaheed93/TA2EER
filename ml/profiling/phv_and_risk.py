"""Athlete profiling: Mirwald PHV maturity offset, ML injury risk, and sport weakness profiling."""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

ROOT = Path(os.environ.get("TA2EER_ROOT", Path(__file__).resolve().parents[2]))

BENCHMARK_METRICS: tuple[str, ...] = (
    "running_time_sec",
    "sprint_speed_kmh",
    "jumping_ability_cm",
    "flexibility_cm",
    "muscular_strength_kg",
    "endurance_min",
)

EXTENDED_RISK_KEYS: frozenset[str] = frozenset({
    "Days_From_Start",
    "days_from_start",
    "Resting_Heart_Rate_bpm",
    "resting_heart_rate_bpm",
    "resting_bpm",
    "resting_hr_bpm",
    "Heart_Rate_Variability_ms",
    "heart_rate_variability_ms",
    "hrv_ms",
    "Oxygen_Saturation_pct",
    "oxygen_saturation_pct",
    "spo2",
    "Body_Temperature_C",
    "body_temperature_c",
    "Sleep_Quality_Score",
    "sleep_quality_score",
    "Recovery_Score",
    "recovery_score",
    "Speed_Score",
    "speed_score",
    "Strength_Score",
    "strength_score",
    "Endurance_Score",
    "endurance_score",
    "Accuracy_Score",
    "accuracy_score",
    "Completion_Time_sec",
    "completion_time_sec",
    "Current_Performance",
    "current_performance",
    "Training_Action_ID",
    "training_action_id",
    "Training_Intensity_pct",
    "training_intensity_pct",
    "Training_Duration_min",
    "training_duration_min",
    "Training_Volume",
    "training_volume",
})

GYM_BIOMETRIC_KEYS: frozenset[str] = frozenset({
    "Resting_BPM",
    "resting_bpm",
    "Avg_BPM",
    "avg_bpm",
    "Max_BPM",
    "max_bpm",
    "Fat_Percentage",
    "fat_percentage",
    "Session_Duration (hours)",
    "session_duration_hours",
    "Workout_Type",
    "workout_type",
    "Water_Intake (liters)",
    "water_intake_liters",
})


@lru_cache(maxsize=1)
def _load_risk_artifact() -> dict[str, Any]:
    return joblib.load(ROOT / "models" / "injury_risk_model.joblib")


@lru_cache(maxsize=1)
def _load_experience_artifact() -> dict[str, Any]:
    return joblib.load(ROOT / "models" / "gym_experience_model.joblib")


@lru_cache(maxsize=1)
def _load_calories_artifact() -> dict[str, Any]:
    return joblib.load(ROOT / "models" / "calories_burned_model.joblib")


@lru_cache(maxsize=1)
def _load_sport_benchmarks() -> dict[str, Any]:
    path = ROOT / "data" / "processed" / "sport_benchmarks.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_safety_guardrails() -> dict[str, Any]:
    path = ROOT / "data" / "knowledge_graph" / "safety_guardrails.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_contraindication_alias_map() -> dict[str, str]:
    guardrails = _load_safety_guardrails()
    alias_map: dict[str, str] = {}
    for canonical_key, rule in guardrails.get("contraindication_rules", {}).items():
        norm_key = canonical_key.strip().lower().replace("-", "_").replace(" ", "_")
        alias_map[norm_key] = canonical_key
        alias_map[norm_key.replace("_", " ")] = canonical_key
        for alias in rule.get("aliases", []):
            norm_a = str(alias).strip().lower().replace("-", "_").replace(" ", "_")
            alias_map[norm_a] = canonical_key
            alias_map[norm_a.replace("_", " ")] = canonical_key
    return alias_map


def _safe_optional_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        val = s
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _safe_float(val: Any, default: float) -> float:
    parsed = _safe_optional_float(val)
    return float(default) if parsed is None else parsed


def _normalize_contraindications(injury_history: list[Any] | str | None) -> list[str]:
    if not injury_history:
        return []
    items = [injury_history] if isinstance(injury_history, str) else injury_history
    alias_map = _load_contraindication_alias_map()
    seen: set[str] = set()
    normalized: list[str] = []
    for item in items:
        if item is None:
            continue
        raw = str(item).strip().lower()
        if not raw:
            continue
        underscored = raw.replace("-", "_").replace(" ", "_")
        canonical = alias_map.get(underscored) or alias_map.get(raw) or underscored
        if canonical not in seen:
            seen.add(canonical)
            normalized.append(canonical)
    return normalized


def _get_first_present(payload: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in payload and payload[k] is not None:
            return payload[k]
    return None


def _normalize_sport_name(sport: str | None) -> str:
    if not sport:
        return "Football"
    s = str(sport).strip()
    if not s:
        return "Football"
    benchmarks = _load_sport_benchmarks()
    for known in benchmarks.get("sports", {}):
        if known.lower() == s.lower():
            return known
    return s[:1].upper() + s[1:]


def compute_phv(
    age_yrs: float,
    sex: str,
    height_cm: float,
    weight_kg: float,
    sitting_height_cm: float | None = None,
) -> dict[str, Any]:
    """Compute Mirwald (2002) maturity offset and PHV stage with safety caps."""
    age_yrs = _safe_float(age_yrs, 22.0)
    height_cm = _safe_float(height_cm, 175.0)
    weight_kg = _safe_float(weight_kg, 72.0)
    parsed_sit = _safe_optional_float(sitting_height_cm)
    sit_h = parsed_sit if parsed_sit is not None else height_cm * 0.52
    leg_len = max(height_cm - sit_h, 10.0)
    w_h_ratio = (weight_kg / max(height_cm, 1.0)) * 100.0
    sex_l = str(sex or "male").strip().lower()

    if sex_l.startswith(("m", "ذ")):
        offset = (
            -9.236
            + 0.0002708 * (leg_len * sit_h)
            - 0.001663 * (age_yrs * leg_len)
            + 0.007216 * (age_yrs * sit_h)
            + 0.02292 * w_h_ratio
        )
    else:
        offset = (
            -9.376
            + 0.0001882 * (leg_len * sit_h)
            + 0.0022 * (age_yrs * leg_len)
            + 0.005841 * (age_yrs * sit_h)
            - 0.002658 * (age_yrs * weight_kg)
            + 0.07693 * w_h_ratio
        )

    if age_yrs >= 20.0:
        stage = "Post-PHV"
    elif offset < -1.0:
        stage = "Pre-PHV"
    elif offset <= 1.0:
        stage = "Circa-PHV"
    else:
        stage = "Post-PHV"

    return {
        "phv_offset_yrs": round(offset, 2),
        "phv_stage": stage,
        "max_rpe_cap": 7.0 if stage == "Pre-PHV" else (8.0 if stage == "Circa-PHV" else 10.0),
        "axial_load_restricted": stage in ("Pre-PHV", "Circa-PHV"),
    }


def _estimate_percentile(val: float, stats: dict[str, Any]) -> float:
    anchors = [
        (float(stats["p10"]), 10.0),
        (float(stats["p25"]), 25.0),
        (float(stats["p50"]), 50.0),
        (float(stats["p75"]), 75.0),
        (float(stats["p90"]), 90.0),
    ]
    if anchors[0][0] <= val <= anchors[-1][0]:
        for (x0, y0), (x1, y1) in zip(anchors, anchors[1:]):
            if val <= x1:
                if x1 == x0:
                    return y0
                return y0 + (val - x0) / (x1 - x0) * (y1 - y0)

    mean = float(stats.get("mean", anchors[2][0]))
    std = max(float(stats.get("std", 1.0)), 1e-6)
    z = (val - mean) / std
    cdf_pct = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))) * 100.0
    if val < anchors[0][0]:
        return max(1.0, min(10.0, cdf_pct))
    return max(90.0, min(99.0, cdf_pct))


def profile_sport_weaknesses(sport: str, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compare athletic test metrics against sport_benchmarks.json (lower_is_better aware)."""
    benchmarks = _load_sport_benchmarks()
    sports_map = benchmarks.get("sports", {})
    sport_key = "Football"
    if sport:
        for k in sports_map:
            if k.lower() == str(sport).strip().lower():
                sport_key = k
                break

    sport_stats = sports_map.get(sport_key, sports_map["Football"]).get("metrics", {})
    sport_percentiles: dict[str, float] = {}
    weak_details: list[dict[str, Any]] = []

    for metric_name in BENCHMARK_METRICS:
        raw_val = (metrics or {}).get(metric_name)
        val = _safe_optional_float(raw_val)
        if val is None or metric_name not in sport_stats:
            continue
        stats = sport_stats[metric_name]
        raw_pct = _estimate_percentile(val, stats)
        direction = stats.get("direction", "higher_is_better")
        if direction == "lower_is_better":
            perf_pct = round(max(1.0, min(99.0, 100.0 - raw_pct)), 1)
        else:
            perf_pct = round(max(1.0, min(99.0, raw_pct)), 1)
        sport_percentiles[metric_name] = perf_pct
        if perf_pct < 40.0:
            weak_details.append({
                "metric": metric_name,
                "percentile": perf_pct,
                "value": val,
                "target_p50": float(stats["p50"]),
                "direction": direction,
            })

    weak_details.sort(key=lambda item: item["percentile"])
    weak_points = [item["metric"] for item in weak_details]
    return {
        "benchmark_sport": sport_key,
        "sport_percentiles": sport_percentiles,
        "weak_points": weak_points,
        "weak_point_details": weak_details,
    }


def _build_gym_dataframe(payload: dict[str, Any], features: list[str], defaults: dict[str, Any]) -> pd.DataFrame:
    payload = payload or {}
    row: dict[str, Any] = {col: defaults[col] for col in features}
    age = _safe_float(payload.get("age"), float(defaults.get("Age", 25.0)))
    sex_l = str(payload.get("sex") or "male").strip().lower()
    height_cm = _safe_float(payload.get("height_cm"), 175.0)
    weight_kg = _safe_float(payload.get("weight_kg"), float(defaults.get("Weight (kg)", 72.0)))
    height_m = max(height_cm / 100.0, 0.5)
    bmi = weight_kg / (height_m ** 2)

    if "Age" in row:
        row["Age"] = age
    if "Gender" in row:
        row["Gender"] = "Male" if sex_l.startswith(("m", "ذ")) else "Female"
    if "Weight (kg)" in row:
        row["Weight (kg)"] = weight_kg
    if "Height (m)" in row:
        row["Height (m)"] = round(height_m, 3)
    if "BMI" in row:
        row["BMI"] = round(bmi, 2)

    alias_pairs = {
        "Max_BPM": ("Max_BPM", "max_bpm"),
        "Avg_BPM": ("Avg_BPM", "avg_bpm"),
        "Resting_BPM": ("Resting_BPM", "resting_bpm", "resting_hr_bpm"),
        "Session_Duration (hours)": ("Session_Duration (hours)", "session_duration_hours"),
        "Workout_Type": ("Workout_Type", "workout_type"),
        "Fat_Percentage": ("Fat_Percentage", "fat_percentage"),
        "Water_Intake (liters)": ("Water_Intake (liters)", "water_intake_liters"),
        "Workout_Frequency (days/week)": ("Workout_Frequency (days/week)", "workout_frequency", "days_per_week"),
    }
    for feat, aliases in alias_pairs.items():
        if feat in row:
            val = _get_first_present(payload, aliases)
            if val is not None:
                if feat == "Workout_Type":
                    s_val = str(val).strip()
                    if s_val:
                        row[feat] = s_val
                else:
                    parsed = _safe_optional_float(val)
                    if parsed is not None:
                        row[feat] = parsed
    return pd.DataFrame([row], columns=features)


def estimate_session_calories(payload: dict[str, Any]) -> float:
    """Estimate session calories burned using trained calories_burned_model.joblib."""
    cal_art = _load_calories_artifact()
    features = list(cal_art["features"])
    df = _build_gym_dataframe(payload, features, cal_art["imputation_defaults"])
    pred = float(cal_art["model"].predict(df)[0])
    return round(max(0.0, pred), 1)


def analyze_athlete_profile(payload: dict[str, Any]) -> dict[str, Any]:
    """Return PHV stage, ML-backed injury risk tier, experience tier, contraindications, and weak points."""
    payload = payload or {}
    age = _safe_float(payload.get("age"), 22.0)
    sex = str(payload.get("sex") or "male")
    height_cm = _safe_float(payload.get("height_cm"), 175.0)
    weight_kg = _safe_float(payload.get("weight_kg"), 72.0)
    training_months = int(round(_safe_float(payload.get("training_age_months"), 12.0)))
    weekly_hours = _safe_float(payload.get("weekly_load_hours"), 4.0)
    sport_raw = payload.get("sport") or payload.get("Sport") or "Football"
    sport_norm = _normalize_sport_name(str(sport_raw))

    guardrails = _load_safety_guardrails()
    phv = compute_phv(age, sex, height_cm, weight_kg, _safe_optional_float(payload.get("sitting_height_cm")))
    injuries = _normalize_contraindications(payload.get("injury_history") or [])

    # 1. ML Injury Risk Inference (accessible vs full tiered routing)
    risk_art = _load_risk_artifact()
    use_full = any(_safe_optional_float(payload.get(k)) is not None for k in EXTENDED_RISK_KEYS)
    if use_full:
        feat_cols = list(risk_art["full_features"])
        pipe = risk_art["full_pipeline"]
        tau_high = float(risk_art["full_tau_high"])
        model_source = "ml_injury_risk_full"
    else:
        feat_cols = list(risk_art["accessible_features"])
        pipe = risk_art["accessible_pipeline"]
        tau_high = float(risk_art["accessible_tau_high"])
        model_source = "ml_injury_risk_accessible"

    defaults = risk_art["imputation_defaults"]
    row: dict[str, Any] = {col: defaults[col] for col in feat_cols}
    row["Sport"] = sport_norm

    risk_alias_map: dict[str, tuple[str, ...]] = {
        "Days_From_Start": ("Days_From_Start", "days_from_start"),
        "Previous_Performance": ("Previous_Performance", "previous_performance"),
        "Previous_Training_Load": ("Previous_Training_Load", "previous_training_load", "chronic_load"),
        "Resting_Heart_Rate_bpm": ("Resting_Heart_Rate_bpm", "resting_heart_rate_bpm", "resting_hr_bpm", "resting_bpm"),
        "Heart_Rate_Variability_ms": ("Heart_Rate_Variability_ms", "heart_rate_variability_ms", "hrv_ms"),
        "Oxygen_Saturation_pct": ("Oxygen_Saturation_pct", "oxygen_saturation_pct", "spo2"),
        "Body_Temperature_C": ("Body_Temperature_C", "body_temperature_c"),
        "Sleep_Duration_hr": ("Sleep_Duration_hr", "sleep_duration_hr", "sleep_hours", "sleep_hrs"),
        "Sleep_Quality_Score": ("Sleep_Quality_Score", "sleep_quality_score"),
        "Rest_Duration_hr": ("Rest_Duration_hr", "rest_duration_hr"),
        "Training_Load": ("Training_Load", "training_load", "acute_load"),
        "Training_Frequency_per_Week": ("Training_Frequency_per_Week", "training_frequency_per_week", "days_per_week", "workout_frequency"),
        "Fatigue_Score": ("Fatigue_Score", "fatigue_score"),
        "Recovery_Score": ("Recovery_Score", "recovery_score"),
        "Readiness_Score": ("Readiness_Score", "readiness_score"),
        "Speed_Score": ("Speed_Score", "speed_score"),
        "Strength_Score": ("Strength_Score", "strength_score"),
        "Endurance_Score": ("Endurance_Score", "endurance_score"),
        "Accuracy_Score": ("Accuracy_Score", "accuracy_score"),
        "Completion_Time_sec": ("Completion_Time_sec", "completion_time_sec"),
        "Current_Performance": ("Current_Performance", "current_performance"),
        "Training_Action_ID": ("Training_Action_ID", "training_action_id"),
        "Training_Intensity_pct": ("Training_Intensity_pct", "training_intensity_pct"),
        "Training_Duration_min": ("Training_Duration_min", "training_duration_min"),
        "Training_Volume": ("Training_Volume", "training_volume"),
    }
    for col in feat_cols:
        if col in risk_alias_map:
            val = _get_first_present(payload, risk_alias_map[col])
            parsed_val = _safe_optional_float(val)
            if parsed_val is not None:
                row[col] = parsed_val

    # Derive load/frequency/fatigue proxies from weekly_load_hours if not explicitly passed
    if _safe_optional_float(_get_first_present(payload, risk_alias_map["Training_Load"])) is None and "Training_Load" in row:
        row["Training_Load"] = min(850.0, max(100.0, weekly_hours * 75.0))
    if _safe_optional_float(_get_first_present(payload, risk_alias_map["Training_Frequency_per_Week"])) is None and "Training_Frequency_per_Week" in row:
        row["Training_Frequency_per_Week"] = min(7.0, max(2.0, round(weekly_hours / 1.5, 1)))
    if weekly_hours > 12.0:
        if _safe_optional_float(_get_first_present(payload, risk_alias_map["Fatigue_Score"])) is None and "Fatigue_Score" in row:
            row["Fatigue_Score"] = min(85.0, max(float(row["Fatigue_Score"]), 52.0 + (weekly_hours - 12.0) * 3.0))
        if _safe_optional_float(_get_first_present(payload, risk_alias_map["Readiness_Score"])) is None and "Readiness_Score" in row:
            row["Readiness_Score"] = max(30.0, min(float(row["Readiness_Score"]), 55.0 - (weekly_hours - 12.0) * 2.5))

    risk_df = pd.DataFrame([row], columns=feat_cols)
    probs_raw = pipe.predict_proba(risk_df)[0]
    classes = [str(c) for c in risk_art["classes"]]
    prob_by_cls = {cls_name: float(p) for cls_name, p in zip(classes, probs_raw)}
    p_high = prob_by_cls.get("High", 0.0)
    p_mod = prob_by_cls.get("Moderate", 0.0)
    p_low = prob_by_cls.get("Low", 0.0)

    ml_tier = "High" if p_high >= tau_high else ("Low" if p_low >= p_mod else "Moderate")
    ml_prob = p_high + 0.5 * p_mod

    # Domain risk modifier (Mirwald Circa-PHV growth-plate vulnerability, overload, injury history)
    domain_mod = 0.0
    if phv["phv_stage"] == "Circa-PHV":
        domain_mod += 0.15
    if weekly_hours > 12.0:
        domain_mod += 0.15
    if injuries:
        domain_mod += min(0.30, 0.12 * len(injuries))

    risk_prob = round(min(0.95, max(ml_prob, 0.05) + domain_mod), 2)
    if ml_tier == "High" or risk_prob >= 0.60:
        risk_tier = "High"
    elif ml_tier == "Moderate" or risk_prob >= 0.35:
        risk_tier = "Moderate"
    else:
        risk_tier = "Low"

    # 2. Experience Tier (ML gym_experience_model when gym biometrics provided, else training_age_months)
    has_gym_biometrics = any(
        (str(payload.get(k) or "").strip() != "" if k in ("Workout_Type", "workout_type") else _safe_optional_float(payload.get(k)) is not None)
        for k in GYM_BIOMETRIC_KEYS
    )
    if has_gym_biometrics:
        exp_art = _load_experience_artifact()
        exp_df = _build_gym_dataframe(payload, list(exp_art["features"]), exp_art["imputation_defaults"])
        pred_cls = int(exp_art["model"].predict(exp_df)[0])
        tier_map = exp_art["tier_map"]
        exp_tier = str(tier_map.get(pred_cls) or tier_map.get(str(pred_cls)) or "intermediate")
        exp_source = "ml_gym_experience"
    else:
        if training_months < 6:
            exp_tier = "beginner"
        elif training_months < 24:
            exp_tier = "intermediate"
        else:
            exp_tier = "advanced"
        exp_source = "training_age_months"

    # Enforce Mirwald PHV level cap (Pre-PHV & Circa-PHV cannot exceed "intermediate")
    phv_rule = guardrails["mirwald_phv_guardrails"][phv["phv_stage"]]
    allowed_levels = set(phv_rule.get("allowed_levels", ["beginner", "intermediate", "advanced"]))
    if exp_tier not in allowed_levels:
        exp_tier = "intermediate" if "intermediate" in allowed_levels else "beginner"

    # 3. Sport Weakness Profiling
    bench_metrics: dict[str, Any] = {}
    if isinstance(payload.get("performance_metrics"), dict):
        bench_metrics.update(payload["performance_metrics"])
    for m_name in BENCHMARK_METRICS:
        if payload.get(m_name) is not None:
            bench_metrics[m_name] = payload[m_name]
    weakness_info = profile_sport_weaknesses(sport_norm, bench_metrics)

    return {
        **phv,
        "injury_risk_prob": risk_prob,
        "risk_tier": risk_tier,
        "experience_tier": exp_tier,
        "contraindications": injuries,
        "model_source": model_source,
        "experience_model_source": exp_source,
        "ml_risk_probabilities": {
            "High": round(p_high, 4),
            "Moderate": round(p_mod, 4),
            "Low": round(p_low, 4),
        },
        "weak_points": weakness_info["weak_points"],
        "weak_point_details": weakness_info["weak_point_details"],
        "sport_percentiles": weakness_info["sport_percentiles"],
        "progression_pct_cap": float(phv_rule["progression_pct_cap"]),
        "max_1rm_pct": int(phv_rule["max_1rm_pct"]),
        "phv_guidance_en": phv_rule["en_guidance"],
        "phv_guidance_ar": phv_rule["ar_guidance"],
    }
