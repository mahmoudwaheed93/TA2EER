"""Unit tests for Milestone M1: canonicalized data, knowledge base, and leak-free ML artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.data_pipeline.taxonomy_and_arabic import BODYMAP_SVG_KEYS, CANONICAL_MUSCLE_SET
from ml.recommender.nutrition_planner import generate_nutrition_plan

LEAKY_ATHLETE_COLS = {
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
}


def test_exercises_master_canonical_invariants() -> None:
    path = ROOT / "data" / "processed" / "exercises_master.json"
    assert path.exists()
    exercises = json.loads(path.read_text(encoding="utf-8"))
    assert len(exercises) == 1486

    ids = [e["id"] for e in exercises]
    assert len(set(ids)) == 1486
    assert sum(1 for e in exercises if e["source"] == "repdb") == 708
    assert sum(1 for e in exercises if e["source"] == "free-exercise-db") == 778

    for ex in exercises:
        prim = set(ex["primaryMuscles"])
        sec = set(ex["secondaryMuscles"])
        assert prim.issubset(CANONICAL_MUSCLE_SET), f"Bad primary in {ex['id']}: {prim - CANONICAL_MUSCLE_SET}"
        assert sec.issubset(CANONICAL_MUSCLE_SET), f"Bad secondary in {ex['id']}: {sec - CANONICAL_MUSCLE_SET}"
        assert ex["name"]
        assert ex["name_ar"]
        assert len(ex["primaryMuscles_ar"]) == len(ex["primaryMuscles"])
        assert len(ex["secondaryMuscles_ar"]) == len(ex["secondaryMuscles"])
        assert "raw_primaryMuscles" in ex and "raw_secondaryMuscles" in ex
        assert ex["level"] in {"beginner", "intermediate", "advanced"}
        assert float(ex["met"]) > 0
        assert isinstance(ex["description_en"], str)
        assert isinstance(ex["tips_en"], list)
        assert isinstance(ex["bodymap_regions"], list)
        assert set(ex["bodymap_regions"]).issubset(BODYMAP_SVG_KEYS)
        for rel_img in ex["images"]:
            assert (ROOT / rel_img).exists(), f"Missing image {rel_img} for {ex['id']}"

    # Verify all 24 .glb models on disk have exact matches
    glb_dir = ROOT / "frontend_3d" / "models_glb" / "pack" / "models"
    disk_glbs = {p.stem for p in glb_dir.glob("*.glb")}
    assert len(disk_glbs) == 24
    exact_glbs = {e["glb_id"] for e in exercises if e.get("glb_match_type") == "exact"}
    assert disk_glbs.issubset(exact_glbs)
    variant_count = sum(1 for e in exercises if e.get("glb_match_type") == "variant")
    assert variant_count > 50

    # Safety tag spot-checks
    by_name = {e["name"]: e for e in exercises}
    assert "no_axial_load" not in by_name["Barbell Squat"]["tags"]
    assert "knee_safe" not in by_name["Barbell Squat"]["tags"]
    assert "no_axial_load" not in by_name["Barbell Deadlift"]["tags"]
    assert "hamstring_safe" not in by_name["Barbell Deadlift"]["tags"]
    assert "knee_safe" not in by_name["Barbell Lunge"]["tags"]
    assert "knee_safe" not in by_name["Barbell Reverse Lunge"]["tags"]
    assert "no_axial_load" in by_name["Dumbbell Bicep Curl"]["tags"]
    assert "knee_safe" in by_name["Dumbbell Bicep Curl"]["tags"]
    assert "elbow_safe" not in by_name["Dumbbell Bicep Curl"]["tags"]
    assert {"no_axial_load", "knee_safe", "shoulder_safe", "lower_back_safe", "elbow_safe", "ankle_safe", "hamstring_safe"}.issubset(
        set(by_name["Plank"]["tags"])
    )
    assert "shoulder_safe" not in by_name["Barbell Overhead Press"]["tags"]
    assert "no_axial_load" not in by_name["Barbell Overhead Press"]["tags"]
    assert "lower_back_safe" not in by_name["Back Extension"]["tags"]
    assert "ankle_safe" not in by_name["Bodyweight Calf Raise"]["tags"]
    assert "hamstring_safe" not in by_name["Romanian Deadlift"]["tags"]
    assert "knee_safe" in by_name["Romanian Deadlift"]["tags"]

    # Every sport in sport_demands.json has >= 100 matching exercises from both sources
    sports = json.loads((ROOT / "data" / "knowledge_graph" / "sport_demands.json").read_text(encoding="utf-8"))
    for sport, info in sports.items():
        pm = set(info["priority_muscles"])
        rep_cnt = sum(1 for e in exercises if e["source"] == "repdb" and (set(e["primaryMuscles"]) & pm))
        free_cnt = sum(1 for e in exercises if e["source"] == "free-exercise-db" and (set(e["primaryMuscles"]) & pm))
        assert rep_cnt >= 100, f"{sport} repdb match too low: {rep_cnt}"
        assert free_cnt >= 100, f"{sport} free-exercise-db match too low: {free_cnt}"


def test_egyptian_meals_expanded_and_compatible() -> None:
    meals = json.loads((ROOT / "data" / "processed" / "egyptian_meals.json").read_text(encoding="utf-8"))
    assert 30 <= len(meals) <= 40
    timings = {m["timing"] for m in meals}
    assert timings == {"breakfast", "lunch", "pre_workout", "post_workout", "dinner", "snack"}

    for m in meals:
        for k in ("id", "name_ar", "name_en", "timing", "prep_ar", "prep_en", "ingredients_ar", "ingredients_en", "dietary_tags", "goal_tags", "budget_tier"):
            assert m.get(k), f"Missing {k} in {m.get('id')}"
        assert m["calories"] > 0
        assert m["protein_g"] >= 0 and m["carbs_g"] >= 0 and m["fats_g"] >= 0
        approx_kcal = 4 * m["protein_g"] + 4 * m["carbs_g"] + 9 * m["fats_g"]
        assert abs(approx_kcal - m["calories"]) <= 120, f"Macro/kcal mismatch in {m['id']}"

    plan = generate_nutrition_plan(weight_kg=75, height_cm=178, age=22, sex="male", goal="performance")
    assert plan["target_calories"] > 0
    assert set(plan["daily_meals"].keys()) == {"breakfast", "lunch", "pre_workout", "dinner"}


def test_sport_benchmarks_coverage_and_ordering() -> None:
    benchmarks = json.loads((ROOT / "data" / "processed" / "sport_benchmarks.json").read_text(encoding="utf-8"))
    sports_demands = json.loads((ROOT / "data" / "knowledge_graph" / "sport_demands.json").read_text(encoding="utf-8"))

    sports = benchmarks["sports"]
    assert len(sports) == 14
    assert set(sports_demands.keys()).issubset(set(sports.keys()))
    assert "Cricket" in sports

    empirical = [k for k, v in sports.items() if v["source"] == "empirical_dataset"]
    mapped = [k for k, v in sports.items() if v["source"] == "mapped_prior"]
    assert len(empirical) == 8
    assert len(mapped) == 6

    for sport_name, s_data in sports.items():
        assert set(s_data["metrics"].keys()) == set(benchmarks["metrics_direction"].keys())
        assert s_data["metrics"]["running_time_sec"]["direction"] == "lower_is_better"
        for m_name, stats in s_data["metrics"].items():
            if m_name != "running_time_sec":
                assert stats["direction"] == "higher_is_better"
            assert stats["p10"] <= stats["p25"] <= stats["p50"] <= stats["p75"] <= stats["p90"], f"{sport_name} {m_name}"


def test_safety_guardrails_structure() -> None:
    sg = json.loads((ROOT / "data" / "knowledge_graph" / "safety_guardrails.json").read_text(encoding="utf-8"))
    sports_demands = json.loads((ROOT / "data" / "knowledge_graph" / "sport_demands.json").read_text(encoding="utf-8"))

    phv = sg["mirwald_phv_guardrails"]
    assert phv["Pre-PHV"]["max_rpe_cap"] == 7.0 and phv["Pre-PHV"]["axial_load_restricted"] is True
    assert phv["Circa-PHV"]["max_rpe_cap"] == 8.0 and phv["Circa-PHV"]["axial_load_restricted"] is True
    assert phv["Post-PHV"]["max_rpe_cap"] == 10.0 and phv["Post-PHV"]["axial_load_restricted"] is False

    contras = sg["contraindication_rules"]
    for key, tag in (
        ("axial_load", "no_axial_load"),
        ("knee", "knee_safe"),
        ("shoulder", "shoulder_safe"),
        ("lower_back", "lower_back_safe"),
        ("elbow", "elbow_safe"),
        ("ankle", "ankle_safe"),
        ("hamstring", "hamstring_safe"),
    ):
        assert contras[key]["required_safety_tag"] == tag

    assert set(sports_demands.keys()) == set(sg["sport_injury_profiles"].keys())
    assert sg["acwr_and_fatigue_guardrails"]["acwr_danger_threshold"] == 1.5
    assert sg["chatbot_scope_rules"]["medical_escalation_keywords"]


def test_ml_manifest_and_models_leak_free_inference() -> None:
    manifest_path = ROOT / "models" / "model_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "models" in manifest
    assert "data/raw/kaggle_college_injury/sports_injury_detection_dataset.csv" in manifest["excluded_datasets"]

    expected_keys = {
        "injury_risk_model",
        "performance_predictor",
        "gym_experience_model",
        "calories_burned_model",
        "rl_training_policy",
    }
    assert set(manifest["models"].keys()) == expected_keys

    # 1. Injury Risk Model
    risk_art = joblib.load(ROOT / "models" / "injury_risk_model.joblib")
    assert not (set(risk_art["full_features"]) & LEAKY_ATHLETE_COLS)
    assert not (set(risk_art["accessible_features"]) & LEAKY_ATHLETE_COLS)
    assert risk_art["metrics"]["full"]["high_recall"] >= 0.55
    assert risk_art["metrics"]["accessible"]["high_recall"] >= 0.55

    acc_row = pd.DataFrame([{
        "Sport": "Football",
        "Previous_Performance": 75.0,
        "Previous_Training_Load": 380.0,
        "Sleep_Duration_hr": 6.5,
        "Rest_Duration_hr": 18.0,
        "Training_Load": 520.0,
        "Training_Frequency_per_Week": 5.0,
        "Fatigue_Score": 68.0,
        "Readiness_Score": 52.0,
    }])
    probs_acc = risk_art["accessible_pipeline"].predict_proba(acc_row)[0]
    assert np.isclose(probs_acc.sum(), 1.0, atol=1e-4)
    assert not np.isnan(probs_acc).any()

    full_row_missing_vitals = pd.DataFrame([{col: risk_art["imputation_defaults"][col] for col in risk_art["full_features"]}])
    full_row_missing_vitals["Heart_Rate_Variability_ms"] = np.nan
    probs_full = risk_art["full_pipeline"].predict_proba(full_row_missing_vitals)[0]
    assert np.isclose(probs_full.sum(), 1.0, atol=1e-4)
    assert not np.isnan(probs_full).any()

    # 2. Performance Predictor
    perf_art = joblib.load(ROOT / "models" / "performance_predictor.joblib")
    assert not (set(perf_art["features"]) & LEAKY_ATHLETE_COLS)
    assert perf_art["metrics"]["next_performance"]["r2"] >= 0.80
    assert perf_art["metrics"]["next_fatigue"]["r2"] >= 0.80

    acc_perf_row = acc_row.copy()
    acc_perf_row["Training_Action_ID"] = 2
    acc_perf_row["Training_Intensity_pct"] = 75.0
    acc_perf_row["Training_Duration_min"] = 60.0
    pred_p = perf_art["accessible_next_performance_model"].predict(acc_perf_row)[0]
    pred_f = perf_art["accessible_next_fatigue_model"].predict(acc_perf_row)[0]
    assert np.isfinite(pred_p) and np.isfinite(pred_f)

    # 3. Gym Experience Model (excl. Calories_Burned)
    exp_art = joblib.load(ROOT / "models" / "gym_experience_model.joblib")
    assert "Calories_Burned" not in exp_art["features"]
    assert "Experience_Level" not in exp_art["features"]
    assert exp_art["metrics"]["accuracy"] >= 0.86
    gym_row = pd.DataFrame([{col: exp_art["imputation_defaults"][col] for col in exp_art["features"]}])
    exp_pred = int(exp_art["model"].predict(gym_row)[0])
    assert exp_pred in exp_art["tier_map"]

    # 4. Calories Burned Model (excl. Experience_Level)
    cal_art = joblib.load(ROOT / "models" / "calories_burned_model.joblib")
    assert "Experience_Level" not in cal_art["features"]
    assert "Calories_Burned" not in cal_art["features"]
    assert cal_art["metrics"]["r2"] >= 0.98
    cal_pred = float(cal_art["model"].predict(gym_row)[0])
    assert np.isfinite(cal_pred) and cal_pred > 0

    # 5. RL Training Policy
    rl_art = joblib.load(ROOT / "models" / "rl_training_policy.joblib")
    assert not (set(rl_art["state_features"]) & LEAKY_ATHLETE_COLS)
    assert rl_art["metrics"]["oof_reward_lift"] > 0.0
    rl_row = pd.DataFrame([{col: rl_art["imputation_defaults"][col] for col in rl_art["state_features"]}])
    rewards = {aid: float(m.predict(rl_row)[0]) for aid, m in rl_art["reward_models"].items()}
    best_aid = max(rewards, key=rewards.get)
    assert best_aid in rl_art["action_map"]
