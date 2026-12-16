"""Tier 1 E2E Tests: Isolated happy-path verification across Features F1-F10 (72 tests)."""
from __future__ import annotations

import json
import re
from typing import Any

import pytest

from tests.e2e.conftest import (
    EXPECTED_SPORTS,
    MEAL_TIMINGS,
    MODEL_MANIFEST_PATH,
    MODELS_DIR,
    extract_exercises_list,
    extract_sports_map,
    extract_swap_alternatives,
    make_synthetic_landmarks,
    read_exercise_image_b64,
    read_exercise_image_bytes,
)

pytestmark = [pytest.mark.tier1, pytest.mark.live]


# =============================================================================
# F1: Service Health, Lifespan Readiness & Catalog Discovery (18 tests)
# =============================================================================


def test_f1_health_endpoint_ok(e2e_client: Any) -> None:
    resp = e2e_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["service"] == "TA2EER AI Engine"


def test_f1_sports_catalog_lists_all_13_sports(e2e_client: Any) -> None:
    resp = e2e_client.get("/api/v1/sports")
    assert resp.status_code == 200
    sports_map = extract_sports_map(resp.json())
    assert set(EXPECTED_SPORTS.keys()).issubset(set(sports_map.keys()))
    assert len(sports_map) == 13


@pytest.mark.parametrize("sport_name,expected_ar", list(EXPECTED_SPORTS.items()))
def test_f1_sport_catalog_entry_has_arabic_and_demands(
    e2e_client: Any, sport_name: str, expected_ar: str
) -> None:
    resp = e2e_client.get("/api/v1/sports")
    assert resp.status_code == 200
    sports_map = extract_sports_map(resp.json())
    assert sport_name in sports_map
    entry = sports_map[sport_name]
    assert entry["ar_name"] == expected_ar
    assert isinstance(entry.get("demands"), dict) and len(entry["demands"]) >= 5
    assert isinstance(entry.get("priority_muscles"), list) and len(entry["priority_muscles"]) >= 4


def test_f1_exercises_catalog_pagination_and_equipment_filter(e2e_client: Any) -> None:
    resp = e2e_client.get("/api/v1/exercises", params={"limit": 25, "offset": 0})
    assert resp.status_code == 200
    items = extract_exercises_list(resp.json())
    assert len(items) == 25
    for item in items:
        assert "id" in item and "name" in item
        assert isinstance(item.get("primaryMuscles"), list)

    filtered = e2e_client.get(
        "/api/v1/exercises", params={"equipment": "dumbbell", "limit": 15}
    )
    assert filtered.status_code == 200
    filtered_items = extract_exercises_list(filtered.json())
    assert len(filtered_items) >= 1
    for item in filtered_items:
        assert "dumbbell" in str(item.get("equipment", "")).lower()


@pytest.mark.parametrize(
    "exercise_id,expected_name",
    [
        ("repdb_romanian-deadlift", "Romanian Deadlift"),
        ("free_Barbell_Squat", "Barbell Squat"),
    ],
)
def test_f1_exercises_catalog_get_by_id(
    e2e_client: Any, exercise_id: str, expected_name: str
) -> None:
    resp = e2e_client.get(f"/api/v1/exercises/{exercise_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == exercise_id
    assert data["name"] == expected_name
    assert isinstance(data.get("primaryMuscles"), list) and len(data["primaryMuscles"]) >= 1


# =============================================================================
# F2: Mirwald PHV Maturity Offset & Youth Safety Guardrails (5 tests)
# =============================================================================


def test_f2_phv_male_pre_phv_guardrails(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 11.5,
            "sex": "male",
            "height_cm": 142.0,
            "weight_kg": 35.0,
            "training_age_months": 4,
            "weekly_load_hours": 3.0,
            "injury_history": [],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["phv_stage"] == "Pre-PHV"
    assert data["phv_offset_yrs"] < -1.0
    assert data["max_rpe_cap"] == 7.0
    assert data["axial_load_restricted"] is True


def test_f2_phv_female_pre_phv_guardrails(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 10.5,
            "sex": "female",
            "height_cm": 138.0,
            "weight_kg": 32.0,
            "training_age_months": 3,
            "weekly_load_hours": 3.5,
            "injury_history": [],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["phv_stage"] == "Pre-PHV"
    assert data["phv_offset_yrs"] < -1.0
    assert data["max_rpe_cap"] == 7.0
    assert data["axial_load_restricted"] is True


def test_f2_phv_male_circa_phv_guardrails(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 14.0,
            "sex": "male",
            "height_cm": 164.0,
            "weight_kg": 54.0,
            "training_age_months": 14,
            "weekly_load_hours": 6.0,
            "injury_history": [],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["phv_stage"] == "Circa-PHV"
    assert -1.0 <= data["phv_offset_yrs"] <= 1.0
    assert data["max_rpe_cap"] == 8.0
    assert data["axial_load_restricted"] is True


def test_f2_phv_female_circa_phv_guardrails(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 12.5,
            "sex": "female",
            "height_cm": 155.0,
            "weight_kg": 46.0,
            "training_age_months": 10,
            "weekly_load_hours": 5.0,
            "injury_history": [],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["phv_stage"] == "Circa-PHV"
    assert -1.0 <= data["phv_offset_yrs"] <= 1.0
    assert data["max_rpe_cap"] == 8.0
    assert data["axial_load_restricted"] is True


def test_f2_phv_adult_post_phv_unrestricted(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 24.0,
            "sex": "male",
            "height_cm": 180.0,
            "weight_kg": 78.0,
            "sitting_height_cm": 93.6,
            "training_age_months": 36,
            "weekly_load_hours": 6.0,
            "injury_history": [],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["phv_stage"] == "Post-PHV"
    assert data["max_rpe_cap"] == 10.0
    assert data["axial_load_restricted"] is False


# =============================================================================
# F3: ML-Backed Injury Risk, Experience Tier & Weakness Profiling (5 tests)
# =============================================================================


def test_f3_model_manifest_exists_and_artifacts_present() -> None:
    assert MODEL_MANIFEST_PATH.exists(), f"Missing {MODEL_MANIFEST_PATH}"
    manifest = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert "version" in manifest and "created_at" in manifest
    models = manifest.get("models")
    assert isinstance(models, dict)
    for required_model in ("injury_risk_model", "performance_predictor"):
        assert required_model in models, f"{required_model} missing from model_manifest.json"
        meta = models[required_model]
        assert isinstance(meta.get("features"), list) and len(meta["features"]) >= 1
        assert "target" in meta
        assert isinstance(meta.get("metrics"), dict) and len(meta["metrics"]) >= 1
        model_path = MODELS_DIR.parent / meta["path"] if not str(meta["path"]).startswith("/") else MODELS_DIR / meta["path"]
        if not model_path.exists():
            model_path = MODELS_DIR / model_path.name
        assert model_path.exists(), f"Saved model artifact missing: {meta['path']}"


def test_f3_profile_experience_tier_beginner(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 22.0,
            "sex": "male",
            "height_cm": 176.0,
            "weight_kg": 72.0,
            "training_age_months": 2,
            "weekly_load_hours": 3.0,
            "injury_history": [],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["experience_tier"] == "beginner"


def test_f3_profile_experience_tier_advanced(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 25.0,
            "sex": "male",
            "height_cm": 182.0,
            "weight_kg": 80.0,
            "training_age_months": 36,
            "weekly_load_hours": 8.0,
            "injury_history": [],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["experience_tier"] == "advanced"


def test_f3_profile_risk_scoring_and_ml_source(e2e_client: Any) -> None:
    low_resp = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 23.0,
            "sex": "male",
            "height_cm": 178.0,
            "weight_kg": 74.0,
            "training_age_months": 24,
            "weekly_load_hours": 4.0,
            "injury_history": [],
        },
    )
    high_resp = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 23.0,
            "sex": "male",
            "height_cm": 178.0,
            "weight_kg": 74.0,
            "training_age_months": 12,
            "weekly_load_hours": 18.0,
            "injury_history": ["Knee", "Ankle"],
        },
    )
    assert low_resp.status_code == 200 and high_resp.status_code == 200
    low_data = low_resp.json()
    high_data = high_resp.json()

    assert 0.0 <= low_data["injury_risk_prob"] <= 1.0
    assert 0.0 <= high_data["injury_risk_prob"] <= 1.0
    assert high_data["injury_risk_prob"] > low_data["injury_risk_prob"]
    assert high_data["risk_tier"] in ("Medium", "High")
    assert high_data["contraindications"] == ["knee", "ankle"]
    assert "model_source" in high_data
    assert "ml" in str(high_data["model_source"]).lower() or "joblib" in str(high_data["model_source"]).lower() or "hybrid" in str(high_data["model_source"]).lower()


def test_f3_profile_accepts_wearable_and_sport_fields(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 21.0,
            "sex": "male",
            "height_cm": 179.0,
            "weight_kg": 73.0,
            "training_age_months": 18,
            "weekly_load_hours": 7.0,
            "injury_history": [],
            "sport": "Football",
            "resting_hr": 54,
            "hrv_ms": 78,
            "sprint_speed_mps": 8.1,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["risk_tier"] in ("Low", "Medium", "High")
    assert data["experience_tier"] in ("beginner", "intermediate", "advanced")
    assert "weak_points" in data


# =============================================================================
# F4: Sport-Specific Safe Workout Planning across Sports & Goals (8 tests)
# =============================================================================


@pytest.mark.parametrize("sport", ["Football", "Swimming", "Weightlifting", "Boxing"])
def test_f4_plan_core_sports_happy_path(e2e_client: Any, sport: str) -> None:
    resp = e2e_client.post(
        "/api/v1/recommend/plan",
        json={
            "sport": sport,
            "goal": "strength",
            "days_per_week": 3,
            "experience_tier": "intermediate",
            "contraindications": [],
            "axial_load_restricted": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["sport"] == sport
    assert data["sport_ar"] == EXPECTED_SPORTS[sport]
    assert data["days_per_week"] == 3
    assert len(data["weekly_plan"]) == 3
    for day in data["weekly_plan"]:
        assert "day" in day and "focus" in day
        assert isinstance(day["exercises"], list) and len(day["exercises"]) >= 3
        for ex in day["exercises"]:
            for key in ("exercise_id", "name", "sets", "reps", "rest_sec", "primaryMuscles", "secondaryMuscles"):
                assert key in ex


@pytest.mark.parametrize(
    "goal,expected_sets,expected_reps,expected_rest",
    [
        ("strength", 4, "4-6", 120),
        ("power", 4, "3-5", 150),
        ("hypertrophy", 3, "8-12", 75),
        ("endurance", 3, "15-20", 45),
    ],
)
def test_f4_plan_goal_nsca_prescription(
    e2e_client: Any,
    goal: str,
    expected_sets: int,
    expected_reps: str,
    expected_rest: int,
) -> None:
    resp = e2e_client.post(
        "/api/v1/recommend/plan",
        json={
            "sport": "Football",
            "goal": goal,
            "days_per_week": 3,
            "experience_tier": "intermediate",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["goal"] == goal
    first_ex = data["weekly_plan"][0]["exercises"][0]
    assert first_ex["sets"] == expected_sets
    assert first_ex["reps"] == expected_reps
    assert first_ex["rest_sec"] == expected_rest


# =============================================================================
# F5: Cosine-Similarity Safe Exercise Swapping (5 tests)
# =============================================================================


def test_f5_swap_barbell_squat_equipment_busy(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/recommend/swap-exercise",
        json={
            "exercise_id": "free_Barbell_Squat",
            "reason": "equipment_busy",
            "experience_tier": "intermediate",
        },
    )
    assert resp.status_code == 200
    alts = extract_swap_alternatives(resp.json())
    assert len(alts) >= 1
    assert all(a["exercise_id"] != "free_Barbell_Squat" for a in alts)
    assert all("name" in a and "primaryMuscles" in a for a in alts)


def test_f5_swap_repdb_romanian_deadlift(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/recommend/swap-exercise",
        json={
            "exercise_id": "repdb_romanian-deadlift",
            "reason": "discomfort",
            "experience_tier": "intermediate",
        },
    )
    assert resp.status_code == 200
    alts = extract_swap_alternatives(resp.json())
    assert len(alts) >= 1
    assert all(a["exercise_id"] != "repdb_romanian-deadlift" for a in alts)


def test_f5_swap_repdb_push_up(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/recommend/swap-exercise",
        json={
            "exercise_id": "repdb_push-up",
            "reason": "variety",
            "experience_tier": "beginner",
        },
    )
    assert resp.status_code == 200
    alts = extract_swap_alternatives(resp.json())
    assert len(alts) >= 1
    assert all(a["exercise_id"] != "repdb_push-up" for a in alts)


def test_f5_swap_respects_dumbbell_equipment(
    e2e_client: Any, exercises_by_id: dict[str, dict[str, Any]]
) -> None:
    resp = e2e_client.post(
        "/api/v1/recommend/swap-exercise",
        json={
            "exercise_id": "free_Barbell_Squat",
            "reason": "equipment_busy",
            "equipment": ["dumbbell"],
            "experience_tier": "intermediate",
        },
    )
    assert resp.status_code == 200
    alts = extract_swap_alternatives(resp.json())
    assert len(alts) >= 1
    allowed = {"dumbbell", "bodyweight", "body only", "none", ""}
    for alt in alts:
        ex_meta = exercises_by_id.get(alt["exercise_id"], {})
        eq = str(alt.get("equipment") or ex_meta.get("equipment", "")).lower()
        assert eq in allowed, f"Unexpected equipment {eq!r} in swap result {alt}"


def test_f5_swap_returns_similarity_or_muscle_alignment(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/recommend/swap-exercise",
        json={
            "exercise_id": "repdb_dumbbell-shoulder-press",
            "reason": "equipment_busy",
            "experience_tier": "intermediate",
        },
    )
    assert resp.status_code == 200
    alts = extract_swap_alternatives(resp.json())
    assert len(alts) >= 1
    first = alts[0]
    assert isinstance(first.get("primaryMuscles"), list) and len(first["primaryMuscles"]) >= 1
    if "similarity" in first:
        assert 0.0 <= float(first["similarity"]) <= 1.0


# =============================================================================
# F6: Egyptian Sports Nutrition & Macro Optimization (6 tests)
# =============================================================================


def test_f6_nutrition_male_performance_mifflin_st_jeor(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={
            "weight_kg": 80.0,
            "height_cm": 180.0,
            "age": 25,
            "sex": "male",
            "goal": "performance",
            "training_days_per_week": 4,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    # BMR = 10*80 + 6.25*180 - 5*25 + 5 = 800 + 1125 - 125 + 5 = 1805; * 1.55 = 2797.75 -> 2798
    assert abs(data["target_calories"] - 2798) <= 5
    macros = data["macros"]
    assert macros["protein_g"] == round(80.0 * 1.8)
    assert macros["fats_g"] > 0 and macros["carbs_g"] >= 50


def test_f6_nutrition_female_performance_mifflin_st_jeor(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={
            "weight_kg": 60.0,
            "height_cm": 165.0,
            "age": 24,
            "sex": "female",
            "goal": "performance",
            "training_days_per_week": 4,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    # BMR = 600 + 1031.25 - 120 - 161 = 1350.25; * 1.55 = 2092.89 -> 2093
    assert abs(data["target_calories"] - 2093) <= 5
    assert data["macros"]["protein_g"] == round(60.0 * 1.8)


def test_f6_nutrition_goal_hypertrophy_surplus(e2e_client: Any) -> None:
    base = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={"weight_kg": 75, "height_cm": 178, "age": 22, "sex": "male", "goal": "performance", "training_days_per_week": 4},
    ).json()
    bulk = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={"weight_kg": 75, "height_cm": 178, "age": 22, "sex": "male", "goal": "hypertrophy", "training_days_per_week": 4},
    ).json()
    assert abs((bulk["target_calories"] - base["target_calories"]) - 300) <= 2


def test_f6_nutrition_goal_fat_loss_deficit(e2e_client: Any) -> None:
    base = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={"weight_kg": 75, "height_cm": 178, "age": 22, "sex": "male", "goal": "performance", "training_days_per_week": 4},
    ).json()
    cut = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={"weight_kg": 75, "height_cm": 178, "age": 22, "sex": "male", "goal": "fat_loss", "training_days_per_week": 4},
    ).json()
    assert abs((base["target_calories"] - cut["target_calories"]) - 400) <= 2


def test_f6_nutrition_all_four_egyptian_meal_timings(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={"weight_kg": 74, "height_cm": 178, "age": 20, "sex": "male", "goal": "performance", "training_days_per_week": 4},
    )
    assert resp.status_code == 200
    meals = resp.json()["daily_meals"]
    for timing in MEAL_TIMINGS:
        assert timing in meals
        m = meals[timing]
        for key in ("id", "name_ar", "timing", "calories", "protein_g", "carbs_g", "fats_g", "prep_ar"):
            assert key in m
        assert m["timing"] == timing


def test_f6_nutrition_activity_multiplier_scales_with_days(e2e_client: Any) -> None:
    low = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={"weight_kg": 74, "height_cm": 178, "age": 22, "sex": "male", "goal": "performance", "training_days_per_week": 2},
    ).json()
    high = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={"weight_kg": 74, "height_cm": 178, "age": 22, "sex": "male", "goal": "performance", "training_days_per_week": 6},
    ).json()
    assert high["target_calories"] > low["target_calories"]
    ratio = high["target_calories"] / low["target_calories"]
    assert abs(ratio - (1.725 / 1.375)) <= 0.02


# =============================================================================
# F7: Closed-Loop Session Adaptation, ACWR & PHV Progression Caps (5 tests)
# =============================================================================


def test_f7_adapt_fresh_post_phv_progresses(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/adapt/log-session",
        json={
            "sleep_hrs": 8.5,
            "soreness_1_10": 1,
            "rpe_avg": 6.0,
            "acute_load": 390.0,
            "chronic_load": 380.0,
            "phv_stage": "Post-PHV",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["readiness_score"] >= 80.0
    assert data["fatigue_state"] == "Fresh"
    assert data["recommended_action"] == "progress"
    assert data["delta_load_pct"] == 5.0
    assert data["deload_flag"] is False


def test_f7_adapt_moderate_fatigue_state(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/adapt/log-session",
        json={
            "sleep_hrs": 6.5,
            "soreness_1_10": 5,
            "rpe_avg": 7.5,
            "acute_load": 400.0,
            "chronic_load": 380.0,
            "phv_stage": "Post-PHV",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert 45.0 <= data["readiness_score"] < 75.0
    assert data["fatigue_state"] == "Moderate"
    assert data["deload_flag"] is False


def test_f7_adapt_high_fatigue_triggers_deload(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/adapt/log-session",
        json={
            "sleep_hrs": 4.0,
            "soreness_1_10": 9,
            "rpe_avg": 9.5,
            "acute_load": 450.0,
            "chronic_load": 380.0,
            "phv_stage": "Post-PHV",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["fatigue_state"] == "High"
    assert data["recommended_action"] == "deload"
    assert data["delta_load_pct"] == -10.0
    assert data["deload_flag"] is True


def test_f7_adapt_good_camera_rom_allows_positive_progression(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/adapt/log-session",
        json={
            "sleep_hrs": 8.5,
            "soreness_1_10": 2,
            "rpe_avg": 6.0,
            "acute_load": 380.0,
            "chronic_load": 380.0,
            "phv_stage": "Post-PHV",
            "rom_completion_rate": 0.96,
            "rejected_reps": 0,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["delta_load_pct"] > 0.0
    assert data["deload_flag"] is False


def test_f7_adapt_accepts_sport_and_emits_ml_policy_fields(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/adapt/log-session",
        json={
            "sleep_hrs": 7.8,
            "soreness_1_10": 3,
            "rpe_avg": 6.8,
            "acute_load": 410.0,
            "chronic_load": 390.0,
            "phv_stage": "Post-PHV",
            "sport": "Football",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    for key in ("readiness_score", "acwr", "fatigue_state", "recommended_action", "delta_load_pct", "deload_flag"):
        assert key in data
    assert "predicted_next_performance" in data or "recommended_training_type" in data


# =============================================================================
# F8: 3D Anatomy Mapping & .glb Rig/Bodymap Integration (8 tests)
# =============================================================================


@pytest.mark.parametrize(
    "exercise_id",
    [
        "squat",
        "bicep_curl",
        "romanian_deadlift",
        "repdb_romanian-deadlift",
        "repdb_push-up",
        "repdb_dumbbell-shoulder-press",
        "free_Barbell_Squat",
        "free_Zottman_Preacher_Curl",
    ],
)
def test_f8_anatomy_map_happy_path(e2e_client: Any, exercise_id: str) -> None:
    resp = e2e_client.get(f"/api/v1/anatomy/map/{exercise_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["exercise_id"] == exercise_id
    assert isinstance(data.get("name"), str) and len(data["name"]) > 0
    highlights = data.get("mesh_highlights")
    assert isinstance(highlights, list) and len(highlights) >= 1
    for h in highlights:
        assert re.fullmatch(r"[a-z0-9_]+", h["mesh_name"])
        if h["role"] == "primary":
            assert h["hex_color"] == "#FF2A2A"
            assert h["emissive_intensity"] == 0.85
        elif h["role"] == "secondary":
            assert h["hex_color"] == "#FF8C00"
            assert h["emissive_intensity"] == 0.45


# =============================================================================
# F9: Real-Time MediaPipe Vision Pose, 3D Angles & ROM Rep Counter (6 tests)
# =============================================================================


@pytest.mark.vision
def test_f9_vision_analyze_frame_multipart_real_squat(e2e_client: Any) -> None:
    img_bytes = read_exercise_image_bytes("squat_start")
    resp = e2e_client.post(
        "/api/v1/vision/analyze-frame",
        files={"file": ("squat_0.jpg", img_bytes, "image/jpeg")},
        data={"exercise_id": "squat", "reset": "true"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["pose_detected"] is True
    assert isinstance(data.get("angles"), dict) and len(data["angles"]) >= 1
    assert 0.0 < float(data["primary_angle"]) <= 180.0
    assert isinstance(data.get("landmarks_3d"), (list, dict)) and len(data["landmarks_3d"]) > 0
    assert data["current_phase"] in ("UP", "MOVING", "DOWN")


@pytest.mark.vision
def test_f9_vision_analyze_frame_json_b64_real_curl(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/vision/analyze-frame",
        json={
            "exercise_id": "bicep_curl",
            "frame_b64": read_exercise_image_b64("curl_start"),
            "reset": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["pose_detected"] is True
    assert 0.0 < float(data["primary_angle"]) <= 180.0
    assert isinstance(data["rep_count"], int)
    assert isinstance(data["incomplete_reps"], int)
    assert "form_feedback" in data


@pytest.mark.vision
def test_f9_vision_analyze_frame_real_pushup(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/vision/analyze-frame",
        json={
            "exercise_id": "push_up",
            "frame_b64": read_exercise_image_b64("pushup_top"),
            "reset": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["pose_detected"] is True
    assert 0.0 < float(data["primary_angle"]) <= 180.0


@pytest.mark.vision
def test_f9_vision_ws_stream_angle_full_rep(e2e_client: Any) -> None:
    with e2e_client.ws_connect("/api/v1/vision/stream/squat") as ws:
        last = {}
        for angle in (170.0, 130.0, 88.0, 125.0, 168.0):
            ws.send_json({"angle": angle})
            last = ws.receive_json()
            assert last["exercise_id"] == "squat"
        assert last["rep_count"] == 1
        assert last["incomplete_reps"] == 0
        assert last["current_phase"] == "UP"


@pytest.mark.vision
def test_f9_vision_ws_stream_landmarks_full_rep(e2e_client: Any) -> None:
    with e2e_client.ws_connect("/api/v1/vision/stream/squat") as ws:
        last = {}
        for angle in (170.0, 145.0, 115.0, 90.0, 80.0, 80.0, 115.0, 145.0, 168.0, 172.0):
            ws.send_json({"landmarks": make_synthetic_landmarks(angle, joint="knee")})
            last = ws.receive_json()
            assert last["exercise_id"] == "squat"
            assert last.get("pose_detected") is True
        assert last["rep_count"] == 1
        assert last["incomplete_reps"] == 0


@pytest.mark.vision
def test_f9_vision_ws_stream_frame_b64_real_images(e2e_client: Any) -> None:
    with e2e_client.ws_connect("/api/v1/vision/stream/squat") as ws:
        for key in ("squat_start", "squat_bottom"):
            ws.send_json({"frame_b64": read_exercise_image_b64(key)})
            msg = ws.receive_json()
            assert msg["exercise_id"] == "squat"
            assert msg.get("pose_detected") is True
            assert 0.0 < float(msg["angle"]) <= 180.0
            assert msg["current_phase"] in ("UP", "MOVING", "DOWN")


# =============================================================================
# F10: Bilingual AR/EN Hybrid RAG Coach & Strict Scope Guardrails (6 tests)
# =============================================================================


def test_f1_0_chat_english_exercise_beyond_index_200(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/chat/query",
        json={"query": "How do I perform Zottman Preacher Curl and what muscles does it target?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["refused"] is False
    assert len(data["answer"].strip()) > 10
    assert isinstance(data["citations"], list) and len(data["citations"]) >= 1
    assert any(
        "free_Zottman_Preacher_Curl" in str(c.get("id", "")) or "exercises" in str(c.get("source", ""))
        for c in data["citations"]
    )


def test_f1_0_chat_arabic_exercise_beyond_index_200(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/chat/query",
        json={"query": "ما هي العضلات المستهدفة في تمرين Romanian Deadlift؟"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["refused"] is False
    assert len(data["answer"].strip()) > 10
    assert isinstance(data["citations"], list) and len(data["citations"]) >= 1


def test_f1_0_chat_arabic_egyptian_meal_retrieval(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/chat/query",
        json={"query": "ما هي سعرات وبروتين وجبة فول بالبيض في الفطار؟"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["refused"] is False
    assert len(data["answer"].strip()) > 10
    assert any("meal" in str(c.get("source", "")).lower() or "eg_meal" in str(c.get("id", "")).lower() for c in data["citations"])


def test_f1_0_chat_english_sport_demands_squash(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/chat/query",
        json={"query": "What physical demands and priority muscles matter most for Squash?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["refused"] is False
    assert len(data["answer"].strip()) > 10
    assert len(data["citations"]) >= 1


def test_f1_0_chat_arabic_football_pre_workout_nutrition(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/chat/query",
        json={"query": "اقترح لي وجبة مصرية قبل التمرين للاعب كرة القدم"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["refused"] is False
    assert len(data["answer"].strip()) > 10
    assert len(data["citations"]) >= 1


def test_f1_0_chat_with_athlete_context_accepted(e2e_client: Any) -> None:
    resp = e2e_client.post(
        "/api/v1/chat/query",
        json={
            "query": "Should a youth athlete do heavy barbell back squats or goblet/bodyweight progressions?",
            "athlete_context": {
                "phv_stage": "Circa-PHV",
                "sport": "Football",
                "axial_load_restricted": True,
                "contraindications": ["knee"],
            },
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["refused"] is False
    assert len(data["answer"].strip()) > 10
    assert len(data["citations"]) >= 1
