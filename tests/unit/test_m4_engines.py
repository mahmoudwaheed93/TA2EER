"""Unit tests for Milestone M4: Core ML Engines (Profiling, Adaptation, Recommenders, 3D Anatomy)."""
from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("TA2EER_ROOT", Path(__file__).resolve().parents[2]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.adaptation.rl_adapter import compute_adaptation
from ml.anatomy.muscle_mapper import (
    CANONICAL_TO_BONE_ANCHORS,
    map_exercise_id_to_3d,
    map_muscles_to_3d,
)
from ml.data_pipeline.taxonomy_and_arabic import BODYMAP_SVG_KEYS
from ml.profiling.phv_and_risk import (
    analyze_athlete_profile,
    compute_phv,
    estimate_session_calories,
    profile_sport_weaknesses,
)
from ml.recommender.nutrition_planner import generate_nutrition_plan
from ml.recommender.workout_planner import generate_weekly_plan, swap_exercise


def _read_glb_node_names(glb_path: Path) -> set[str]:
    data = glb_path.read_bytes()
    magic, _version, _length = struct.unpack("<III", data[:12])
    assert magic == 0x46546C67  # "glTF"
    chunk_len, chunk_type = struct.unpack("<II", data[12:20])
    assert chunk_type == 0x4E4F534A  # "JSON"
    gltf_json = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    return {node["name"] for node in gltf_json.get("nodes", []) if "name" in node}


def test_phv_mirwald_and_guardrails_preserved() -> None:
    pre = analyze_athlete_profile({
        "age": 11.0,
        "sex": "male",
        "height_cm": 144.0,
        "weight_kg": 36.0,
        "training_age_months": 48,
        "weekly_load_hours": 4.0,
        "injury_history": [],
    })
    assert pre["phv_stage"] == "Pre-PHV"
    assert pre["max_rpe_cap"] == 7.0
    assert pre["axial_load_restricted"] is True
    assert pre["experience_tier"] in {"beginner", "intermediate"}
    assert pre["progression_pct_cap"] == 2.5

    circa = compute_phv(age_yrs=13.8, sex="male", height_cm=163.0, weight_kg=52.0)
    assert circa["phv_stage"] == "Circa-PHV"
    assert circa["max_rpe_cap"] == 8.0
    assert circa["axial_load_restricted"] is True

    adult_clamp = compute_phv(age_yrs=20.0, sex="male", height_cm=170.0, weight_kg=65.0, sitting_height_cm=82.0)
    assert adult_clamp["phv_stage"] == "Post-PHV"
    assert adult_clamp["max_rpe_cap"] == 10.0
    assert adult_clamp["axial_load_restricted"] is False


def test_profile_ml_risk_dual_tier_and_guardrails() -> None:
    acc = analyze_athlete_profile({
        "age": 21.0,
        "sex": "male",
        "height_cm": 178.0,
        "weight_kg": 74.0,
        "training_age_months": 14,
        "weekly_load_hours": 5.0,
        "injury_history": [],
    })
    assert acc["model_source"] == "ml_injury_risk_accessible"
    assert acc["experience_model_source"] == "training_age_months"
    assert acc["experience_tier"] == "intermediate"
    assert acc["risk_tier"] in {"Low", "Moderate", "High"}
    assert 0.0 <= acc["injury_risk_prob"] <= 1.0
    assert abs(sum(acc["ml_risk_probabilities"].values()) - 1.0) < 0.02

    high_risk = analyze_athlete_profile({
        "age": 22.0,
        "sex": "male",
        "height_cm": 178.0,
        "weight_kg": 75.0,
        "training_age_months": 24,
        "weekly_load_hours": 15.0,
        "injury_history": ["acl", "rotator_cuff"],
        "Training_Load": 700.0,
        "Fatigue_Score": 80.0,
        "Readiness_Score": 35.0,
        "Sleep_Duration_hr": 5.5,
    })
    assert high_risk["risk_tier"] == "High"
    assert high_risk["contraindications"] == ["knee", "shoulder"]

    full = analyze_athlete_profile({
        "age": 22.0,
        "sex": "female",
        "height_cm": 168.0,
        "weight_kg": 60.0,
        "Heart_Rate_Variability_ms": 35.0,
        "Resting_Heart_Rate_bpm": 78.0,
        "resting_bpm": 54.0,
        "avg_bpm": 148.0,
        "max_bpm": 182.0,
        "session_duration_hours": 1.4,
        "fat_percentage": 18.0,
        "workout_type": "Strength",
    })
    assert full["model_source"] == "ml_injury_risk_full"
    assert full["experience_model_source"] == "ml_gym_experience"
    assert full["experience_tier"] in {"beginner", "intermediate", "advanced"}
    assert estimate_session_calories({"age": 22, "weight_kg": 60, "session_duration_hours": 1.0}) > 100.0


def test_sport_benchmarks_weakness_and_lower_is_better() -> None:
    res = profile_sport_weaknesses(
        "Football",
        {
            "running_time_sec": 18.5,
            "flexibility_cm": 21.0,
            "sprint_speed_kmh": 25.5,
        },
    )
    assert "running_time_sec" in res["weak_points"]
    assert "flexibility_cm" in res["weak_points"]
    assert "sprint_speed_kmh" not in res["weak_points"]
    assert res["sport_percentiles"]["running_time_sec"] <= 15.0
    assert res["sport_percentiles"]["sprint_speed_kmh"] >= 85.0

    mapped = profile_sport_weaknesses("Handball", {"jumping_ability_cm": 30.0})
    assert mapped["benchmark_sport"] == "Handball"
    assert "jumping_ability_cm" in mapped["sport_percentiles"]


def test_adaptation_ml_rl_and_guardrails() -> None:
    base = compute_adaptation()
    for key in ("readiness_score", "acwr", "fatigue_state", "recommended_action", "delta_load_pct", "deload_flag"):
        assert key in base
    assert base["model_source"] == "ml_performance_and_rl_policy_accessible"
    assert 0.0 <= base["predicted_next_performance"] <= 100.0
    assert 0.0 <= base["predicted_next_fatigue"] <= 100.0
    assert base["recommended_training_type"] in {"Recovery", "Endurance", "Strength", "Speed", "Mixed"}
    assert len(base["counterfactual_rewards"]) == 5

    full = compute_adaptation(resting_hr_bpm=56.0, hrv_ms=72.0, sport="Taekwondo")
    assert full["model_source"] == "ml_performance_and_rl_policy_full"

    # Extreme OOD inputs must clamp predicted performance and fatigue within [0, 100]
    ood = compute_adaptation(
        sleep_hrs=2.0,
        soreness_1_10=10,
        rpe_avg=10.0,
        acute_load=900.0,
        chronic_load=300.0,
        extra_features={"Fatigue_Score": 99.0, "Readiness_Score": 95.0, "Previous_Performance": 99.0},
    )
    assert 0.0 <= ood["predicted_next_fatigue"] <= 100.0
    assert 0.0 <= ood["predicted_next_performance"] <= 100.0

    # ACWR danger forces deload + Recovery
    deload = compute_adaptation(acute_load=650.0, chronic_load=380.0)
    assert deload["deload_flag"] is True
    assert deload["delta_load_pct"] == -10.0
    assert deload["recommended_training_type"] == "Recovery"

    # Youth PHV progression cap: never +5.0%
    for stage in ("Pre-PHV", "Circa-PHV"):
        youth = compute_adaptation(sleep_hrs=9.0, soreness_1_10=1, rpe_avg=4.0, acute_load=400.0, chronic_load=380.0, phv_stage=stage)
        assert youth["delta_load_pct"] <= 2.5

    # Poor camera ROM blocks positive load progression
    bad_rom = compute_adaptation(
        sleep_hrs=9.0,
        soreness_1_10=1,
        rpe_avg=4.0,
        acute_load=400.0,
        chronic_load=380.0,
        phv_stage="Post-PHV",
        rom_completion_rate=0.45,
        rejected_reps=4,
    )
    assert bad_rom["delta_load_pct"] <= 0.0
    assert "poor_camera_rom" in bad_rom["guardrail_reasons"]


def test_workout_planner_all_13_sports_and_schemas() -> None:
    sports = json.loads((ROOT / "data" / "knowledge_graph" / "sport_demands.json").read_text(encoding="utf-8"))
    for sport_name in sports:
        plan = generate_weekly_plan(sport=sport_name, goal="strength", days_per_week=3)
        assert plan["sport"] == sport_name
        assert plan["sport_ar"] == sports[sport_name]["ar_name"]
        assert len(plan["weekly_plan"]) == 3
        for day in plan["weekly_plan"]:
            assert len(day["exercises"]) >= 4
            for ex in day["exercises"]:
                for k in ("exercise_id", "name", "sets", "reps", "rest_sec", "primaryMuscles", "secondaryMuscles"):
                    assert k in ex

    lower_plan = generate_weekly_plan(sport="football", goal="strength", days_per_week=3)
    upper_plan = generate_weekly_plan(sport="Football", goal="strength", days_per_week=3)
    assert lower_plan == upper_plan


def test_workout_planner_all_contraindications_and_aliases() -> None:
    cases = [
        ("knee", "knee_safe"),
        ("acl", "knee_safe"),
        ("ankle", "ankle_safe"),
        ("achilles", "ankle_safe"),
        ("shoulder", "shoulder_safe"),
        ("rotator_cuff", "shoulder_safe"),
        ("lower_back", "lower_back_safe"),
        ("lumbar", "lower_back_safe"),
        ("elbow", "elbow_safe"),
        ("tennis_elbow", "elbow_safe"),
        ("hamstring", "hamstring_safe"),
        ("hamstring_strain", "hamstring_safe"),
    ]
    for contra, required_tag in cases:
        plan = generate_weekly_plan(sport="Football", days_per_week=3, contraindications=[contra])
        for day in plan["weekly_plan"]:
            for ex in day["exercises"]:
                assert required_tag in ex["tags"], f"{ex['exercise_id']} missing {required_tag} for {contra}"


def test_workout_planner_axial_load_phv_beginner_and_equipment() -> None:
    youth_plan = generate_weekly_plan(
        sport="Weightlifting",
        goal="power",
        days_per_week=3,
        experience_tier="advanced",
        axial_load_restricted=True,
        phv_stage="Pre-PHV",
    )
    for day in youth_plan["weekly_plan"]:
        for ex in day["exercises"]:
            assert "no_axial_load" in ex["tags"]
            assert ex["category"] != "olympic"
            assert ex["level"] != "advanced"
            if "-" in str(ex["reps"]) and not str(ex["reps"]).endswith("s"):
                low_rep = int(str(ex["reps"]).split("-")[0])
                assert low_rep >= 8

    beg_plan = generate_weekly_plan(
        sport="Basketball",
        goal="strength",
        days_per_week=3,
        experience_tier="beginner",
        equipment=["dumbbells"],
        weak_points=["hamstrings"],
    )
    for day in beg_plan["weekly_plan"]:
        for ex in day["exercises"]:
            assert ex["category"] != "olympic"
            assert ex["level"] != "advanced"
            assert ex["equipment"] in {"dumbbell", "bodyweight"}


def test_swap_exercise_cosine_and_edge_cases() -> None:
    swapped = swap_exercise("repdb_bodyweight-squat", reason="knee pain")
    assert swapped["replacement"] is not None
    assert swapped["replacement"]["exercise_id"] != "repdb_bodyweight-squat"
    assert "knee_safe" in swapped["replacement"]["tags"]
    assert swapped["similarity_score"] > 0.0

    glb_swapped = swap_exercise("squat", reason="knee", axial_load_restricted=True)
    assert glb_swapped["original_exercise_id"] == "repdb_bodyweight-squat"
    assert "knee_safe" in glb_swapped["replacement"]["tags"]
    assert "no_axial_load" in glb_swapped["replacement"]["tags"]

    sav_swap = swap_exercise("repdb_savasana", reason="unavailable")
    assert sav_swap["replacement"] is not None

    with pytest.raises(ValueError):
        swap_exercise("nonexistent_exercise_xyz", reason="knee")


def test_nutrition_planner_compatibility_and_optimization() -> None:
    default_plan = generate_nutrition_plan(weight_kg=75, height_cm=178, age=22, sex="male", goal="performance")
    assert set(default_plan["daily_meals"].keys()) == {"breakfast", "lunch", "pre_workout", "dinner"}
    assert set(default_plan["optional_meals"].keys()) == {"post_workout", "snack"}
    assert default_plan["planned_totals"]["calories"] > 0

    for meal in default_plan["daily_meals"].values():
        assert 0.65 <= meal["portion_multiplier"] <= 1.85

    opt_in = generate_nutrition_plan(
        weight_kg=75, height_cm=178, age=22, sex="male", goal="performance", include_optional_meals=True
    )
    assert set(opt_in["daily_meals"].keys()) == {"breakfast", "lunch", "pre_workout", "post_workout", "dinner", "snack"}
    assert opt_in["planned_totals"]["calorie_error_pct"] <= 8.0

    opt_cut = generate_nutrition_plan(
        weight_kg=48,
        height_cm=155,
        age=19,
        sex="female",
        goal="weight_loss",
        training_days_per_week=2,
        include_optional_meals=True,
    )
    assert set(opt_cut["daily_meals"].keys()) == {"breakfast", "lunch", "pre_workout", "post_workout", "dinner", "snack"}
    assert opt_cut["planned_totals"]["calorie_error_pct"] <= 8.0

    cut_plan = generate_nutrition_plan(weight_kg=55, height_cm=162, age=24, sex="female", goal="weight_loss", training_days_per_week=2)
    bulk_plan = generate_nutrition_plan(weight_kg=95, height_cm=188, age=24, sex="male", goal="hypertrophy", training_days_per_week=6)
    heavy_bulk_plan = generate_nutrition_plan(weight_kg=105, height_cm=194, age=25, sex="male", goal="hypertrophy", training_days_per_week=6)
    assert cut_plan["planned_totals"]["calorie_error_pct"] <= 8.0
    assert bulk_plan["planned_totals"]["calorie_error_pct"] <= 8.0
    assert heavy_bulk_plan["planned_totals"]["calorie_error_pct"] <= 8.0
    assert set(heavy_bulk_plan["daily_meals"].keys()) == {"breakfast", "lunch", "pre_workout", "dinner"}
    assert cut_plan["target_calories"] < bulk_plan["target_calories"] <= heavy_bulk_plan["target_calories"]
    assert cut_plan["planned_totals"]["calories"] < bulk_plan["planned_totals"]["calories"]

    for meal in bulk_plan["daily_meals"].values():
        assert 0.65 <= meal["portion_multiplier"] <= 2.35
    for meal in heavy_bulk_plan["daily_meals"].values():
        assert 0.65 <= meal["portion_multiplier"] <= 2.35

    low_budget = generate_nutrition_plan(
        weight_kg=70,
        height_cm=175,
        age=22,
        budget_tier="low",
    )
    assert low_budget["dietary_fallback_used"] is False
    for meal in low_budget["daily_meals"].values():
        assert meal["budget_tier"] == "low"

    # Vegetarian has matches for breakfast/pre_workout/dinner, and safely falls back for lunch
    veg_budget = generate_nutrition_plan(
        weight_kg=70,
        height_cm=175,
        age=22,
        dietary_preferences=["vegetarian"],
        budget_tier="low",
    )
    assert veg_budget["dietary_fallback_used"] is True
    for timing in ("breakfast", "pre_workout", "dinner"):
        assert "vegetarian" in veg_budget["daily_meals"][timing]["dietary_tags"]
        assert veg_budget["daily_meals"][timing]["budget_tier"] == "low"


def test_anatomy_mapper_ids_glb_bones_and_savasana() -> None:
    squat_glb = ROOT / "frontend_3d" / "models_glb" / "pack" / "models" / "squat.glb"
    valid_glb_nodes = _read_glb_node_names(squat_glb)
    for muscle, bones in CANONICAL_TO_BONE_ANCHORS.items():
        assert set(bones).issubset(valid_glb_nodes), f"Unverified bones for {muscle}: {set(bones) - valid_glb_nodes}"

    # Prefixed canonical IDs
    for cid in ("repdb_bodyweight-squat", "free_Barbell_Squat"):
        res = map_exercise_id_to_3d(cid)
        assert res is not None
        assert res["mesh_highlights"]
        assert set(res["bodymap_regions"]).issubset(BODYMAP_SVG_KEYS)
        assert res["bone_anchors"]

    # All 24 unprefixed .glb IDs
    pack_exs = json.loads((ROOT / "frontend_3d" / "models_glb" / "pack" / "exercises.json").read_text(encoding="utf-8"))
    assert len(pack_exs) == 24
    for p_ex in pack_exs:
        res = map_exercise_id_to_3d(p_ex["id"])
        assert res is not None, f"Failed to resolve .glb ID {p_ex['id']}"
        assert res["glb_file"]
        glb_rel = res["glb_file"].lstrip("/")
        assert (ROOT / "frontend_3d" / glb_rel).exists(), f"Missing GLB on disk: {res['glb_file']}"
        assert res["bone_anchors"]
        assert set(res["bodymap_regions"]).issubset(BODYMAP_SVG_KEYS)

    # .glb extension stripping
    assert map_exercise_id_to_3d("squat.glb")["canonical_id"] == "repdb_bodyweight-squat"

    # Empty-muscle edge case: repdb_savasana
    sav = map_exercise_id_to_3d("repdb_savasana")
    assert sav is not None
    assert sav["mesh_highlights"] == []
    assert sav["bodymap_regions"] == []
    assert sav["bodymap_heat"] == {}
    assert sav["bone_anchors"] == []
    assert map_muscles_to_3d([], [])["mesh_highlights"] == []

    # Unknown ID must return None (required for FastAPI HTTP 404)
    assert map_exercise_id_to_3d("nonexistent_exercise_xyz") is None


def test_profiling_none_empty_and_non_numeric_coercion() -> None:
    res = analyze_athlete_profile({
        "age": None,
        "height_cm": None,
        "weight_kg": None,
        "sex": None,
        "training_age_months": "",
        "weekly_load_hours": None,
        "injury_history": None,
        "Heart_Rate_Variability_ms": "",
        "Training_Action_ID": "Strength",
        "Resting_BPM": "",
        "Workout_Type": "",
    })
    assert res["phv_stage"] in {"Pre-PHV", "Circa-PHV", "Post-PHV"}
    assert res["risk_tier"] in {"Low", "Moderate", "High"}
    assert res["contraindications"] == []
    assert 0.0 <= res["injury_risk_prob"] <= 1.0

    cal = estimate_session_calories({"age": None, "weight_kg": 70, "Avg_BPM": "", "Max_BPM": "bad"})
    assert cal > 0.0

    weak = profile_sport_weaknesses("Football", {"running_time_sec": "", "sprint_speed_kmh": "invalid", "flexibility_cm": 21.0})
    assert "flexibility_cm" in weak["weak_points"]
    assert "running_time_sec" not in weak["sport_percentiles"]


def test_adaptation_elevated_fatigue_masks_high_cns_actions() -> None:
    res = compute_adaptation(
        sleep_hrs=7.0,
        soreness_1_10=4,
        rpe_avg=7.0,
        acute_load=420.0,
        chronic_load=400.0,
        phv_stage="Post-PHV",
        extra_features={"Fatigue_Score": 74.0, "Previous_Performance": 60.0, "Sleep_Quality_Score": 45.0},
    )
    assert 75.0 <= res["predicted_next_fatigue"] < 85.0
    assert "predicted_elevated_fatigue" in res["guardrail_reasons"]
    assert res["recommended_action"] == "maintain_or_reduce"
    assert res["recommended_action_id"] in {0, 1, 4}
    assert res["recommended_training_type"] in {"Recovery", "Endurance", "Mixed"}
