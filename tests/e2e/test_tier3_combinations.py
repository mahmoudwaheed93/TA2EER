"""Tier 3 E2E Tests: Pairwise cross-feature integration pipelines (12 tests)."""
from __future__ import annotations

from typing import Any

import pytest

from tests.e2e.conftest import (
    EXPECTED_SPORTS,
    MEAL_TIMINGS,
    STABLE_GT200_EXERCISES,
    extract_exercises_list,
    extract_sports_map,
    extract_swap_alternatives,
    read_exercise_image_b64,
)

pytestmark = [pytest.mark.tier3, pytest.mark.live]


def test_pair_01_profile_to_plan_phv_axial_restriction(
    e2e_client: Any, exercises_by_id: dict[str, dict[str, Any]]
) -> None:
    prof = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 13.5,
            "sex": "male",
            "height_cm": 158.0,
            "weight_kg": 47.0,
            "training_age_months": 8,
            "weekly_load_hours": 5.0,
        },
    ).json()
    assert prof["axial_load_restricted"] is True

    plan = e2e_client.post(
        "/api/v1/recommend/plan",
        json={
            "sport": "Weightlifting",
            "goal": "strength",
            "days_per_week": 3,
            "experience_tier": prof["experience_tier"],
            "contraindications": prof["contraindications"],
            "axial_load_restricted": prof["axial_load_restricted"],
        },
    ).json()
    assert len(plan["weekly_plan"]) == 3
    assert sum(len(d["exercises"]) for d in plan["weekly_plan"]) >= 3
    for day in plan["weekly_plan"]:
        for ex in day["exercises"]:
            meta = exercises_by_id.get(ex["exercise_id"], {})
            if str(meta.get("equipment", "")).lower() == "barbell":
                assert "no_axial_load" in set(meta.get("tags") or [])


def test_pair_02_profile_to_plan_multi_injury_contraindications(
    e2e_client: Any, exercises_by_id: dict[str, dict[str, Any]]
) -> None:
    prof = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 24.0,
            "sex": "male",
            "height_cm": 182.0,
            "weight_kg": 79.0,
            "training_age_months": 30,
            "weekly_load_hours": 8.0,
            "injury_history": ["Knee", "Shoulder"],
        },
    ).json()
    assert prof["contraindications"] == ["knee", "shoulder"]

    plan = e2e_client.post(
        "/api/v1/recommend/plan",
        json={
            "sport": "Basketball",
            "goal": "hypertrophy",
            "days_per_week": 3,
            "experience_tier": prof["experience_tier"],
            "contraindications": prof["contraindications"],
            "axial_load_restricted": prof["axial_load_restricted"],
        },
    ).json()
    assert len(plan["weekly_plan"]) == 3
    assert sum(len(d["exercises"]) for d in plan["weekly_plan"]) >= 3
    for day in plan["weekly_plan"]:
        for ex in day["exercises"]:
            meta = exercises_by_id.get(ex["exercise_id"], {})
            tags = set(meta.get("tags") or [])
            prim = {str(m).lower() for m in ex.get("primaryMuscles", [])}
            if prim & {"quadriceps", "quads"}:
                assert "knee_safe" in tags
            if prim & {"anterior_deltoid", "lateral_deltoid", "posterior_deltoid", "shoulders"}:
                assert "shoulder_safe" in tags or "shoulder_stability" in tags or "rehab" in tags


def test_pair_03_profile_to_nutrition_athlete_metrics(e2e_client: Any) -> None:
    prof_payload = {
        "age": 21.0,
        "sex": "female",
        "height_cm": 168.0,
        "weight_kg": 61.0,
        "training_age_months": 18,
        "weekly_load_hours": 8.0,
    }
    prof = e2e_client.post("/api/v1/profile/analyze", json=prof_payload).json()
    assert prof["phv_stage"] == "Post-PHV"

    nut = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={
            "weight_kg": prof_payload["weight_kg"],
            "height_cm": prof_payload["height_cm"],
            "age": int(prof_payload["age"]),
            "sex": prof_payload["sex"],
            "goal": "performance",
            "training_days_per_week": 5,
        },
    ).json()
    assert nut["macros"]["protein_g"] == round(61.0 * 1.8)
    for timing in MEAL_TIMINGS:
        assert timing in nut["daily_meals"]


def test_pair_04_profile_to_adaptation_phv_progression_cap(e2e_client: Any) -> None:
    prof = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 13.8,
            "sex": "male",
            "height_cm": 162.0,
            "weight_kg": 52.0,
            "training_age_months": 10,
            "weekly_load_hours": 5.0,
        },
    ).json()
    assert prof["phv_stage"] in ("Pre-PHV", "Circa-PHV")

    adapt = e2e_client.post(
        "/api/v1/adapt/log-session",
        json={
            "sleep_hrs": 9.0,
            "soreness_1_10": 1,
            "rpe_avg": 5.0,
            "acute_load": 380.0,
            "chronic_load": 380.0,
            "phv_stage": prof["phv_stage"],
        },
    ).json()
    assert adapt["delta_load_pct"] <= 2.5
    assert adapt["deload_flag"] is False


def test_pair_05_plan_to_anatomy_every_exercise_maps_3d(e2e_client: Any) -> None:
    plan = e2e_client.post(
        "/api/v1/recommend/plan",
        json={"sport": "Football", "goal": "strength", "days_per_week": 3, "experience_tier": "intermediate"},
    ).json()
    assert len(plan["weekly_plan"]) == 3
    seen: set[str] = set()
    for day in plan["weekly_plan"]:
        for ex in day["exercises"]:
            ex_id = ex["exercise_id"]
            if ex_id in seen:
                continue
            seen.add(ex_id)
            anat = e2e_client.get(f"/api/v1/anatomy/map/{ex_id}")
            assert anat.status_code == 200, f"Planned exercise {ex_id} missing from 3D anatomy map"
            assert len(anat.json()["mesh_highlights"]) >= 1
    assert len(seen) >= 5


def test_pair_06_plan_to_swap_to_anatomy_safe_replacement(e2e_client: Any) -> None:
    plan = e2e_client.post(
        "/api/v1/recommend/plan",
        json={"sport": "Weightlifting", "goal": "strength", "days_per_week": 3, "experience_tier": "intermediate"},
    ).json()
    original = plan["weekly_plan"][0]["exercises"][0]

    swap_resp = e2e_client.post(
        "/api/v1/recommend/swap-exercise",
        json={
            "exercise_id": original["exercise_id"],
            "reason": "equipment_busy",
            "equipment": ["dumbbell"],
            "axial_load_restricted": True,
            "experience_tier": "intermediate",
        },
    )
    assert swap_resp.status_code == 200
    alts = extract_swap_alternatives(swap_resp.json())
    assert len(alts) >= 1

    alt_id = alts[0]["exercise_id"]
    anat = e2e_client.get(f"/api/v1/anatomy/map/{alt_id}")
    assert anat.status_code == 200
    assert len(anat.json()["mesh_highlights"]) >= 1


@pytest.mark.vision
def test_pair_07_vision_analyze_frame_to_adaptation(e2e_client: Any) -> None:
    frame_resp = e2e_client.post(
        "/api/v1/vision/analyze-frame",
        json={
            "exercise_id": "squat",
            "frame_b64": read_exercise_image_b64("squat_start"),
            "reset": True,
        },
    )
    assert frame_resp.status_code == 200
    frame_data = frame_resp.json()
    assert frame_data["pose_detected"] is True

    adapt = e2e_client.post(
        "/api/v1/adapt/log-session",
        json={
            "sleep_hrs": 8.5,
            "soreness_1_10": 2,
            "rpe_avg": 6.0,
            "acute_load": 380.0,
            "chronic_load": 380.0,
            "phv_stage": "Post-PHV",
            "rom_completion_rate": 0.95,
            "rejected_reps": int(frame_data["incomplete_reps"]),
        },
    ).json()
    assert adapt["delta_load_pct"] > 0.0


@pytest.mark.vision
def test_pair_08_vision_ws_shallow_reps_to_adaptation(e2e_client: Any) -> None:
    with e2e_client.ws_connect("/api/v1/vision/stream/squat") as ws:
        last = {}
        # 1 full rep + 3 shallow half reps -> rom_completion_rate = 0.25
        for ang in (170, 88, 168, 170, 125, 168, 170, 128, 169, 170, 122, 170):
            ws.send_json({"angle": float(ang)})
            last = ws.receive_json()

    total_attempts = last["rep_count"] + last["incomplete_reps"]
    assert last["rep_count"] == 1
    assert last["incomplete_reps"] == 3
    rom_rate = last["rep_count"] / max(total_attempts, 1)

    adapt = e2e_client.post(
        "/api/v1/adapt/log-session",
        json={
            "sleep_hrs": 9.0,
            "soreness_1_10": 1,
            "rpe_avg": 5.5,
            "acute_load": 380.0,
            "chronic_load": 380.0,
            "phv_stage": "Post-PHV",
            "rom_completion_rate": rom_rate,
            "rejected_reps": last["incomplete_reps"],
        },
    ).json()
    assert adapt["delta_load_pct"] <= 0.0


def test_pair_09_catalog_sports_to_plan_consistency(e2e_client: Any) -> None:
    sports_map = extract_sports_map(e2e_client.get("/api/v1/sports").json())
    for sport in ("Taekwondo", "Squash", "Handball", "Badminton"):
        assert sport in sports_map
        plan = e2e_client.post(
            "/api/v1/recommend/plan",
            json={"sport": sport, "goal": "power", "days_per_week": 3, "experience_tier": "intermediate"},
        ).json()
        assert plan["sport"] == sport
        assert plan["sport_ar"] == EXPECTED_SPORTS[sport]
        assert len(plan["weekly_plan"]) == 3
        assert sum(len(d["exercises"]) for d in plan["weekly_plan"]) >= 3


def test_pair_10_catalog_exercises_to_anatomy_glb_parity(e2e_client: Any) -> None:
    catalog = extract_exercises_list(e2e_client.get("/api/v1/exercises", params={"limit": 10}).json())
    assert len(catalog) >= 5
    for item in catalog[:5]:
        detail = e2e_client.get(f"/api/v1/exercises/{item['id']}")
        assert detail.status_code == 200
        anat = e2e_client.get(f"/api/v1/anatomy/map/{item['id']}")
        assert anat.status_code == 200
        assert len(anat.json()["mesh_highlights"]) >= 1


def test_pair_11_catalog_to_rag_chat_gt200_and_meals(e2e_client: Any) -> None:
    ex_id = "repdb_romanian-deadlift"
    ex_detail = e2e_client.get(f"/api/v1/exercises/{ex_id}")
    assert ex_detail.status_code == 200
    ex_name = ex_detail.json()["name"]
    assert ex_name == STABLE_GT200_EXERCISES[ex_id]

    chat_ex = e2e_client.post(
        "/api/v1/chat/query",
        json={"query": f"What muscles are targeted by {ex_name}?"},
    ).json()
    assert chat_ex["refused"] is False
    assert len(chat_ex["citations"]) >= 1

    nut = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={"weight_kg": 75, "height_cm": 178, "age": 22, "sex": "male", "goal": "performance"},
    ).json()
    breakfast_name = nut["daily_meals"]["breakfast"]["name_ar"]
    chat_meal = e2e_client.post(
        "/api/v1/chat/query",
        json={"query": f"ما هي فوائد وسعرات وجبة {breakfast_name}؟"},
    ).json()
    assert chat_meal["refused"] is False
    assert len(chat_meal["citations"]) >= 1


def test_pair_12_profile_to_rag_chat_athlete_context(e2e_client: Any) -> None:
    prof = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 13.5,
            "sex": "male",
            "height_cm": 156.0,
            "weight_kg": 46.0,
            "injury_history": ["knee"],
        },
    ).json()
    chat = e2e_client.post(
        "/api/v1/chat/query",
        json={
            "query": "ما هي التمارين الآمنة للجزء السفلي مع إصابة الركبة؟",
            "athlete_context": {
                "phv_stage": prof["phv_stage"],
                "axial_load_restricted": prof["axial_load_restricted"],
                "contraindications": prof["contraindications"],
            },
        },
    ).json()
    assert chat["refused"] is False
    assert len(chat["answer"].strip()) > 10
    assert len(chat["citations"]) >= 1
