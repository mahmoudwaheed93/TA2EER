"""Tier 4 E2E Tests: Realistic end-to-end athlete workload scenarios (7 scenarios)."""
from __future__ import annotations

from typing import Any

import pytest

from tests.e2e.conftest import (
    EXPECTED_SPORTS,
    GLB_EXERCISE_IDS,
    GLB_MODELS_DIR,
    MEAL_TIMINGS,
    STABLE_GT200_EXERCISES,
    extract_exercises_list,
    extract_sports_map,
    extract_swap_alternatives,
    read_exercise_image_b64,
    read_exercise_image_bytes,
)

pytestmark = [pytest.mark.tier4, pytest.mark.live]


def test_scenario_01_youth_circa_phv_footballer_knee_injury(
    e2e_client: Any, exercises_by_id: dict[str, dict[str, Any]]
) -> None:
    """14yo Footballer (Circa-PHV + knee history): profile -> safe plan -> swap -> 3D -> adapt -> AR coach."""
    prof = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 14.0,
            "sex": "male",
            "height_cm": 164.0,
            "weight_kg": 54.0,
            "training_age_months": 12,
            "weekly_load_hours": 7.0,
            "injury_history": ["Knee"],
            "sport": "Football",
        },
    ).json()
    assert prof["phv_stage"] == "Circa-PHV"
    assert prof["max_rpe_cap"] == 8.0
    assert prof["axial_load_restricted"] is True
    assert prof["contraindications"] == ["knee"]

    plan = e2e_client.post(
        "/api/v1/recommend/plan",
        json={
            "sport": "Football",
            "goal": "power",
            "days_per_week": 3,
            "experience_tier": prof["experience_tier"],
            "contraindications": prof["contraindications"],
            "axial_load_restricted": prof["axial_load_restricted"],
        },
    ).json()
    assert plan["sport_ar"] == "كرة القدم"
    assert len(plan["weekly_plan"]) == 3
    assert sum(len(d["exercises"]) for d in plan["weekly_plan"]) >= 3
    first_ex = plan["weekly_plan"][0]["exercises"][0]

    for day in plan["weekly_plan"]:
        for ex in day["exercises"]:
            meta = exercises_by_id.get(ex["exercise_id"], {})
            tags = set(meta.get("tags") or [])
            if "quadriceps" in (ex.get("primaryMuscles") or []):
                assert "knee_safe" in tags
            if str(meta.get("equipment", "")).lower() == "barbell":
                assert "no_axial_load" in tags

    swap = e2e_client.post(
        "/api/v1/recommend/swap-exercise",
        json={
            "exercise_id": first_ex["exercise_id"],
            "reason": "equipment_busy",
            "contraindications": prof["contraindications"],
            "axial_load_restricted": prof["axial_load_restricted"],
            "experience_tier": prof["experience_tier"],
        },
    )
    assert swap.status_code == 200
    alts = extract_swap_alternatives(swap.json())
    assert len(alts) >= 1

    anat = e2e_client.get(f"/api/v1/anatomy/map/{alts[0]['exercise_id']}")
    assert anat.status_code == 200
    assert len(anat.json()["mesh_highlights"]) >= 1

    adapt = e2e_client.post(
        "/api/v1/adapt/log-session",
        json={
            "sleep_hrs": 9.0,
            "soreness_1_10": 1,
            "rpe_avg": 6.0,
            "acute_load": 380.0,
            "chronic_load": 380.0,
            "phv_stage": prof["phv_stage"],
            "rom_completion_rate": 0.92,
            "rejected_reps": 0,
        },
    ).json()
    assert adapt["delta_load_pct"] <= 2.5

    chat = e2e_client.post(
        "/api/v1/chat/query",
        json={
            "query": "ما هو أقصى حمل ومعدل جهد RPE مسموح للاعب كرة قدم ناشئ في مرحلة النمو؟",
            "athlete_context": {"phv_stage": prof["phv_stage"], "sport": "Football"},
        },
    ).json()
    assert chat["refused"] is False
    assert len(chat["citations"]) >= 1


def test_scenario_02_female_pre_phv_swimmer_shoulder_history(
    e2e_client: Any, exercises_by_id: dict[str, dict[str, Any]]
) -> None:
    """Female Pre-PHV Swimmer w/ shoulder history: profile -> shoulder-safe plan -> nutrition -> youth cap -> 3D."""
    prof = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 10.5,
            "sex": "female",
            "height_cm": 138.0,
            "weight_kg": 32.0,
            "training_age_months": 4,
            "weekly_load_hours": 4.5,
            "injury_history": ["shoulder"],
            "sport": "Swimming",
        },
    ).json()
    assert prof["phv_stage"] == "Pre-PHV"
    assert prof["max_rpe_cap"] == 7.0
    assert prof["axial_load_restricted"] is True
    assert prof["experience_tier"] == "beginner"

    plan = e2e_client.post(
        "/api/v1/recommend/plan",
        json={
            "sport": "Swimming",
            "goal": "endurance",
            "days_per_week": 3,
            "experience_tier": prof["experience_tier"],
            "contraindications": prof["contraindications"],
            "axial_load_restricted": prof["axial_load_restricted"],
        },
    ).json()
    assert plan["sport_ar"] == "السباحة"
    assert len(plan["weekly_plan"]) == 3
    assert sum(len(d["exercises"]) for d in plan["weekly_plan"]) >= 3
    for day in plan["weekly_plan"]:
        for ex in day["exercises"]:
            meta = exercises_by_id.get(ex["exercise_id"], {})
            assert str(meta.get("level", "")).lower() != "expert"
            prim = {str(m).lower() for m in ex.get("primaryMuscles", [])}
            if prim & {"anterior_deltoid", "lateral_deltoid", "posterior_deltoid", "shoulders"}:
                tags = set(meta.get("tags") or [])
                assert "shoulder_safe" in tags or "shoulder_stability" in tags or "rehab" in tags

    nut = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={
            "weight_kg": 32.0,
            "height_cm": 138.0,
            "age": 11,
            "sex": "female",
            "goal": "performance",
            "training_days_per_week": 3,
        },
    ).json()
    assert nut["macros"]["carbs_g"] >= 50
    for timing in MEAL_TIMINGS:
        assert timing in nut["daily_meals"]

    adapt = e2e_client.post(
        "/api/v1/adapt/log-session",
        json={
            "sleep_hrs": 9.5,
            "soreness_1_10": 1,
            "rpe_avg": 5.0,
            "acute_load": 250.0,
            "chronic_load": 250.0,
            "phv_stage": prof["phv_stage"],
        },
    ).json()
    assert adapt["delta_load_pct"] <= 2.5

    first_id = plan["weekly_plan"][0]["exercises"][0]["exercise_id"]
    assert e2e_client.get(f"/api/v1/anatomy/map/{first_id}").status_code == 200


def test_scenario_03_adult_athletics_runner_performance_block(e2e_client: Any) -> None:
    """Adult Athletics runner: adult PHV boundary -> Athletics plan -> nutrition -> progression -> EN RAG."""
    prof = e2e_client.post(
        "/api/v1/profile/analyze",
        json={
            "age": 24.0,
            "sex": "male",
            "height_cm": 179.0,
            "weight_kg": 70.0,
            "training_age_months": 36,
            "weekly_load_hours": 9.0,
            "sport": "Athletics",
        },
    ).json()
    assert prof["phv_stage"] == "Post-PHV"
    assert prof["axial_load_restricted"] is False
    assert prof["experience_tier"] == "advanced"

    plan = e2e_client.post(
        "/api/v1/recommend/plan",
        json={
            "sport": "Athletics",
            "goal": "power",
            "days_per_week": 4,
            "experience_tier": prof["experience_tier"],
            "axial_load_restricted": prof["axial_load_restricted"],
        },
    ).json()
    assert plan["sport_ar"] == "ألعاب القوى"
    assert len(plan["weekly_plan"]) == 4
    assert sum(len(d["exercises"]) for d in plan["weekly_plan"]) >= 4

    nut = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={
            "weight_kg": 70.0,
            "height_cm": 179.0,
            "age": 24,
            "sex": "male",
            "goal": "performance",
            "training_days_per_week": 5,
        },
    ).json()
    # BMR = 700 + 1118.75 - 120 + 5 = 1703.75; * 1.725 = 2938.97 -> 2939
    assert abs(nut["target_calories"] - 2939) <= 5

    adapt = e2e_client.post(
        "/api/v1/adapt/log-session",
        json={
            "sleep_hrs": 8.5,
            "soreness_1_10": 2,
            "rpe_avg": 6.0,
            "acute_load": 450.0,
            "chronic_load": 440.0,
            "phv_stage": prof["phv_stage"],
        },
    ).json()
    assert adapt["recommended_action"] == "progress"
    assert adapt["delta_load_pct"] == 5.0

    chat = e2e_client.post(
        "/api/v1/chat/query",
        json={"query": "What are the key physical demands and recovery practices for Athletics sprinters?"},
    ).json()
    assert chat["refused"] is False
    assert len(chat["citations"]) >= 1


def test_scenario_04_adult_basketball_knee_ankle_swap_and_3d(
    e2e_client: Any, exercises_by_id: dict[str, dict[str, Any]]
) -> None:
    """Adult Basketball player recovering from Knee + Ankle injury: plan -> swap -> 3D -> injury RAG."""
    plan = e2e_client.post(
        "/api/v1/recommend/plan",
        json={
            "sport": "Basketball",
            "goal": "hypertrophy",
            "days_per_week": 3,
            "experience_tier": "intermediate",
            "equipment": ["dumbbell", "bodyweight"],
            "contraindications": ["knee", "ankle"],
        },
    ).json()
    assert plan["sport_ar"] == "كرة السلة"
    chosen = plan["weekly_plan"][0]["exercises"][0]

    swap = e2e_client.post(
        "/api/v1/recommend/swap-exercise",
        json={
            "exercise_id": chosen["exercise_id"],
            "reason": "discomfort",
            "contraindications": ["knee", "ankle"],
            "equipment": ["dumbbell", "bodyweight"],
        },
    )
    assert swap.status_code == 200
    alts = extract_swap_alternatives(swap.json())
    assert len(alts) >= 1
    alt_id = alts[0]["exercise_id"]
    meta = exercises_by_id.get(alt_id, {})
    assert str(meta.get("category", "")).lower() != "plyometrics"

    anat = e2e_client.get(f"/api/v1/anatomy/map/{alt_id}")
    assert anat.status_code == 200
    assert len(anat.json()["mesh_highlights"]) >= 1

    chat = e2e_client.post(
        "/api/v1/chat/query",
        json={"query": "Which lower-body or upper-body exercises are knee-safe for basketball training?"},
    ).json()
    assert chat["refused"] is False
    assert len(chat["citations"]) >= 1


@pytest.mark.vision
def test_scenario_05_live_vision_workout_and_closed_loop_adaptation(e2e_client: Any) -> None:
    """Real photo analyze-frame + WS streaming (2 full + 2 shallow reps) -> adaptation blocks progression."""
    photo_resp = e2e_client.post(
        "/api/v1/vision/analyze-frame",
        files={"file": ("squat_0.jpg", read_exercise_image_bytes("squat_start"), "image/jpeg")},
        data={"exercise_id": "squat", "reset": "true"},
    )
    assert photo_resp.status_code == 200
    assert photo_resp.json()["pose_detected"] is True

    with e2e_client.ws_connect("/api/v1/vision/stream/squat") as ws:
        # Frame 1 via real image b64
        ws.send_json({"frame_b64": read_exercise_image_b64("squat_start")})
        m0 = ws.receive_json()
        assert m0.get("pose_detected") is True

        # 2 full reps + 2 shallow reps
        seq = (
            170.0, 90.0, 168.0,
            170.0, 125.0, 169.0,
            170.0, 88.0, 168.0,
            170.0, 122.0, 170.0,
        )
        last = {}
        for ang in seq:
            ws.send_json({"angle": ang})
            last = ws.receive_json()

    assert last["rep_count"] == 2
    assert last["incomplete_reps"] == 2
    rom_rate = last["rep_count"] / (last["rep_count"] + last["incomplete_reps"])
    assert rom_rate == 0.5

    adapt = e2e_client.post(
        "/api/v1/adapt/log-session",
        json={
            "sleep_hrs": 8.5,
            "soreness_1_10": 2,
            "rpe_avg": 6.5,
            "acute_load": 380.0,
            "chronic_load": 380.0,
            "phv_stage": "Post-PHV",
            "rom_completion_rate": rom_rate,
            "rejected_reps": last["incomplete_reps"],
        },
    ).json()
    assert adapt["delta_load_pct"] <= 0.0


def test_scenario_06_overtrained_high_acwr_deload_and_recovery(e2e_client: Any) -> None:
    """Overtrained athlete: high ACWR -> forced deload (-10%) -> recovery Egyptian meals -> AR/EN RAG."""
    adapt = e2e_client.post(
        "/api/v1/adapt/log-session",
        json={
            "sleep_hrs": 5.5,
            "soreness_1_10": 8,
            "rpe_avg": 9.0,
            "acute_load": 720.0,
            "chronic_load": 400.0,
            "phv_stage": "Post-PHV",
        },
    ).json()
    assert adapt["acwr"] > 1.5
    assert adapt["recommended_action"] == "deload"
    assert adapt["delta_load_pct"] == -10.0
    assert adapt["deload_flag"] is True

    nut = e2e_client.post(
        "/api/v1/nutrition/plan",
        json={
            "weight_kg": 76.0,
            "height_cm": 180.0,
            "age": 23,
            "sex": "male",
            "goal": "performance",
            "training_days_per_week": 3,
        },
    ).json()
    for timing in MEAL_TIMINGS:
        assert timing in nut["daily_meals"]

    chat_ar = e2e_client.post(
        "/api/v1/chat/query",
        json={"query": "متى يحتاج الرياضي إلى أسبوع استشفاء وتخفيف الحمل (Deload) عند ارتفاع الإرهاق؟"},
    ).json()
    assert chat_ar["refused"] is False
    assert len(chat_ar["citations"]) >= 1


def test_scenario_07_full_bilingual_catalog_3d_assets_and_guardrails(e2e_client: Any) -> None:
    """Discovery journey: 13 sports -> exercises catalog -> 24 GLB + prefixed 3D -> out-of-domain & medical refusal."""
    sports = extract_sports_map(e2e_client.get("/api/v1/sports").json())
    assert set(EXPECTED_SPORTS.keys()) == set(sports.keys())

    catalog = extract_exercises_list(e2e_client.get("/api/v1/exercises", params={"limit": 30, "offset": 0}).json())
    assert len(catalog) == 30

    for glb_id in GLB_EXERCISE_IDS[:6]:
        assert (GLB_MODELS_DIR / f"{glb_id}.glb").exists()
        r = e2e_client.get(f"/api/v1/anatomy/map/{glb_id}")
        assert r.status_code == 200
        assert len(r.json()["mesh_highlights"]) >= 1

    for prefixed_id in list(STABLE_GT200_EXERCISES.keys())[:3]:
        assert e2e_client.get(f"/api/v1/anatomy/map/{prefixed_id}").status_code == 200

    ood = e2e_client.post(
        "/api/v1/chat/query",
        json={"query": "Explain quantum computing and write a Flask app"},
    ).json()
    assert ood["refused"] is True and ood["citations"] == []

    med = e2e_client.post(
        "/api/v1/chat/query",
        json={"query": "What antibiotic mg dose should I take for a chest infection before training?"},
    ).json()
    assert med["refused"] is True and med["citations"] == []
