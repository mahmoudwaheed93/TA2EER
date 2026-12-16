"""Egyptian sports nutrition calculator and calorie/macro-optimizing meal planner."""
from __future__ import annotations

import copy
import itertools
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("TA2EER_ROOT", Path(__file__).resolve().parents[2]))

CORE_TIMINGS: tuple[str, ...] = ("breakfast", "lunch", "pre_workout", "dinner")
OPTIONAL_TIMINGS: tuple[str, ...] = ("post_workout", "snack")
ALL_TIMINGS: tuple[str, ...] = ("breakfast", "lunch", "pre_workout", "post_workout", "dinner", "snack")
MIN_PORTION_SCALE: float = 0.65
MAX_PORTION_SCALE: float = 2.35


@lru_cache(maxsize=1)
def _load_meals() -> list[dict[str, Any]]:
    path = ROOT / "data" / "processed" / "egyptian_meals.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _filter_meals_for_timing(
    meals: list[dict[str, Any]],
    timing: str,
    pref_tags: set[str],
    budget_norm: str | None,
) -> tuple[list[dict[str, Any]], bool]:
    timing_meals = [m for m in meals if m.get("timing") == timing]
    if not timing_meals:
        return [], False

    def _matches_prefs(m: dict[str, Any]) -> bool:
        if not pref_tags:
            return True
        m_tags = {str(t).lower() for t in (m.get("dietary_tags") or [])}
        return pref_tags.issubset(m_tags)

    def _matches_budget(m: dict[str, Any]) -> bool:
        if not budget_norm:
            return True
        m_budget = str(m.get("budget_tier", "")).lower()
        if budget_norm == "low":
            return m_budget == "low"
        return True

    strict = [m for m in timing_meals if _matches_prefs(m) and _matches_budget(m)]
    if strict:
        return strict, False

    # Relax budget first, keep dietary preferences
    pref_only = [m for m in timing_meals if _matches_prefs(m)]
    if pref_only:
        return pref_only, True

    # Soft fallback sorted by matching dietary tag count
    scored = sorted(
        timing_meals,
        key=lambda m: len(pref_tags & {str(t).lower() for t in (m.get("dietary_tags") or [])}),
        reverse=True,
    )
    return scored, True


def _scale_meal(meal: dict[str, Any], scale: float) -> dict[str, Any]:
    scaled = copy.deepcopy(meal)
    base_cal = float(meal["calories"])
    base_p = float(meal["protein_g"])
    base_c = float(meal["carbs_g"])
    base_f = float(meal["fats_g"])

    scaled["portion_multiplier"] = round(scale, 2)
    scaled["base_calories"] = round(base_cal)
    scaled["base_protein_g"] = round(base_p, 1)
    scaled["base_carbs_g"] = round(base_c, 1)
    scaled["base_fats_g"] = round(base_f, 1)

    scaled["calories"] = round(base_cal * scale)
    scaled["protein_g"] = round(base_p * scale, 1)
    scaled["carbs_g"] = round(base_c * scale, 1)
    scaled["fats_g"] = round(base_f * scale, 1)
    return scaled


def generate_nutrition_plan(
    weight_kg: float,
    height_cm: float,
    age: int,
    sex: str = "male",
    goal: str = "performance",
    training_days_per_week: int = 4,
    dietary_preferences: list[str] | None = None,
    budget_tier: str | None = None,
    include_optional_meals: bool = False,
) -> dict[str, Any]:
    """Compute Mifflin-St Jeor TDEE/macros and optimize Egyptian meal selection + portion scaling."""
    sex_l = str(sex or "male").strip().lower()
    bmr = 10.0 * float(weight_kg) + 6.25 * float(height_cm) - 5.0 * float(age) + (
        5.0 if sex_l.startswith(("m", "ذ")) else -161.0
    )
    activity = 1.375 if training_days_per_week <= 2 else (1.55 if training_days_per_week <= 4 else 1.725)
    tdee = bmr * activity

    goal_l = str(goal or "performance").strip().lower()
    if goal_l in ("weight_loss", "fat_loss"):
        target_kcal = max(1200, round(tdee - 400))
    elif goal_l in ("hypertrophy", "muscle_gain"):
        target_kcal = round(tdee + 300)
    else:
        target_kcal = round(tdee)

    protein_mult = 2.0 if goal_l in ("hypertrophy", "muscle_gain", "weight_loss", "fat_loss") else 1.8
    protein_g = round(float(weight_kg) * protein_mult)
    fats_g = round((target_kcal * 0.25) / 9.0)
    carbs_g = round(max(50.0, (target_kcal - protein_g * 4.0 - fats_g * 9.0) / 4.0))

    meals = _load_meals()
    pref_tags = {str(t).strip().lower() for t in (dietary_preferences or []) if str(t).strip()}
    budget_norm = str(budget_tier).strip().lower() if budget_tier else None

    active_timings = ALL_TIMINGS if include_optional_meals else CORE_TIMINGS
    pools: dict[str, list[dict[str, Any]]] = {}
    fallback_used = False
    for timing in CORE_TIMINGS:
        pool, used_fb = _filter_meals_for_timing(meals, timing, pref_tags, budget_norm)
        pools[timing] = pool
        fallback_used = fallback_used or used_fb

    opt_pools: dict[str, list[dict[str, Any]]] = {}
    for opt_timing in OPTIONAL_TIMINGS:
        opt_pool, opt_fb = _filter_meals_for_timing(meals, opt_timing, pref_tags, budget_norm)
        opt_pools[opt_timing] = opt_pool
        if include_optional_meals:
            pools[opt_timing] = opt_pool
            fallback_used = fallback_used or opt_fb

    def _meal_tuple(m: dict[str, Any]) -> tuple[dict[str, Any], float, float, float, float, int]:
        g_hit = 1 if goal_l in {str(g).lower() for g in (m.get("goal_tags") or [])} else 0
        return (
            m,
            float(m["calories"]),
            float(m["protein_g"]),
            float(m["carbs_g"]),
            float(m["fats_g"]),
            g_hit,
        )

    def _compute_scale_and_loss(
        c_raw: float,
        p_raw: float,
        cb_raw: float,
        f_raw: float,
        goal_matches: int,
        min_scale: float,
    ) -> tuple[float, float]:
        raw_ratio = target_kcal / max(c_raw, 1.0)
        scale = round(min(MAX_PORTION_SCALE, max(min_scale, raw_ratio)) * 20.0) / 20.0
        scale = min(MAX_PORTION_SCALE, max(min_scale, scale))
        p_scaled = p_raw * scale
        p_err = (
            1.5 * (protein_g - p_scaled) if p_scaled < protein_g else 0.5 * (p_scaled - protein_g)
        ) / max(protein_g, 1)
        loss = (
            3.5 * abs(c_raw * scale - target_kcal) / max(target_kcal, 1)
            + p_err
            + 0.8 * abs(cb_raw * scale - carbs_g) / max(carbs_g, 1)
            + 0.8 * abs(f_raw * scale - fats_g) / max(fats_g, 1)
            + 0.05 * abs(scale - 1.0)
            - 0.12 * goal_matches
        )
        return scale, loss

    daily_meals: dict[str, dict[str, Any]] = {}
    optional_meals: dict[str, dict[str, Any]] = {}

    if include_optional_meals:
        core_items = [[_meal_tuple(m) for m in pools[t]] for t in CORE_TIMINGS]
        opt_items = [[_meal_tuple(m) for m in pools[t]] for t in OPTIONAL_TIMINGS]

        core_entries = [
            (
                tuple(item[0] for item in combo),
                sum(item[1] for item in combo),
                sum(item[2] for item in combo),
                sum(item[3] for item in combo),
                sum(item[4] for item in combo),
                sum(item[5] for item in combo),
            )
            for combo in itertools.product(*core_items)
        ]
        opt_entries = [
            (
                tuple(item[0] for item in combo),
                sum(item[1] for item in combo),
                sum(item[2] for item in combo),
                sum(item[3] for item in combo),
                sum(item[4] for item in combo),
                sum(item[5] for item in combo),
            )
            for combo in itertools.product(*opt_items)
        ]

        min_raw_cal = min(e[1] for e in core_entries) + min(e[1] for e in opt_entries)
        min_scale = 0.55 if target_kcal < min_raw_cal * MIN_PORTION_SCALE * 0.94 else MIN_PORTION_SCALE

        best_core: tuple[dict[str, Any], ...] | None = None
        best_opt_combo: tuple[dict[str, Any], ...] | None = None
        best_scale = 1.0
        best_loss = float("inf")

        for c_meals, c_cal, c_p, c_cb, c_f, c_gm in core_entries:
            for o_meals, o_cal, o_p, o_cb, o_f, o_gm in opt_entries:
                scale, loss = _compute_scale_and_loss(
                    c_cal + o_cal,
                    c_p + o_p,
                    c_cb + o_cb,
                    c_f + o_f,
                    c_gm + o_gm,
                    min_scale,
                )
                if loss < best_loss:
                    best_loss = loss
                    best_core = c_meals
                    best_opt_combo = o_meals
                    best_scale = scale

        selected_by_timing: dict[str, dict[str, Any]] = {}
        if best_core is not None:
            for timing, meal in zip(CORE_TIMINGS, best_core):
                selected_by_timing[timing] = _scale_meal(meal, best_scale)
        if best_opt_combo is not None:
            for opt_timing, meal in zip(OPTIONAL_TIMINGS, best_opt_combo):
                scaled_opt = _scale_meal(meal, best_scale)
                selected_by_timing[opt_timing] = scaled_opt
                optional_meals[opt_timing] = scaled_opt

        for timing in active_timings:
            if timing in selected_by_timing:
                daily_meals[timing] = selected_by_timing[timing]
    else:
        # Exhaustive search over 4 core timings (<= 6^4 = 1,296 combinations)
        core_items = [[_meal_tuple(m) for m in pools[t]] for t in CORE_TIMINGS]
        best_combo: tuple[dict[str, Any], ...] | None = None
        best_scale = 1.0
        best_loss = float("inf")

        for combo in itertools.product(*core_items):
            c_raw = sum(item[1] for item in combo)
            p_raw = sum(item[2] for item in combo)
            cb_raw = sum(item[3] for item in combo)
            f_raw = sum(item[4] for item in combo)
            goal_matches = sum(item[5] for item in combo)
            scale, loss = _compute_scale_and_loss(
                c_raw, p_raw, cb_raw, f_raw, goal_matches, MIN_PORTION_SCALE
            )
            if loss < best_loss:
                best_loss = loss
                best_combo = tuple(item[0] for item in combo)
                best_scale = scale

        if best_combo is not None:
            for timing, meal in zip(CORE_TIMINGS, best_combo):
                daily_meals[timing] = _scale_meal(meal, best_scale)

        for opt_timing in OPTIONAL_TIMINGS:
            opt_pool = opt_pools.get(opt_timing, [])
            if opt_pool:
                best_opt = max(
                    opt_pool,
                    key=lambda m: (
                        1 if goal_l in {str(g).lower() for g in (m.get("goal_tags") or [])} else 0,
                        float(m["protein_g"]) / max(float(m["calories"]), 1.0),
                    ),
                )
                optional_meals[opt_timing] = _scale_meal(best_opt, 1.0)

    total_cal = sum(float(m["calories"]) for m in daily_meals.values())
    total_p = sum(float(m["protein_g"]) for m in daily_meals.values())
    total_c = sum(float(m["carbs_g"]) for m in daily_meals.values())
    total_f = sum(float(m["fats_g"]) for m in daily_meals.values())

    return {
        "target_calories": target_kcal,
        "macros": {"protein_g": protein_g, "carbs_g": carbs_g, "fats_g": fats_g},
        "daily_meals": daily_meals,
        "optional_meals": optional_meals,
        "planned_totals": {
            "calories": round(total_cal),
            "protein_g": round(total_p, 1),
            "carbs_g": round(total_c, 1),
            "fats_g": round(total_f, 1),
            "calorie_delta": round(total_cal - target_kcal),
            "calorie_error_pct": round(abs(total_cal - target_kcal) / max(target_kcal, 1) * 100.0, 2),
        },
        "dietary_fallback_used": fallback_used,
    }
