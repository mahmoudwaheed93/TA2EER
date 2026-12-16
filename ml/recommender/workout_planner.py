"""Hybrid 3-stage sport-specific workout planner and cosine-similarity safe exercise swapper."""
from __future__ import annotations

import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from ml.data_pipeline.taxonomy_and_arabic import CANONICAL_MUSCLE_SET, FREE_TO_CANONICAL_BASE

ROOT = Path(os.environ.get("TA2EER_ROOT", Path(__file__).resolve().parents[2]))

EQUIPMENT_ALIASES: dict[str, str] = {
    "dumbbells": "dumbbell",
    "dumbbell": "dumbbell",
    "barbells": "barbell",
    "barbell": "barbell",
    "kettlebells": "kettlebell",
    "kettlebell": "kettlebell",
    "cables": "cable",
    "cable": "cable",
    "machines": "machine",
    "machine": "machine",
    "bands": "resistance_band",
    "band": "resistance_band",
    "resistance_band": "resistance_band",
    "resistance_bands": "resistance_band",
    "ez_bar": "ez_bar",
    "ez-bar": "ez_bar",
    "e-z_curl_bar": "ez_bar",
    "smith_machine": "smith_machine",
    "smith": "smith_machine",
    "trap_bar": "trap_bar",
    "hex_bar": "trap_bar",
    "none": "bodyweight",
    "body_only": "bodyweight",
    "body_weight": "bodyweight",
    "bodyweight": "bodyweight",
    "stability_ball": "stability_ball",
    "exercise_ball": "stability_ball",
    "swiss_ball": "stability_ball",
    "medicine_ball": "medicine_ball",
    "foam_roll": "foam_roller",
    "foam_roller": "foam_roller",
}

BENCHMARK_METRIC_TO_MUSCLES: dict[str, tuple[str, ...]] = {
    "running_time_sec": ("hamstrings", "quadriceps", "gluteus_maximus", "gastrocnemius"),
    "sprint_speed_kmh": ("hamstrings", "quadriceps", "gluteus_maximus", "gastrocnemius"),
    "jumping_ability_cm": ("quadriceps", "gluteus_maximus", "gastrocnemius", "soleus"),
    "flexibility_cm": ("hamstrings", "hip_flexors", "erector_spinae"),
    "muscular_strength_kg": ("quadriceps", "gluteus_maximus", "pectoralis_major", "latissimus_dorsi"),
    "endurance_min": ("quadriceps", "hamstrings", "gastrocnemius", "rectus_abdominis"),
}


@lru_cache(maxsize=1)
def _load_exercises() -> list[dict[str, Any]]:
    path = ROOT / "data" / "processed" / "exercises_master.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_sport_demands() -> dict[str, Any]:
    path = ROOT / "data" / "knowledge_graph" / "sport_demands.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_safety_guardrails() -> dict[str, Any]:
    path = ROOT / "data" / "knowledge_graph" / "safety_guardrails.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_equipment_token(raw: str) -> str:
    tok = re.sub(r"[\s\-]+", "_", str(raw).strip().lower())
    return EQUIPMENT_ALIASES.get(tok, tok)


def _normalize_equipment_set(equipment: list[str] | None) -> set[str] | None:
    if equipment is None:
        return None
    allowed = {_normalize_equipment_token(e) for e in equipment if str(e).strip()}
    allowed.add("bodyweight")
    return allowed


def _build_feature_vector(ex: dict[str, Any]) -> dict[str, float]:
    vec: dict[str, float] = {}
    for m in ex.get("primaryMuscles") or []:
        vec[f"pm:{m}"] = vec.get(f"pm:{m}", 0.0) + 2.0
    for m in ex.get("secondaryMuscles") or []:
        vec[f"sm:{m}"] = vec.get(f"sm:{m}", 0.0) + 1.0
    for r in ex.get("bodymap_regions") or []:
        vec[f"bm:{r}"] = vec.get(f"bm:{r}", 0.0) + 0.5
    if ex.get("force"):
        vec[f"force:{ex['force']}"] = 0.8
    if ex.get("mechanic"):
        vec[f"mech:{ex['mechanic']}"] = 0.6
    if ex.get("category"):
        vec[f"cat:{ex['category']}"] = 0.8
    if ex.get("equipment"):
        vec[f"eq:{_normalize_equipment_token(ex['equipment'])}"] = 0.5
    if ex.get("level"):
        vec[f"lvl:{ex['level']}"] = 0.3

    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm <= 1e-12:
        return {}
    return {k: v / norm for k, v in vec.items()}


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(val * vec_b.get(k, 0.0) for k, val in vec_a.items())


@lru_cache(maxsize=1)
def _load_indices() -> dict[str, Any]:
    exercises = _load_exercises()
    sports = _load_sport_demands()
    guardrails = _load_safety_guardrails()

    by_id: dict[str, dict[str, Any]] = {}
    by_id_lower: dict[str, dict[str, Any]] = {}
    by_glb_id: dict[str, dict[str, Any]] = {}
    feature_vectors: dict[str, dict[str, float]] = {}

    for ex in exercises:
        eid = ex["id"]
        by_id[eid] = ex
        by_id_lower[eid.lower()] = ex
        glb_id = ex.get("glb_id")
        if glb_id and ex.get("glb_match_type") == "exact":
            by_glb_id[str(glb_id).lower()] = ex
        feature_vectors[eid] = _build_feature_vector(ex)

    sports_by_lower: dict[str, tuple[str, dict[str, Any]]] = {
        k.lower(): (k, v) for k, v in sports.items()
    }

    alias_to_rule: dict[str, dict[str, Any]] = {}
    for rule_key, rule_info in guardrails.get("contraindication_rules", {}).items():
        entry = {
            "rule_key": rule_key,
            "required_safety_tag": rule_info["required_safety_tag"],
            "prehab_muscles": set(rule_info.get("prehab_muscles", [])),
        }
        tokens = [rule_key] + list(rule_info.get("aliases", []))
        for tok in tokens:
            norm_u = re.sub(r"[\s\-]+", "_", str(tok).strip().lower())
            norm_s = norm_u.replace("_", " ")
            alias_to_rule[norm_u] = entry
            alias_to_rule[norm_s] = entry

    return {
        "by_id": by_id,
        "by_id_lower": by_id_lower,
        "by_glb_id": by_glb_id,
        "feature_vectors": feature_vectors,
        "sports_by_lower": sports_by_lower,
        "alias_to_rule": alias_to_rule,
    }


def _resolve_contraindications(
    contraindications: list[str] | None,
    axial_load_restricted: bool,
) -> tuple[set[str], set[str], set[str], bool]:
    indices = _load_indices()
    alias_to_rule = indices["alias_to_rule"]

    active_rules: set[str] = set()
    required_tags: set[str] = set()
    prehab_muscles: set[str] = set()
    axial_flag = bool(axial_load_restricted)

    for raw_c in contraindications or []:
        c_str = str(raw_c).strip().lower()
        if not c_str:
            continue
        c_u = re.sub(r"[\s\-]+", "_", c_str)
        rule = alias_to_rule.get(c_u) or alias_to_rule.get(c_str)
        if rule:
            active_rules.add(rule["rule_key"])
            required_tags.add(rule["required_safety_tag"])
            prehab_muscles.update(rule["prehab_muscles"])
            if rule["rule_key"] == "axial_load":
                axial_flag = True

    if axial_flag:
        axial_rule = alias_to_rule.get("axial_load")
        if axial_rule:
            active_rules.add("axial_load")
            required_tags.add(axial_rule["required_safety_tag"])
            prehab_muscles.update(axial_rule["prehab_muscles"])
        else:
            required_tags.add("no_axial_load")

    return active_rules, required_tags, prehab_muscles, axial_flag


def _normalize_weak_muscles(weak_points: list[str] | None) -> set[str]:
    muscles: set[str] = set()
    for wp in weak_points or []:
        tok = re.sub(r"[\s\-]+", "_", str(wp).strip().lower())
        if tok in CANONICAL_MUSCLE_SET:
            muscles.add(tok)
        elif tok in BENCHMARK_METRIC_TO_MUSCLES:
            muscles.update(BENCHMARK_METRIC_TO_MUSCLES[tok])
        elif tok in FREE_TO_CANONICAL_BASE:
            muscles.add(FREE_TO_CANONICAL_BASE[tok])
        elif tok.replace("_", " ") in FREE_TO_CANONICAL_BASE:
            muscles.add(FREE_TO_CANONICAL_BASE[tok.replace("_", " ")])
    return muscles


def _is_exercise_safe(
    ex: dict[str, Any],
    allowed_eq: set[str] | None,
    required_tags: set[str],
    axial_restricted: bool,
    experience_tier: str,
    phv_stage: str | None = None,
) -> bool:
    eq = _normalize_equipment_token(str(ex.get("equipment", "bodyweight")))
    if allowed_eq is not None and eq not in allowed_eq:
        return False

    tags = set(ex.get("tags") or [])
    if axial_restricted and "no_axial_load" not in tags:
        return False

    for req_tag in required_tags:
        if req_tag not in tags:
            return False

    category = str(ex.get("category", "")).lower()
    level = str(ex.get("level", "")).lower()
    exp_l = str(experience_tier or "intermediate").lower()
    phv_l = str(phv_stage or "").lower()

    is_youth_restricted = axial_restricted or ("pre" in phv_l) or ("circa" in phv_l)
    if is_youth_restricted or exp_l == "beginner":
        if category == "olympic" or level == "advanced":
            return False

    return True


def _format_plan_exercise(
    ex: dict[str, Any],
    sets: int,
    reps: str,
    rest_sec: int,
) -> dict[str, Any]:
    if str(ex.get("category", "")).lower() == "stretching":
        sets, reps, rest_sec = 2, "30-45s", 45
    return {
        "exercise_id": ex["id"],
        "name": ex["name"],
        "name_ar": ex.get("name_ar"),
        "sets": sets,
        "reps": reps,
        "rest_sec": rest_sec,
        "primaryMuscles": ex.get("primaryMuscles", []),
        "secondaryMuscles": ex.get("secondaryMuscles", []),
        "glb_file": ex.get("glb_file"),
        "glb_id": ex.get("glb_id"),
        "equipment": ex.get("equipment"),
        "level": ex.get("level"),
        "category": ex.get("category"),
        "force": ex.get("force"),
        "bodymap_regions": ex.get("bodymap_regions", []),
        "tags": ex.get("tags", []),
    }


def _apply_phv_rep_floor(
    sets: int,
    reps: str,
    rest_sec: int,
    axial_restricted: bool,
    phv_stage: str | None,
) -> tuple[int, str, int]:
    guardrails = _load_safety_guardrails()
    phv_rules = guardrails.get("mirwald_phv_guardrails", {})
    floor = 1
    phv_s = str(phv_stage or "").strip().lower()
    if "pre" in phv_s:
        floor = int(phv_rules.get("Pre-PHV", {}).get("rep_range_floor", 8))
    elif "circa" in phv_s:
        floor = int(phv_rules.get("Circa-PHV", {}).get("rep_range_floor", 6))
    elif axial_restricted:
        floor = int(phv_rules.get("Pre-PHV", {}).get("rep_range_floor", 8))

    if floor <= 1:
        return sets, reps, rest_sec

    try:
        low_rep = int(str(reps).split("-")[0])
    except ValueError:
        return sets, reps, rest_sec

    if low_rep < floor:
        if floor >= 8:
            return min(sets, 3), "8-10", min(rest_sec, 90)
        return min(sets, 3), "6-10", min(rest_sec, 90)
    return sets, reps, rest_sec


def generate_weekly_plan(
    sport: str,
    goal: str = "strength",
    days_per_week: int = 3,
    experience_tier: str = "intermediate",
    equipment: list[str] | None = None,
    contraindications: list[str] | None = None,
    axial_load_restricted: bool = False,
    weak_points: list[str] | None = None,
    phv_stage: str | None = None,
) -> dict[str, Any]:
    """Generate a personalized, multi-injury-safe weekly gym schedule tailored to the athlete's sport."""
    exercises = _load_exercises()
    guardrails = _load_safety_guardrails()
    indices = _load_indices()
    sports_by_lower = indices["sports_by_lower"]

    sport_key_l = str(sport or "Football").strip().lower()
    if sport_key_l in sports_by_lower:
        canonical_sport, sport_info = sports_by_lower[sport_key_l]
        output_sport = canonical_sport
    else:
        canonical_sport, sport_info = sports_by_lower["football"]
        output_sport = sport or "Football"

    priority_muscles = set(sport_info.get("priority_muscles", []))
    sport_demands = sport_info.get("demands", {})
    sport_injury_profile = guardrails.get("sport_injury_profiles", {}).get(canonical_sport, {})
    sport_prehab = set(sport_injury_profile.get("prehab_priority_muscles", []))

    active_rules, required_tags, contra_prehab, axial_restricted = _resolve_contraindications(
        contraindications, axial_load_restricted
    )
    prehab_muscles = sport_prehab | contra_prehab
    weak_muscles = _normalize_weak_muscles(weak_points)
    allowed_eq = _normalize_equipment_set(equipment)

    goal_l = str(goal or "strength").strip().lower()
    exp_l = str(experience_tier or "intermediate").strip().lower()

    # Stage 1 & 2: Safety Filtering + Multi-Factor Scoring
    candidates: list[tuple[float, dict[str, Any]]] = []
    for ex in exercises:
        if not _is_exercise_safe(ex, allowed_eq, required_tags, axial_restricted, exp_l, phv_stage):
            continue

        prim = set(ex.get("primaryMuscles") or [])
        sec = set(ex.get("secondaryMuscles") or [])
        muscle_overlap = len(prim & priority_muscles) * 2.0 + len(sec & priority_muscles) * 0.8
        weak_boost = len(prim & weak_muscles) * 1.8 + len(sec & weak_muscles) * 0.7
        prehab_boost = len(prim & prehab_muscles) * 0.9 + len(sec & prehab_muscles) * 0.4

        ex_goals = {str(g).lower() for g in (ex.get("goals") or [])}
        ex_cat = str(ex.get("category", "")).lower()
        goal_match = 1.5 if (goal_l in ex_goals or ex_cat == goal_l) else 0.0
        if float(sport_demands.get("power", 0.0)) >= 0.85 and ex_cat == "plyometrics":
            goal_match += 0.6

        ex_lvl = str(ex.get("level", "")).lower()
        if ex_lvl == exp_l:
            level_match = 1.0
        elif (exp_l in ("beginner", "advanced") and ex_lvl == "intermediate") or (
            exp_l == "intermediate" and ex_lvl in ("beginner", "advanced")
        ):
            level_match = 0.4
        else:
            level_match = 0.1

        glb_match = str(ex.get("glb_match_type") or "").lower()
        glb_bonus = 0.6 if glb_match == "exact" else (0.25 if glb_match == "variant" else 0.0)

        score = muscle_overlap + weak_boost + prehab_boost + goal_match + level_match + glb_bonus
        candidates.append((score, ex))

    candidates.sort(key=lambda item: (item[0], item[1]["id"]), reverse=True)

    # Stage 3: Day-by-Day Diversity Selection & NSCA/ACSM + PHV Prescription
    days = max(1, min(int(days_per_week), 7))
    per_day = 5 if len(candidates) >= days * 5 else (4 if len(candidates) >= days * 4 else max(1, min(4, len(candidates))))
    pool = candidates[: max(days * per_day * 4, 40)]

    day_lists: list[list[dict[str, Any]]] = [[] for _ in range(days)]
    day_used_ids: list[set[str]] = [set() for _ in range(days)]
    day_used_glb: list[set[str]] = [set() for _ in range(days)]
    day_covered_muscles: list[set[str]] = [set() for _ in range(days)]
    day_covered_forces: list[set[str]] = [set() for _ in range(days)]
    week_used_ids: set[str] = set()

    for _slot in range(per_day):
        for d in range(days):
            best_choice: dict[str, Any] | None = None
            best_adj_score = -1e9

            # Prefer exercises unused anywhere in the week; fall back to unused on this day if pool is tiny
            for allow_week_reuse in (False, True):
                for base_score, ex in pool:
                    eid = ex["id"]
                    if eid in day_used_ids[d]:
                        continue
                    if not allow_week_reuse and eid in week_used_ids:
                        continue

                    adj = base_score
                    glb_id = str(ex.get("glb_id") or "")
                    if glb_id and glb_id in day_used_glb[d]:
                        adj -= 3.0
                    prim = set(ex.get("primaryMuscles") or [])
                    new_muscles = prim - day_covered_muscles[d]
                    adj += 1.2 * len(new_muscles)
                    force = str(ex.get("force") or "").lower()
                    if force and force not in day_covered_forces[d]:
                        adj += 0.8

                    if adj > best_adj_score:
                        best_adj_score = adj
                        best_choice = ex
                if best_choice is not None:
                    break

            if best_choice is not None:
                day_lists[d].append(best_choice)
                day_used_ids[d].add(best_choice["id"])
                week_used_ids.add(best_choice["id"])
                if best_choice.get("glb_id"):
                    day_used_glb[d].add(str(best_choice["glb_id"]))
                day_covered_muscles[d].update(best_choice.get("primaryMuscles") or [])
                if best_choice.get("force"):
                    day_covered_forces[d].add(str(best_choice["force"]).lower())

    sets_reps = {
        "strength": (4, "4-6", 120),
        "power": (4, "3-5", 150),
        "hypertrophy": (3, "8-12", 75),
        "endurance": (3, "15-20", 45),
    }.get(goal_l, (3, "8-12", 75))
    sets, reps, rest_sec = _apply_phv_rep_floor(*sets_reps, axial_restricted=axial_restricted, phv_stage=phv_stage)

    weekly_plan = []
    for d in range(days):
        weekly_plan.append({
            "day": d + 1,
            "focus": f"{output_sport} Conditioning Day {d + 1}",
            "exercises": [_format_plan_exercise(ex, sets, reps, rest_sec) for ex in day_lists[d]],
        })

    return {
        "sport": output_sport,
        "sport_ar": sport_info["ar_name"],
        "goal": goal,
        "days_per_week": days,
        "applied_contraindications": sorted(active_rules),
        "axial_load_restricted": axial_restricted,
        "weekly_plan": weekly_plan,
    }


def _resolve_exercise(exercise_id: str) -> dict[str, Any] | None:
    indices = _load_indices()
    key = str(exercise_id or "").strip()
    if not key:
        return None
    if key.lower().endswith(".glb"):
        key = key[:-4]
    key_l = key.lower()
    return indices["by_id"].get(key) or indices["by_id_lower"].get(key_l) or indices["by_glb_id"].get(key_l)


def swap_exercise(
    exercise_id: str,
    reason: str = "",
    athlete_profile: dict[str, Any] | None = None,
    contraindications: list[str] | None = None,
    axial_load_restricted: bool | None = None,
    equipment: list[str] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Find safe cosine-similarity replacement exercises for a contraindicated or unavailable exercise."""
    source = _resolve_exercise(exercise_id)
    if source is None:
        raise ValueError(f"Unknown exercise_id: '{exercise_id}'")

    indices = _load_indices()
    exercises = _load_exercises()
    alias_to_rule = indices["alias_to_rule"]
    feature_vectors = indices["feature_vectors"]

    profile = athlete_profile or {}
    merged_contras: list[str] = []
    merged_contras.extend(profile.get("contraindications") or [])
    merged_contras.extend(profile.get("injury_history") or [])
    merged_contras.extend(contraindications or [])

    reason_l = str(reason or "").lower()
    reason_norm = re.sub(r"[\s\-]+", "_", reason_l)
    for alias_key, rule_info in alias_to_rule.items():
        if re.search(rf"(?<![a-z0-9_]){re.escape(alias_key)}(?![a-z0-9_])", reason_l) or re.search(
            rf"(?<![a-z0-9_]){re.escape(alias_key)}(?![a-z0-9_])", reason_norm
        ):
            merged_contras.append(rule_info["rule_key"])

    axial_flag = (
        bool(axial_load_restricted)
        if axial_load_restricted is not None
        else bool(profile.get("axial_load_restricted", False))
    )
    active_rules, required_tags, _, axial_flag = _resolve_contraindications(merged_contras, axial_flag)

    effective_eq = equipment if equipment is not None else profile.get("equipment")
    allowed_eq = _normalize_equipment_set(effective_eq)

    # Handle equipment unavailability stated in reason
    source_eq = _normalize_equipment_token(str(source.get("equipment", "bodyweight")))
    excluded_eq: set[str] = set()
    if any(kw in reason_l for kw in ("unavailable", "missing", "no equipment", "broken", "without equipment")):
        if source_eq != "bodyweight":
            excluded_eq.add(source_eq)
    for eq_tok, canonical_eq in EQUIPMENT_ALIASES.items():
        if f"no {eq_tok.replace('_', ' ')}" in reason_l or f"no_{eq_tok}" in reason_norm or f"without {eq_tok.replace('_', ' ')}" in reason_l:
            if canonical_eq != "bodyweight":
                excluded_eq.add(canonical_eq)

    exp_tier = str(profile.get("experience_tier", "intermediate"))
    phv_stage = profile.get("phv_stage")

    src_vec = feature_vectors.get(source["id"], {})
    ranked: list[tuple[float, float, dict[str, Any]]] = []

    for ex in exercises:
        if ex["id"] == source["id"]:
            continue
        ex_eq = _normalize_equipment_token(str(ex.get("equipment", "bodyweight")))
        if ex_eq in excluded_eq:
            continue
        if not _is_exercise_safe(ex, allowed_eq, required_tags, axial_flag, exp_tier, phv_stage):
            continue

        sim = _cosine_similarity(src_vec, feature_vectors.get(ex["id"], {}))
        tie_bonus = 0.03 if ex.get("glb_file") else 0.0
        ranked.append((sim + tie_bonus, sim, ex))

    ranked.sort(key=lambda item: (item[0], item[2]["id"]), reverse=True)
    k = max(1, int(top_k))
    alternatives = []
    for _, raw_sim, ex in ranked[:k]:
        alternatives.append({
            "exercise_id": ex["id"],
            "name": ex["name"],
            "name_ar": ex.get("name_ar"),
            "equipment": ex.get("equipment"),
            "level": ex.get("level"),
            "category": ex.get("category"),
            "primaryMuscles": ex.get("primaryMuscles", []),
            "secondaryMuscles": ex.get("secondaryMuscles", []),
            "glb_file": ex.get("glb_file"),
            "tags": ex.get("tags", []),
            "similarity_score": round(raw_sim, 4),
        })

    replacement = alternatives[0] if alternatives else None
    best_sim = alternatives[0]["similarity_score"] if alternatives else 0.0

    return {
        "original_exercise_id": source["id"],
        "original_name": source["name"],
        "reason": reason,
        "replacement": replacement,
        "alternatives": alternatives,
        "similarity_score": best_sim,
        "applied_constraints": sorted(active_rules),
    }
