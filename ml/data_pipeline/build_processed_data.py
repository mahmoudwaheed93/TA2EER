"""Build unified processed datasets, sport benchmarks, and knowledge graph validations for TA2EER."""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("TA2EER_ROOT", Path(__file__).resolve().parents[2]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.data_pipeline.taxonomy_and_arabic import (
    CANONICAL_MUSCLE_SET,
    MUSCLE_AR,
    canonicalize_muscle_list,
    muscles_to_bodymap_regions,
    translate_exercise_name_ar,
)
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
KG = ROOT / "data" / "knowledge_graph"
GLB_MODELS_DIR = ROOT / "frontend_3d" / "models_glb" / "pack" / "models"

SAFETY_TAGS: frozenset[str] = frozenset({
    "no_axial_load",
    "knee_safe",
    "shoulder_safe",
    "lower_back_safe",
    "elbow_safe",
    "ankle_safe",
    "hamstring_safe",
})

SPORT_DEMANDS: dict[str, dict[str, Any]] = {
    "Football": {
        "ar_name": "كرة القدم",
        "demands": {"strength": 0.7, "power": 0.9, "speed": 0.95, "agility": 0.9, "endurance": 0.9, "mobility": 0.75, "core": 0.85},
        "priority_muscles": ["quadriceps", "hamstrings", "gluteus_maximus", "gastrocnemius", "rectus_abdominis", "hip_flexors"],
    },
    "Basketball": {
        "ar_name": "كرة السلة",
        "demands": {"strength": 0.75, "power": 0.95, "speed": 0.85, "agility": 0.9, "endurance": 0.8, "mobility": 0.75, "core": 0.85},
        "priority_muscles": ["quadriceps", "gluteus_maximus", "gastrocnemius", "anterior_deltoid", "pectoralis_major", "rectus_abdominis"],
    },
    "Tennis": {
        "ar_name": "التنس",
        "demands": {"strength": 0.7, "power": 0.85, "speed": 0.85, "agility": 0.95, "endurance": 0.8, "mobility": 0.85, "core": 0.9},
        "priority_muscles": ["obliques", "anterior_deltoid", "forearm_flexors", "quadriceps", "gluteus_medius", "rhomboids"],
    },
    "Swimming": {
        "ar_name": "السباحة",
        "demands": {"strength": 0.8, "power": 0.8, "speed": 0.85, "agility": 0.5, "endurance": 0.95, "mobility": 0.9, "core": 0.95},
        "priority_muscles": ["latissimus_dorsi", "pectoralis_major", "anterior_deltoid", "triceps_brachii", "rectus_abdominis", "quadriceps"],
    },
    "Athletics": {
        "ar_name": "ألعاب القوى",
        "demands": {"strength": 0.75, "power": 0.95, "speed": 1.0, "agility": 0.75, "endurance": 0.85, "mobility": 0.8, "core": 0.85},
        "priority_muscles": ["hamstrings", "quadriceps", "gluteus_maximus", "gastrocnemius", "soleus", "hip_flexors"],
    },
    "Volleyball": {
        "ar_name": "الكرة الطائرة",
        "demands": {"strength": 0.75, "power": 0.95, "speed": 0.75, "agility": 0.85, "endurance": 0.7, "mobility": 0.8, "core": 0.85},
        "priority_muscles": ["quadriceps", "gluteus_maximus", "gastrocnemius", "anterior_deltoid", "triceps_brachii", "rectus_abdominis"],
    },
    "Handball": {
        "ar_name": "كرة اليد",
        "demands": {"strength": 0.85, "power": 0.9, "speed": 0.85, "agility": 0.9, "endurance": 0.85, "mobility": 0.75, "core": 0.9},
        "priority_muscles": ["pectoralis_major", "anterior_deltoid", "triceps_brachii", "quadriceps", "obliques", "latissimus_dorsi"],
    },
    "Squash": {
        "ar_name": "الإسكواش",
        "demands": {"strength": 0.65, "power": 0.8, "speed": 0.9, "agility": 1.0, "endurance": 0.95, "mobility": 0.85, "core": 0.9},
        "priority_muscles": ["quadriceps", "gluteus_maximus", "hamstrings", "forearm_flexors", "obliques", "gastrocnemius"],
    },
    "Weightlifting": {
        "ar_name": "رفع الأثقال",
        "demands": {"strength": 1.0, "power": 0.95, "speed": 0.6, "agility": 0.4, "endurance": 0.5, "mobility": 0.85, "core": 0.95},
        "priority_muscles": ["quadriceps", "gluteus_maximus", "erector_spinae", "trapezius", "pectoralis_major", "latissimus_dorsi"],
    },
    "Boxing": {
        "ar_name": "الملاكمة",
        "demands": {"strength": 0.8, "power": 0.9, "speed": 0.9, "agility": 0.9, "endurance": 0.95, "mobility": 0.8, "core": 0.95},
        "priority_muscles": ["anterior_deltoid", "pectoralis_major", "triceps_brachii", "obliques", "rectus_abdominis", "gastrocnemius"],
    },
    "Taekwondo": {
        "ar_name": "التايكوندو",
        "demands": {"strength": 0.7, "power": 0.95, "speed": 0.95, "agility": 0.95, "endurance": 0.85, "mobility": 1.0, "core": 0.9},
        "priority_muscles": ["hip_flexors", "quadriceps", "hamstrings", "gluteus_medius", "gastrocnemius", "obliques"],
    },
    "Karate": {
        "ar_name": "الكاراتيه",
        "demands": {"strength": 0.75, "power": 0.95, "speed": 0.95, "agility": 0.9, "endurance": 0.8, "mobility": 0.95, "core": 0.9},
        "priority_muscles": ["quadriceps", "gluteus_maximus", "anterior_deltoid", "triceps_brachii", "obliques", "hip_flexors"],
    },
    "Badminton": {
        "ar_name": "الريشة الطائرة",
        "demands": {"strength": 0.65, "power": 0.85, "speed": 0.9, "agility": 0.95, "endurance": 0.85, "mobility": 0.85, "core": 0.85},
        "priority_muscles": ["quadriceps", "gastrocnemius", "anterior_deltoid", "forearm_flexors", "obliques", "gluteus_maximus"],
    },
}

EXACT_GLB_BY_ID: dict[str, str] = {
    "repdb_barbell-row": "bent_over_row",
    "repdb_bicep-curl": "bicep_curl",
    "repdb_bodyweight-calf-raise": "calf_raise",
    "repdb_crunches": "crunch",
    "repdb_deadlift": "deadlift",
    "repdb_dumbbell-shoulder-press": "dumbbell_shoulder_press",
    "repdb_dumbbell-front-raise": "front_raise",
    "repdb_glute-bridge": "glute_bridge",
    "repdb_good-morning": "good_morning",
    "repdb_hammer-curl": "hammer_curl",
    "repdb_high-knees": "high_knees",
    "repdb_jumping-jacks": "jumping_jack",
    "repdb_lateral-raise": "lateral_raise",
    "repdb_lunge": "lunge",
    "repdb_ohp": "overhead_press",
    "repdb_overhead-tricep-extension": "overhead_tricep_extension",
    "repdb_plank": "plank",
    "repdb_push-up": "push_up",
    "repdb_reverse-lunge": "reverse_lunge",
    "repdb_romanian-deadlift": "romanian_deadlift",
    "repdb_bodyweight-squat": "squat",
    "repdb_sumo-squat": "sumo_squat",
    "repdb_superman": "superman",
    "repdb_wall-sit": "wall_sit",
}

# Prioritized movement-family variant rules (specific before general)
VARIANT_GLB_RULES: list[tuple[str, str]] = [
    (r"\breverse lunge\b", "reverse_lunge"),
    (r"\b(lunge|split squat)\b", "lunge"),
    (r"\bsumo squat\b", "sumo_squat"),
    (r"\b(squat|goblet squat|front squat|back squat|box squat)\b", "squat"),
    (r"\b(romanian deadlift|rdl|stiff[- ]legged deadlift|straight[- ]leg deadlift)\b", "romanian_deadlift"),
    (r"\bdeadlift\b", "deadlift"),
    (r"\bglute bridge|hip thrust\b", "glute_bridge"),
    (r"\bgood morning\b", "good_morning"),
    (r"\bcalf raise\b", "calf_raise"),
    (r"\bwall sit\b", "wall_sit"),
    (r"\bdumbbell shoulder press|arnold press\b", "dumbbell_shoulder_press"),
    (r"\b(overhead press|shoulder press|military press|push press)\b", "overhead_press"),
    (r"\b(overhead tricep|overhead triceps|triceps extension|tricep extension)\b", "overhead_tricep_extension"),
    (r"\blateral raise\b", "lateral_raise"),
    (r"\bfront raise\b", "front_raise"),
    (r"\bhammer curl\b", "hammer_curl"),
    (r"\b(bicep curl|biceps curl|barbell curl|dumbbell curl|preacher curl|concentration curl)\b", "bicep_curl"),
    (r"\b(bent[- ]over.*row|pendlay row|barbell row|dumbbell row)\b", "bent_over_row"),
    (r"\bpush[- ]?up\b", "push_up"),
    (r"\bplank\b", "plank"),
    (r"\bcrunch(es)?\b", "crunch"),
    (r"\bsuperman\b", "superman"),
    (r"\bhigh knees?\b", "high_knees"),
    (r"\bjumping jack(s)?\b", "jumping_jack"),
]

BENCHMARK_METRICS: dict[str, str] = {
    "running_time_sec": "lower_is_better",
    "sprint_speed_kmh": "higher_is_better",
    "jumping_ability_cm": "higher_is_better",
    "flexibility_cm": "higher_is_better",
    "muscular_strength_kg": "higher_is_better",
    "endurance_min": "higher_is_better",
}


def normalize_equipment(raw_eq: Any) -> str:
    if raw_eq is None:
        return "bodyweight"
    eq = str(raw_eq).strip().lower()
    mapping = {
        "": "bodyweight",
        "none": "bodyweight",
        "body only": "bodyweight",
        "bodyweight": "bodyweight",
        "e-z curl bar": "ez_bar",
        "ez-bar": "ez_bar",
        "kettlebells": "kettlebell",
        "bands": "resistance_band",
        "loop_band": "resistance_band",
        "resistance band": "resistance_band",
        "exercise ball": "stability_ball",
        "foam roll": "foam_roller",
        "medicine ball": "medicine_ball",
        "flat_bench": "bench",
        "trap bar": "trap_bar",
        "smith machine": "smith_machine",
    }
    return mapping.get(eq, eq.replace(" ", "_").replace("-", "_"))


def normalize_category(raw_cat: Any) -> str:
    cat = str(raw_cat or "strength").strip().lower()
    if cat == "olympic weightlifting":
        return "olympic"
    if cat in ("powerlifting", "strongman"):
        return "strength"
    return cat


def normalize_level(raw_level: Any) -> str:
    lvl = str(raw_level or "intermediate").strip().lower()
    if lvl == "expert":
        return "advanced"
    if lvl in ("beginner", "intermediate", "advanced"):
        return lvl
    return "intermediate"


def normalize_force(raw_force: Any, name: str, category: str) -> str:
    if raw_force and str(raw_force).strip().lower() not in ("none", "null"):
        return str(raw_force).strip().lower()
    name_l = name.lower()
    if category == "stretching" or any(k in name_l for k in ("plank", "hold", "wall sit")):
        return "static"
    if any(k in name_l for k in ("curl", "row", "pull", "deadlift", "chin")):
        return "pull"
    if any(k in name_l for k in ("press", "squat", "push", "extension", "lunge", "raise")):
        return "push"
    return "dynamic"


def normalize_mechanic(raw_mech: Any, category: str, primary: list[str], secondary: list[str]) -> str:
    if raw_mech and str(raw_mech).strip().lower() not in ("none", "null"):
        return str(raw_mech).strip().lower()
    if category == "stretching" or (len(primary) <= 1 and len(secondary) == 0):
        return "isolation"
    return "compound"


def compute_safety_tags(
    name: str,
    instructions: list[str],
    category: str,
    equipment: str,
    primary: list[str],
    existing_tags: list[str] | None = None,
) -> list[str]:
    """Deterministically compute all 7 biomechanical safety tags while keeping non-safety RepDB tags."""
    name_l = name.lower()
    instr_l = " ".join(instructions).lower()
    prim_set = set(primary)

    semantic_tags = [t for t in (existing_tags or []) if t not in SAFETY_TAGS]
    computed: list[str] = []

    # 1. no_axial_load
    axial_eq = equipment in {"barbell", "trap_bar", "smith_machine"}
    axial_kw = any(
        k in name_l
        for k in (
            "squat", "deadlift", "good morning", "overhead press", "shoulder press",
            "military press", "push press", "thruster", "clean", "snatch", "jerk",
            "calf raise", "lunge", "step-up", "step up", "rack pull", "shrug",
            "carry", "walk", "bent-over", "bent over", "pendlay", "t-bar", "landmine",
        )
    )
    supine_or_supported = any(
        k in name_l
        for k in (
            "bench press", "floor press", "glute bridge", "hip thrust",
            "preacher", "curl", "skull crusher", "skullcrusher", "pullover",
            "wrist", "lying",
        )
    )
    heavy_spinal_kw = any(
        k in name_l
        for k in ("back squat", "front squat", "zercher", "jefferson", "yoke", "atlas", "farmer", "keg")
    )
    plyo_axial = category == "plyometrics" and any(k in name_l for k in ("jump", "depth", "drop", "bound"))
    is_axial_loaded = (
        category == "olympic"
        or plyo_axial
        or (axial_eq and axial_kw and not supine_or_supported)
        or heavy_spinal_kw
    )
    if not is_axial_loaded:
        computed.append("no_axial_load")

    # 2. knee_safe
    knee_kw = any(
        k in name_l
        for k in (
            "squat", "lunge", "split squat", "step-up", "step up", "leg extension",
            "sissy", "pistol", "jump", "hop", "bound", "box jump", "burpee",
            "skater", "plyo", "sprint", "tuck jump", "wall sit", "hack squat",
            "leg press", "thruster", "clean", "snatch", "kneeling",
        )
    )
    kneeling_in_instr = ("kneel on" in instr_l or "on your knees" in instr_l) and category != "stretching"
    stretch_exception = category == "stretching" and not any(k in name_l for k in ("kneeling", "squat", "pistol"))
    if category not in ("plyometrics", "olympic") and not (knee_kw and not stretch_exception) and not kneeling_in_instr:
        computed.append("knee_safe")

    # 3. shoulder_safe
    shoulder_kw = any(
        k in name_l
        for k in (
            "overhead", "shoulder press", "military press", "arnold", "behind neck",
            "behind the neck", "upright row", "dip", "dips", "handstand", "snatch",
            "jerk", "thruster", "pull-up", "pull up", "pullup", "chin-up", "chin up",
            "muscle-up", "lateral raise", "front raise", "fly", "flye", "pec deck",
            "bench press", "incline press", "decline press", "chest press", "push-up",
            "push up", "pushup", "pullover", "clean and press", "kipping",
            "pike push", "battle rope", "skull crusher", "skullcrusher",
        )
    )
    shoulder_prim = (
        bool({"anterior_deltoid", "lateral_deltoid", "supraspinatus"} & prim_set)
        and category != "stretching"
        and "external rotation" not in name_l
        and "scapular" not in name_l
    )
    if category != "olympic" and not shoulder_kw and not shoulder_prim:
        computed.append("shoulder_safe")

    # 4. lower_back_safe
    lb_safe_exception = any(
        k in name_l
        for k in (
            "glute bridge", "hip thrust", "bird dog", "dead bug", "cat-cow",
            "cat cow", "child's pose", "wall sit", "chest-supported", "chest supported",
        )
    )
    lb_kw = any(
        k in name_l
        for k in (
            "deadlift", "rdl", "good morning", "back extension", "hyperextension",
            "superman", "bent-over", "bent over", "pendlay", "t-bar row", "barbell row",
            "squat", "clean", "snatch", "jerk", "kettlebell swing", "swing",
            "sit-up", "sit up", "leg raise", "v-up", "russian twist", "woodchop",
            "jefferson", "atlas", "zercher", "rack pull", "stiff-legged", "straight-leg",
        )
    )
    if lb_safe_exception or (category != "olympic" and "erector_spinae" not in prim_set and not lb_kw):
        computed.append("lower_back_safe")

    # 5. elbow_safe
    elbow_kw = any(
        k in name_l
        for k in (
            "skullcrusher", "skull crusher", "tricep extension", "triceps extension",
            "french press", "kickback", "dip", "dips", "pushdown", "preacher",
            "bicep curl", "biceps curl", "hammer curl", "concentration curl",
            "ez-bar curl", "barbell curl", "dumbbell curl", "cable curl",
            "chin-up", "chin up", "pull-up", "pull up", "pullup",
            "push-up", "push up", "pushup", "close-grip bench", "close grip bench",
            "wrist curl", "reverse curl", "tate press", "jm press",
        )
    )
    elbow_prim = (
        bool(
            {
                "triceps_brachii", "biceps_brachii", "brachialis",
                "brachioradialis", "forearm_flexors", "forearm_extensors",
            } & prim_set
        )
        and category != "stretching"
    )
    if not elbow_kw and not elbow_prim:
        computed.append("elbow_safe")

    # 6. ankle_safe
    ankle_kw = any(
        k in name_l
        for k in (
            "jump", "hop", "bound", "skip", "sprint", "high knees", "jumping jack",
            "burpee", "calf raise", "donkey calf", "standing calf", "seated calf",
            "tibialis", "agility", "ladder", "shuttle", "box jump", "plyo box",
            "skater", "plyo", "running", "jog", "jump rope", "skipping rope",
        )
    )
    ankle_prim = (
        bool({"gastrocnemius", "soleus", "tibialis_anterior"} & prim_set)
        and category != "stretching"
    )
    if category not in ("plyometrics", "olympic") and not ankle_kw and not ankle_prim:
        computed.append("ankle_safe")

    # 7. hamstring_safe
    ham_kw = any(
        k in name_l
        for k in (
            "romanian deadlift", "rdl", "stiff-legged", "stiff legged", "straight-leg",
            "good morning", "nordic", "hamstring curl", "leg curl", "glute-ham",
            "glute ham", "deadlift", "kettlebell swing", "sprint", "broad jump",
            "hamstring stretch",
        )
    )
    ham_prim = "hamstrings" in prim_set and category != "stretching"
    if not ham_kw and not ham_prim:
        computed.append("hamstring_safe")

    # Deduplicate preserving order: computed safety tags + semantic RepDB tags
    out: list[str] = []
    seen: set[str] = set()
    for t in computed + semantic_tags:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def compute_met(category: str, mechanic: str, equipment: str, name: str, raw_met: Any = None) -> float:
    if raw_met is not None:
        try:
            val = float(raw_met)
            if val > 0:
                return round(val, 2)
        except (TypeError, ValueError):
            pass

    name_l = name.lower()
    if category == "olympic":
        return 8.0
    if category == "plyometrics":
        return 7.0
    if category == "cardio":
        if any(k in name_l for k in ("sprint", "burpee", "rope", "hiit", "row", "bike")):
            return 10.0
        return 8.0
    if category == "stretching":
        if any(k in name_l for k in ("dynamic", "mobility", "circle", "swing", "inchworm")):
            return 3.5
        return 2.5
    if mechanic == "compound":
        if equipment in {"barbell", "kettlebell", "trap_bar", "sled"} or any(
            k in name_l for k in ("squat", "deadlift", "lunge", "clean", "snatch", "thruster")
        ):
            return 6.0
        return 5.0
    return 3.5


def resolve_glb_link(ex_id: str, name: str, category: str) -> tuple[str | None, str | None, str | None]:
    """Return (glb_file, glb_id, glb_match_type)."""
    if ex_id in EXACT_GLB_BY_ID:
        glb_id = EXACT_GLB_BY_ID[ex_id]
        return f"/models_glb/pack/models/{glb_id}.glb", glb_id, "exact"

    if category == "stretching":
        return None, None, None

    name_l = name.lower()
    for pattern, glb_id in VARIANT_GLB_RULES:
        if re.search(pattern, name_l):
            return f"/models_glb/pack/models/{glb_id}.glb", glb_id, "variant"

    return None, None, None


def _extract_repdb_images(ex: dict[str, Any]) -> list[str]:
    imgs_obj = ex.get("images") or {}
    flat = imgs_obj.get("flat") if isinstance(imgs_obj, dict) else {}
    paths: list[str] = []
    if isinstance(flat, dict):
        for key in ("start", "peak", "main"):
            rel = flat.get(key)
            if rel:
                rel_clean = str(rel).lstrip("/")
                paths.append(f"data/raw/repdb-exercise-dataset/{rel_clean}")
    return paths


def _extract_free_images(ex: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for rel in ex.get("images") or []:
        rel_clean = str(rel).lstrip("/")
        paths.append(f"data/raw/free-exercise-db/exercises/{rel_clean}")
    return paths


def build_exercises_master() -> list[dict[str, Any]]:
    """Harmonize RepDB (708) and free-exercise-db (778 deduplicated) = 1,486 canonical exercises."""
    master: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    repdb_path = RAW / "repdb-exercise-dataset" / "exercises.json"
    if repdb_path.exists():
        repdb_raw = json.loads(repdb_path.read_text(encoding="utf-8"))
        repdb = repdb_raw.get("exercises", list(repdb_raw.values())) if isinstance(repdb_raw, dict) else repdb_raw
        for ex in repdb:
            if not isinstance(ex, dict):
                continue
            name = (ex.get("name_en") or "").strip()
            if not name or name.lower() in seen_names:
                continue
            seen_names.add(name.lower())

            ex_id = f"repdb_{ex.get('id')}"
            raw_prim = list(ex.get("primary_muscles") or [])
            raw_sec = list(ex.get("secondary_muscles") or [])
            prim = canonicalize_muscle_list(raw_prim, name)
            sec = canonicalize_muscle_list(raw_sec, name)
            sec = [m for m in sec if m not in prim]

            category = normalize_category(ex.get("category"))
            equipment_raw = ex.get("equipment") or ("bodyweight" if ex.get("is_bodyweight") else "other")
            equipment = normalize_equipment(equipment_raw)
            force = normalize_force(ex.get("force_type"), name, category)
            mechanic = normalize_mechanic(ex.get("mechanic"), category, prim, sec)
            level = normalize_level(ex.get("difficulty"))
            instructions = [str(s).strip() for s in (ex.get("instructions_en") or []) if str(s).strip()]
            description_en = str(ex.get("description_en") or "").strip()
            tips_en = [str(s).strip() for s in (ex.get("tips_en") or []) if str(s).strip()]

            tags = compute_safety_tags(name, instructions, category, equipment, prim, ex.get("tags") or [])
            met = compute_met(category, mechanic, equipment, name, ex.get("met"))
            glb_file, glb_id, glb_match_type = resolve_glb_link(ex_id, name, category)
            images = _extract_repdb_images(ex)

            master.append({
                "id": ex_id,
                "name": name,
                "name_ar": translate_exercise_name_ar(name, category, equipment, prim),
                "source": "repdb",
                "category": category,
                "force": force,
                "mechanic": mechanic,
                "level": level,
                "equipment": equipment,
                "equipment_raw": str(equipment_raw),
                "primaryMuscles": prim,
                "secondaryMuscles": sec,
                "raw_primaryMuscles": raw_prim,
                "raw_secondaryMuscles": raw_sec,
                "primaryMuscles_ar": [MUSCLE_AR[m] for m in prim],
                "secondaryMuscles_ar": [MUSCLE_AR[m] for m in sec],
                "bodymap_regions": muscles_to_bodymap_regions(prim, sec),
                "goals": list(ex.get("goals") or ["strength"]),
                "tags": tags,
                "met": met,
                "description_en": description_en,
                "tips_en": tips_en,
                "instructions": instructions,
                "images": images,
                "glb_file": glb_file,
                "glb_id": glb_id,
                "glb_match_type": glb_match_type,
                "is_bodyweight": bool(ex.get("is_bodyweight", equipment == "bodyweight")),
                "is_unilateral": bool(ex.get("is_unilateral", False)),
            })

    free_path = RAW / "free-exercise-db" / "dist" / "exercises.json"
    if free_path.exists():
        free_db = json.loads(free_path.read_text(encoding="utf-8"))
        for ex in free_db:
            name = (ex.get("name") or "").strip()
            if not name or name.lower() in seen_names:
                continue
            seen_names.add(name.lower())

            ex_id = f"free_{ex.get('id')}"
            raw_prim = list(ex.get("primaryMuscles") or [])
            raw_sec = list(ex.get("secondaryMuscles") or [])
            prim = canonicalize_muscle_list(raw_prim, name)
            sec = canonicalize_muscle_list(raw_sec, name)
            sec = [m for m in sec if m not in prim]

            raw_cat = str(ex.get("category") or "strength").strip().lower()
            category = normalize_category(raw_cat)
            equipment_raw = ex.get("equipment") or "body only"
            equipment = normalize_equipment(equipment_raw)
            force = normalize_force(ex.get("force"), name, category)
            mechanic = normalize_mechanic(ex.get("mechanic"), category, prim, sec)
            level = normalize_level(ex.get("level"))
            instructions = [str(s).strip() for s in (ex.get("instructions") or []) if str(s).strip()]
            description_en = " ".join(instructions[:2]) if instructions else ""
            tips_en = [s for s in instructions if "tip:" in s.lower()]

            goals = [category]
            if raw_cat in ("powerlifting", "strongman") and raw_cat not in goals:
                goals.append(raw_cat)

            tags = compute_safety_tags(name, instructions, category, equipment, prim, [])
            met = compute_met(category, mechanic, equipment, name, None)
            glb_file, glb_id, glb_match_type = resolve_glb_link(ex_id, name, category)
            images = _extract_free_images(ex)

            master.append({
                "id": ex_id,
                "name": name,
                "name_ar": translate_exercise_name_ar(name, category, equipment, prim),
                "source": "free-exercise-db",
                "category": category,
                "force": force,
                "mechanic": mechanic,
                "level": level,
                "equipment": equipment,
                "equipment_raw": str(equipment_raw),
                "primaryMuscles": prim,
                "secondaryMuscles": sec,
                "raw_primaryMuscles": raw_prim,
                "raw_secondaryMuscles": raw_sec,
                "primaryMuscles_ar": [MUSCLE_AR[m] for m in prim],
                "secondaryMuscles_ar": [MUSCLE_AR[m] for m in sec],
                "bodymap_regions": muscles_to_bodymap_regions(prim, sec),
                "goals": goals,
                "tags": tags,
                "met": met,
                "description_en": description_en,
                "tips_en": tips_en,
                "instructions": instructions,
                "images": images,
                "glb_file": glb_file,
                "glb_id": glb_id,
                "glb_match_type": glb_match_type,
                "is_bodyweight": equipment == "bodyweight",
                "is_unilateral": any(
                    k in name.lower() for k in ("single-arm", "single arm", "one-arm", "one arm", "single-leg", "single leg", "one-leg", "one leg", "unilateral")
                ),
            })

    # Verify all image paths exist on disk and all 24 GLBs are linked
    missing_imgs = []
    for ex in master:
        for rel in ex["images"]:
            if not (ROOT / rel).exists():
                missing_imgs.append((ex["id"], rel))
        assert set(ex["primaryMuscles"]).issubset(CANONICAL_MUSCLE_SET), f"Bad primary muscles in {ex['id']}"
        assert set(ex["secondaryMuscles"]).issubset(CANONICAL_MUSCLE_SET), f"Bad secondary muscles in {ex['id']}"
        assert ex["name_ar"], f"Empty name_ar for {ex['id']}"
    if missing_imgs:
        raise FileNotFoundError(f"Missing exercise image files on disk (first 5): {missing_imgs[:5]}")

    if GLB_MODELS_DIR.exists():
        disk_glbs = {p.stem for p in GLB_MODELS_DIR.glob("*.glb")}
        linked_exact = {ex["glb_id"] for ex in master if ex.get("glb_match_type") == "exact"}
        missing_glbs = disk_glbs - linked_exact
        if missing_glbs:
            raise ValueError(f"Not all .glb files matched exactly: missing {sorted(missing_glbs)}")

    return master


def build_sport_benchmarks() -> dict[str, Any]:
    """Compute empirical percentiles across 8 sports + inverse-L2 demand priors for remaining 6 sports."""
    src = RAW / "kaggle_student_sports" / "student_sports_performance_Dataset.csv"
    df = pd.read_csv(src)

    sports_out: dict[str, Any] = {}
    empirical_sports = sorted(df["sport_category"].unique().tolist())

    for sport in empirical_sports:
        sub = df[df["sport_category"] == sport]
        metrics_dict: dict[str, Any] = {}
        for col, direction in BENCHMARK_METRICS.items():
            vals = sub[col].to_numpy(dtype=float)
            p10, p25, p50, p75, p90 = np.percentile(vals, [10, 25, 50, 75, 90])
            metrics_dict[col] = {
                "direction": direction,
                "p10": round(float(p10), 2),
                "p25": round(float(p25), 2),
                "p50": round(float(p50), 2),
                "p75": round(float(p75), 2),
                "p90": round(float(p90), 2),
                "mean": round(float(np.mean(vals)), 2),
                "std": round(float(np.std(vals, ddof=1)), 2),
            }
        sports_out[sport] = {
            "source": "empirical_dataset",
            "sample_count": int(len(sub)),
            "metrics": metrics_dict,
        }

    # Inverse-L2 demand mapping for unrepresented sports in SPORT_DEMANDS
    overlapping = [s for s in empirical_sports if s in SPORT_DEMANDS]
    demand_keys = list(next(iter(SPORT_DEMANDS.values()))["demands"].keys())

    for sport, info in SPORT_DEMANDS.items():
        if sport in sports_out:
            continue
        vec_target = np.array([info["demands"][k] for k in demand_keys], dtype=float)
        dists: list[tuple[float, str]] = []
        for cand in overlapping:
            vec_cand = np.array([SPORT_DEMANDS[cand]["demands"][k] for k in demand_keys], dtype=float)
            d = float(np.linalg.norm(vec_target - vec_cand))
            dists.append((max(d, 1e-6), cand))
        dists.sort(key=lambda x: x[0])
        top2 = dists[:2]
        inv = [1.0 / d for d, _ in top2]
        inv_sum = sum(inv)
        weights = {cand: round(w / inv_sum, 4) for w, (_, cand) in zip(inv, top2)}

        metrics_dict = {}
        for col, direction in BENCHMARK_METRICS.items():
            blended: dict[str, Any] = {"direction": direction}
            for stat in ("p10", "p25", "p50", "p75", "p90", "mean", "std"):
                val = sum(
                    weights[cand] * sports_out[cand]["metrics"][col][stat]
                    for cand in weights
                )
                blended[stat] = round(float(val), 2)
            metrics_dict[col] = blended

        sports_out[sport] = {
            "source": "mapped_prior",
            "sample_count": 0,
            "mapped_from": list(weights.keys()),
            "demand_weights": weights,
            "metrics": metrics_dict,
        }

    return {
        "version": "1.0.0",
        "source_dataset": "data/raw/kaggle_student_sports/student_sports_performance_Dataset.csv",
        "metrics_direction": BENCHMARK_METRICS,
        "sports": sports_out,
    }


def validate_egyptian_meals() -> list[dict[str, Any]]:
    """Validate curated Egyptian meals without overwriting them."""
    meals_path = PROCESSED / "egyptian_meals.json"
    if not meals_path.exists():
        raise FileNotFoundError(f"Missing curated {meals_path}")
    meals = json.loads(meals_path.read_text(encoding="utf-8"))
    if not isinstance(meals, list) or len(meals) < 30:
        raise ValueError(f"Expected >= 30 curated meals in {meals_path}, found {len(meals) if isinstance(meals, list) else type(meals)}")

    required_keys = {
        "id", "name_ar", "name_en", "timing", "calories", "protein_g",
        "carbs_g", "fats_g", "prep_ar", "prep_en", "ingredients_ar",
        "ingredients_en", "dietary_tags", "goal_tags", "budget_tier",
    }
    timings_seen: set[str] = set()
    ids_seen: set[str] = set()
    for meal in meals:
        missing = required_keys - set(meal.keys())
        if missing:
            raise ValueError(f"Meal {meal.get('id')} missing keys: {sorted(missing)}")
        if meal["id"] in ids_seen:
            raise ValueError(f"Duplicate meal id: {meal['id']}")
        ids_seen.add(meal["id"])
        timings_seen.add(meal["timing"])
        if meal["calories"] <= 0 or meal["protein_g"] < 0 or meal["carbs_g"] < 0 or meal["fats_g"] < 0:
            raise ValueError(f"Invalid macros in meal {meal['id']}")

    expected_timings = {"breakfast", "lunch", "pre_workout", "post_workout", "dinner", "snack"}
    if not expected_timings.issubset(timings_seen):
        raise ValueError(f"Missing meal timings: {expected_timings - timings_seen}")
    return meals


def validate_safety_guardrails() -> dict[str, Any]:
    """Validate structured safety guardrails JSON."""
    sg_path = KG / "safety_guardrails.json"
    if not sg_path.exists():
        raise FileNotFoundError(f"Missing {sg_path}")
    sg = json.loads(sg_path.read_text(encoding="utf-8"))
    for key in ("mirwald_phv_guardrails", "acwr_and_fatigue_guardrails", "contraindication_rules", "sport_injury_profiles", "chatbot_scope_rules"):
        if key not in sg:
            raise ValueError(f"safety_guardrails.json missing section '{key}'")
    for sport in SPORT_DEMANDS:
        if sport not in sg["sport_injury_profiles"]:
            raise ValueError(f"safety_guardrails.json missing sport '{sport}'")
    return sg


def clean_athlete_dataset() -> None:
    """Impute missing values in Longitudinal_Athlete_Sports_Performance_RL_Dataset.csv for legacy baseline table."""
    src = RAW / "kaggle_athlete_sports" / "Longitudinal_Athlete_Sports_Performance_RL_Dataset.csv"
    if not src.exists():
        return
    df = pd.read_csv(src)
    num_cols = df.select_dtypes(include="number").columns
    for col in num_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    df.to_csv(PROCESSED / "athlete_performance_clean.csv", index=False)


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    KG.mkdir(parents=True, exist_ok=True)

    exercises = build_exercises_master()
    (PROCESSED / "exercises_master.json").write_text(
        json.dumps(exercises, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (KG / "sport_demands.json").write_text(
        json.dumps(SPORT_DEMANDS, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    benchmarks = build_sport_benchmarks()
    (PROCESSED / "sport_benchmarks.json").write_text(
        json.dumps(benchmarks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    meals = validate_egyptian_meals()
    guardrails = validate_safety_guardrails()
    clean_athlete_dataset()

    exact_glbs = sum(1 for e in exercises if e.get("glb_match_type") == "exact")
    variant_glbs = sum(1 for e in exercises if e.get("glb_match_type") == "variant")
    print(
        f"Built {len(exercises)} exercises (exact GLBs: {exact_glbs}, variant GLBs: {variant_glbs}), "
        f"{len(SPORT_DEMANDS)} sports, {len(benchmarks['sports'])} sport benchmarks, "
        f"validated {len(meals)} Egyptian meals & {len(guardrails['sport_injury_profiles'])} sport guardrails."
    )


if __name__ == "__main__":
    main()
