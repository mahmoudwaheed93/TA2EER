"""AI-to-3D muscle, 2D SVG bodymap, and MakeHuman GLB bone-anchor mapping."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from ml.data_pipeline.taxonomy_and_arabic import (
    BODYMAP_SVG_KEYS,
    CANONICAL_MUSCLE_SET,
    CANONICAL_TO_BODYMAP,
    FREE_TO_CANONICAL_BASE,
    MUSCLE_AR,
)

ROOT = Path(os.environ.get("TA2EER_ROOT", Path(__file__).resolve().parents[2]))

# Verified MakeHuman rig bone names present across all 24 shipped .glb models
CANONICAL_TO_BONE_ANCHORS: dict[str, tuple[str, ...]] = {
    "abductors": ("pelvis.L", "pelvis.R", "upperleg01.L", "upperleg01.R"),
    "adductors": ("pelvis.L", "pelvis.R", "upperleg01.L", "upperleg01.R"),
    "anterior_deltoid": ("shoulder01.L", "shoulder01.R", "upperarm01.L", "upperarm01.R"),
    "biceps_brachii": ("upperarm01.L", "upperarm01.R", "upperarm02.L", "upperarm02.R"),
    "brachialis": ("upperarm01.L", "upperarm01.R", "upperarm02.L", "upperarm02.R"),
    "brachioradialis": ("lowerarm01.L", "lowerarm01.R", "lowerarm02.L", "lowerarm02.R"),
    "erector_spinae": ("spine04", "spine05", "root"),
    "forearm_extensors": ("lowerarm01.L", "lowerarm01.R", "lowerarm02.L", "lowerarm02.R"),
    "forearm_flexors": ("lowerarm01.L", "lowerarm01.R", "lowerarm02.L", "lowerarm02.R"),
    "gastrocnemius": ("lowerleg01.L", "lowerleg01.R", "lowerleg02.L", "lowerleg02.R"),
    "gluteus_maximus": ("pelvis.L", "pelvis.R", "root"),
    "gluteus_medius": ("pelvis.L", "pelvis.R", "root"),
    "hamstrings": ("upperleg01.L", "upperleg01.R", "upperleg02.L", "upperleg02.R"),
    "hip_flexors": ("pelvis.L", "pelvis.R", "upperleg01.L", "upperleg01.R"),
    "infraspinatus_teres_minor": ("shoulder01.L", "shoulder01.R", "upperarm01.L", "upperarm01.R"),
    "lateral_deltoid": ("shoulder01.L", "shoulder01.R", "upperarm01.L", "upperarm01.R"),
    "latissimus_dorsi": ("spine01", "spine02", "spine03"),
    "neck": ("neck01", "neck02", "neck03"),
    "obliques": ("spine03", "spine04", "spine05"),
    "pectoralis_major": ("spine02", "breast.L", "breast.R", "clavicle.L", "clavicle.R"),
    "posterior_deltoid": ("shoulder01.L", "shoulder01.R", "upperarm01.L", "upperarm01.R"),
    "quadratus_lumborum": ("spine04", "spine05", "root"),
    "quadriceps": ("upperleg01.L", "upperleg01.R", "upperleg02.L", "upperleg02.R"),
    "rectus_abdominis": ("spine03", "spine04", "spine05"),
    "rhomboids": ("spine01", "spine02", "spine03"),
    "serratus_anterior": ("spine02", "breast.L", "breast.R", "clavicle.L", "clavicle.R"),
    "soleus": ("lowerleg01.L", "lowerleg01.R", "lowerleg02.L", "lowerleg02.R"),
    "supraspinatus": ("shoulder01.L", "shoulder01.R", "upperarm01.L", "upperarm01.R"),
    "tibialis_anterior": ("lowerleg01.L", "lowerleg01.R", "lowerleg02.L", "lowerleg02.R"),
    "transverse_abdominis": ("spine03", "spine04", "spine05"),
    "trapezius": ("clavicle.L", "clavicle.R", "spine01", "neck01"),
    "triceps_brachii": ("upperarm01.L", "upperarm01.R", "upperarm02.L", "upperarm02.R"),
}

PACK_MUSCLE_ALIASES: dict[str, str] = {
    **FREE_TO_CANONICAL_BASE,
    "abs": "rectus_abdominis",
    "core": "rectus_abdominis",
    "back": "latissimus_dorsi",
    "quads": "quadriceps",
    "lower back": "erector_spinae",
    "lower_back": "erector_spinae",
}


@lru_cache(maxsize=1)
def _load_exercise_indices() -> dict[str, Any]:
    master_path = ROOT / "data" / "processed" / "exercises_master.json"
    exercises = json.loads(master_path.read_text(encoding="utf-8"))

    by_id: dict[str, dict[str, Any]] = {}
    by_id_lower: dict[str, dict[str, Any]] = {}
    by_glb_id: dict[str, dict[str, Any]] = {}

    for ex in exercises:
        eid = ex["id"]
        by_id[eid] = ex
        by_id_lower[eid.lower()] = ex
        glb_id = ex.get("glb_id")
        if glb_id:
            glb_l = str(glb_id).lower()
            if ex.get("glb_match_type") == "exact" or glb_l not in by_glb_id:
                by_glb_id[glb_l] = ex

    pack_by_id: dict[str, dict[str, Any]] = {}
    pack_path = ROOT / "frontend_3d" / "models_glb" / "pack" / "exercises.json"
    if pack_path.exists():
        for item in json.loads(pack_path.read_text(encoding="utf-8")):
            pack_by_id[str(item["id"]).lower()] = item

    return {
        "by_id": by_id,
        "by_id_lower": by_id_lower,
        "by_glb_id": by_glb_id,
        "pack_by_id": pack_by_id,
    }


def _normalize_muscle_token(raw: str) -> str:
    tok = str(raw).strip().lower()
    if tok in CANONICAL_MUSCLE_SET:
        return tok
    tok_u = tok.replace(" ", "_").replace("-", "_")
    if tok_u in CANONICAL_MUSCLE_SET:
        return tok_u
    return PACK_MUSCLE_ALIASES.get(tok) or PACK_MUSCLE_ALIASES.get(tok_u) or tok_u


def map_muscles_to_3d(
    primary_muscles: list[str],
    secondary_muscles: list[str] | None = None,
) -> dict[str, Any]:
    """Return mesh highlights, 2D SVG bodymap regions/heat, and MakeHuman GLB bone anchors."""
    prim_clean: list[str] = []
    seen_prim: set[str] = set()
    for m in primary_muscles or []:
        cm = _normalize_muscle_token(m)
        if cm and cm not in seen_prim:
            seen_prim.add(cm)
            prim_clean.append(cm)

    sec_clean: list[str] = []
    seen_sec: set[str] = set()
    for m in secondary_muscles or []:
        cm = _normalize_muscle_token(m)
        if cm and cm not in seen_prim and cm not in seen_sec:
            seen_sec.add(cm)
            sec_clean.append(cm)

    highlights: list[dict[str, Any]] = []
    for m in prim_clean:
        highlights.append({
            "mesh_name": m,
            "hex_color": "#FF2A2A",
            "emissive_intensity": 0.85,
            "role": "primary",
        })
    for m in sec_clean:
        highlights.append({
            "mesh_name": m,
            "hex_color": "#FF8C00",
            "emissive_intensity": 0.45,
            "role": "secondary",
        })

    bodymap_regions: list[str] = []
    bodymap_heat: dict[str, str] = {}
    for role, muscle_list in (("primary", prim_clean), ("secondary", sec_clean)):
        for m in muscle_list:
            reg = CANONICAL_TO_BODYMAP.get(m)
            if reg and reg in BODYMAP_SVG_KEYS:
                if reg not in bodymap_heat:
                    bodymap_regions.append(reg)
                    bodymap_heat[reg] = role

    bone_map: dict[str, dict[str, Any]] = {}
    bone_order: list[str] = []
    for role, hex_color, intensity, muscle_list in (
        ("primary", "#FF2A2A", 0.85, prim_clean),
        ("secondary", "#FF8C00", 0.45, sec_clean),
    ):
        for m in muscle_list:
            for bone_name in CANONICAL_TO_BONE_ANCHORS.get(m, ()):
                if bone_name not in bone_map:
                    bone_order.append(bone_name)
                    bone_map[bone_name] = {
                        "bone_name": bone_name,
                        "node_name_threejs": bone_name.replace(".", ""),
                        "role": role,
                        "hex_color": hex_color,
                        "emissive_intensity": intensity,
                        "muscles": [m],
                    }
                else:
                    if m not in bone_map[bone_name]["muscles"]:
                        bone_map[bone_name]["muscles"].append(m)

    bone_anchors = [bone_map[b] for b in bone_order]

    return {
        "mesh_highlights": highlights,
        "bodymap_regions": bodymap_regions,
        "bodymap_heat": bodymap_heat,
        "bone_anchors": bone_anchors,
    }


def map_exercise_id_to_3d(exercise_id: str) -> dict[str, Any] | None:
    """Look up an exercise by canonical ID or unprefixed .glb ID and return its 3D anatomy payload."""
    key = str(exercise_id or "").strip()
    if not key:
        return None
    lookup_key = key[:-4] if key.lower().endswith(".glb") else key
    lookup_l = lookup_key.lower()

    indices = _load_exercise_indices()
    ex = (
        indices["by_id"].get(lookup_key)
        or indices["by_id_lower"].get(lookup_l)
        or indices["by_glb_id"].get(lookup_l)
    )

    if ex is not None:
        prim = list(ex.get("primaryMuscles") or [])
        sec = list(ex.get("secondaryMuscles") or [])
        return {
            "exercise_id": exercise_id,
            "canonical_id": ex["id"],
            "name": ex["name"],
            "name_ar": ex.get("name_ar"),
            "glb_file": ex.get("glb_file"),
            "glb_id": ex.get("glb_id"),
            "glb_match_type": ex.get("glb_match_type"),
            "primaryMuscles": prim,
            "secondaryMuscles": sec,
            "primaryMuscles_ar": ex.get("primaryMuscles_ar", [MUSCLE_AR.get(m, m) for m in prim]),
            "secondaryMuscles_ar": ex.get("secondaryMuscles_ar", [MUSCLE_AR.get(m, m) for m in sec]),
            **map_muscles_to_3d(prim, sec),
        }

    # Fallback to frontend_3d/models_glb/pack/exercises.json if present there
    pack_ex = indices["pack_by_id"].get(lookup_l)
    if pack_ex is not None:
        prim = [_normalize_muscle_token(m) for m in pack_ex.get("primary", [])]
        sec = [_normalize_muscle_token(m) for m in pack_ex.get("secondary", []) if _normalize_muscle_token(m) not in prim]
        glb_disk = ROOT / "frontend_3d" / "models_glb" / "pack" / "models" / f"{pack_ex['id']}.glb"
        return {
            "exercise_id": exercise_id,
            "canonical_id": pack_ex["id"],
            "name": pack_ex["name"],
            "name_ar": None,
            "glb_file": f"/models_glb/pack/models/{pack_ex['id']}.glb" if glb_disk.exists() else None,
            "glb_id": pack_ex["id"],
            "glb_match_type": "exact",
            "primaryMuscles": prim,
            "secondaryMuscles": sec,
            "primaryMuscles_ar": [MUSCLE_AR.get(m, m) for m in prim],
            "secondaryMuscles_ar": [MUSCLE_AR.get(m, m) for m in sec],
            **map_muscles_to_3d(prim, sec),
        }

    return None
