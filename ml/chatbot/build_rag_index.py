"""Reproducible offline RAG corpus builder and E5 embedding index generator for TA2EER."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from ml.chatbot.text_utils import tokenize_bilingual
from ml.data_pipeline.taxonomy_and_arabic import CATEGORY_AR, MUSCLE_AR

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384
SAFETY_TAGS_ALL = (
    "no_axial_load",
    "knee_safe",
    "shoulder_safe",
    "lower_back_safe",
    "elbow_safe",
    "ankle_safe",
    "hamstring_safe",
)

SAFETY_TAG_AR: dict[str, str] = {
    "no_axial_load": "بدون ضغط محوري على العمود الفقري",
    "knee_safe": "آمن للركبة",
    "shoulder_safe": "آمن للكتف",
    "lower_back_safe": "آمن لأسفل الظهر",
    "elbow_safe": "آمن للمرفق",
    "ankle_safe": "آمن للكاحل",
    "hamstring_safe": "آمن للعضلة الخلفية",
}

SAFETY_TAG_EN: dict[str, str] = {
    "no_axial_load": "no axial spinal load",
    "knee_safe": "knee-safe",
    "shoulder_safe": "shoulder-safe",
    "lower_back_safe": "lower-back-safe",
    "elbow_safe": "elbow-safe",
    "ankle_safe": "ankle-safe",
    "hamstring_safe": "hamstring-safe",
}

LEVEL_AR: dict[str, str] = {
    "beginner": "مبتدئ",
    "intermediate": "متوسط",
    "advanced": "متقدم",
}

EQUIPMENT_AR: dict[str, str] = {
    "bodyweight": "وزن الجسم",
    "body only": "وزن الجسم",
    "barbell": "البار",
    "dumbbell": "الدامبل",
    "dumbbells": "الدامبل",
    "kettlebell": "الكيتل بل",
    "kettlebells": "الكيتل بل",
    "cable": "الكابل",
    "machine": "الماكينة",
    "bands": "أحزمة المقاومة",
    "band": "حزام المقاومة",
    "medicine ball": "الكرة الطبية",
    "exercise ball": "كرة التوازن",
    "foam roll": "فوم رولر",
    "e-z curl bar": "بار متعرج",
    "ez bar": "بار متعرج",
    "other": "أدوات متنوعة",
    "none": "بدون أدوات",
}

TIMING_AR: dict[str, str] = {
    "breakfast": "فطار / إفطار",
    "lunch": "غداء",
    "pre_workout": "قبل التمرين",
    "post_workout": "بعد التمرين",
    "dinner": "عشاء",
    "snack": "سناك / وجبة خفيفة",
}

DIETARY_TAG_AR: dict[str, str] = {
    "high_protein": "غني بالبروتين",
    "high_carb": "غني بالكربوهيدرات",
    "vegetarian": "نباتي",
    "dairy_free": "خالي من الألبان",
    "budget_friendly": "اقتصادي",
    "ramadan_suhoor": "مناسب للسحور في رمضان",
    "ramadan_iftar": "مناسب للإفطار في رمضان",
    "omega3": "غني بأوميجا 3",
    "quick_prep": "سريع التحضير",
    "low_fat": "قليل الدهون",
    "electrolytes": "غني بالمعادن والإلكترولايت",
}

GOAL_AR: dict[str, str] = {
    "strength": "القوة العضلية",
    "hypertrophy": "التضخيم وبناء العضلات",
    "muscle_gain": "زيادة الكتلة العضلية",
    "power": "القدرة الانفجارية",
    "speed": "السرعة",
    "agility": "الرشاقة",
    "endurance": "التحمل",
    "mobility": "المرونة",
    "flexibility": "المرونة والإطالة",
    "rehabilitation": "التأهيل والوقاية",
    "prehab": "الوقاية من الإصابات",
    "core": "تقوية الجذع",
    "weight_loss": "فقدان الوزن",
    "fat_loss": "حرق الدهون",
    "performance": "الأداء الرياضي",
    "recovery": "الاستشفاء",
    "cardio": "اللياقة الهوائية",
}

DEMAND_AR: dict[str, str] = {
    "strength": "القوة العضلية",
    "power": "القدرة الانفجارية",
    "speed": "السرعة",
    "agility": "الرشاقة",
    "endurance": "التحمل",
    "mobility": "المرونة",
    "core": "ثبات الجذع",
}

METRIC_AR: dict[str, str] = {
    "running_time_sec": "زمن الجري بالثانية",
    "sprint_speed_kmh": "سرعة السبرينت (كم/س)",
    "jumping_ability_cm": "الوثب العمودي (سم)",
    "flexibility_cm": "المرونة (سم)",
    "muscular_strength_kg": "القوة العضلية (كجم)",
    "endurance_min": "التحمل (دقيقة)",
}

CONTRA_AR: dict[str, str] = {
    "axial_load": "الضغط المحوري على العمود الفقري",
    "knee": "إجهاد أو إصابة الركبة",
    "shoulder": "إجهاد أو إصابة الكتف",
    "lower_back": "إجهاد أو إصابة أسفل الظهر",
    "elbow": "إجهاد أو إصابة المرفق",
    "ankle": "إجهاد أو إصابة الكاحل",
    "hamstring": "إجهاد أو إصابة العضلة الخلفية",
}

SPORT_AR_FALLBACK: dict[str, str] = {
    "Cricket": "الكريكيت",
}


def get_root() -> Path:
    """Resolve project root honoring TA2EER_ROOT environment variable."""
    return Path(os.environ.get("TA2EER_ROOT", Path(__file__).resolve().parents[2]))


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _truncate_chars(text: str, limit: int) -> str:
    cleaned = _clean_text(text)
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned[:limit].rsplit(" ", 1)[0].strip()
    return (cut or cleaned[:limit].strip()) + "..."


def _make_doc(
    *,
    doc_id: str,
    source: str,
    item_id: str,
    doc_type: str,
    language: str,
    title_en: str,
    title_ar: str,
    section: str,
    passage_body: str,
    bm25_text: str,
    display_en: str,
    display_ar: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    passage_clean = _truncate_chars(passage_body, 1350)
    return {
        "doc_id": doc_id,
        "source": source,
        "id": item_id,
        "doc_type": doc_type,
        "language": language,
        "title_en": title_en,
        "title_ar": title_ar,
        "section": section,
        "passage_text": f"passage: {passage_clean}",
        "bm25_text": bm25_text,
        "bm25_tokens": tokenize_bilingual(bm25_text),
        "display_en": _truncate_chars(display_en, 720),
        "display_ar": _truncate_chars(display_ar, 720),
        "metadata": metadata,
    }


def _ingest_exercises(root: Path) -> list[dict[str, Any]]:
    path = root / "data" / "processed" / "exercises_master.json"
    exercises = json.loads(path.read_text(encoding="utf-8"))
    docs: list[dict[str, Any]] = []

    for ex in exercises:
        eid = ex["id"]
        name = ex["name"]
        name_ar = ex["name_ar"]
        category = ex.get("category", "strength")
        cat_ar = CATEGORY_AR.get(category, category)
        equipment = ex.get("equipment", "bodyweight")
        eq_ar = EQUIPMENT_AR.get(equipment.lower(), equipment)
        level = ex.get("level", "intermediate")
        lvl_ar = LEVEL_AR.get(level, level)

        prim = ex.get("primaryMuscles") or []
        prim_ar = ex.get("primaryMuscles_ar") or [MUSCLE_AR.get(m, m) for m in prim]
        sec = ex.get("secondaryMuscles") or []
        sec_ar = ex.get("secondaryMuscles_ar") or [MUSCLE_AR.get(m, m) for m in sec]
        goals = ex.get("goals") or []
        goals_ar = [GOAL_AR.get(g, g) for g in goals]
        tags = ex.get("tags") or []
        tag_set = set(tags)

        present_safety = [t for t in SAFETY_TAGS_ALL if t in tag_set]
        missing_safety = [t for t in SAFETY_TAGS_ALL if t not in tag_set]
        avoid_regions_en = [t.replace("_safe", "").replace("no_axial_load", "axial_load") for t in missing_safety]
        avoid_regions_ar = [CONTRA_AR.get(r, r) for r in avoid_regions_en]

        safety_en_str = ", ".join(SAFETY_TAG_EN[t] for t in present_safety) or "general supervision required"
        avoid_en_str = ", ".join(avoid_regions_en) if avoid_regions_en else "none"
        safety_ar_str = "، ".join(SAFETY_TAG_AR[t] for t in present_safety) or "يتطلب إشرافاً فنياً"
        avoid_ar_str = "، ".join(avoid_regions_ar) if avoid_regions_ar else "لا يوجد"

        desc_en = _truncate_chars(ex.get("description_en") or "", 420)
        steps_en = _truncate_chars(" ".join(ex.get("instructions") or []), 360)
        tips_en = _truncate_chars(" ".join(ex.get("tips_en") or []), 200)
        has_3d = bool(ex.get("glb_file"))

        prim_en_str = ", ".join(prim) if prim else "full-body relaxation"
        prim_ar_str = "، ".join(prim_ar) if prim_ar else "الاسترخاء العام"
        sec_en_str = ", ".join(sec) if sec else "minimal"
        sec_ar_str = "، ".join(sec_ar) if sec_ar else "بسيطة"

        passage_parts = [
            f"Exercise: {name} | التمرين: {name_ar}",
            f"Category: {category} ({cat_ar}) | Equipment: {equipment} ({eq_ar}) | Level: {level} ({lvl_ar})",
            f"Primary muscles: {prim_en_str} ({prim_ar_str})",
            f"Secondary muscles: {sec_en_str} ({sec_ar_str})",
            f"Goals: {', '.join(goals)} ({', '.join(goals_ar)})",
            f"Safety tags: {safety_en_str} | avoid_for: {avoid_en_str}",
            f"3D model: {'yes' if has_3d else 'no'}",
        ]
        if desc_en:
            passage_parts.append(f"Description: {desc_en}")
        if steps_en:
            passage_parts.append(f"Steps: {steps_en}")
        if tips_en:
            passage_parts.append(f"Tips: {tips_en}")

        display_en = (
            f"{name} is a {level} {category} exercise performed with {equipment}. "
            f"It targets {prim_en_str} as primary muscles (secondary: {sec_en_str}) "
            f"for {', '.join(goals) or category}. "
            f"Safety profile: {safety_en_str}; caution or avoid for: {avoid_en_str}. "
            f"{desc_en or steps_en}"
        )
        display_ar = (
            f"تمرين {name_ar} هو تمرين {cat_ar} بمستوى {lvl_ar} باستخدام {eq_ar}. "
            f"العضلات الأساسية المستهدفة: {prim_ar_str}، والعضلات المساعدة: {sec_ar_str}. "
            f"الأهداف التدريبية: {'، '.join(goals_ar) or cat_ar}. "
            f"معايير الأمان: {safety_ar_str}. يُنصح بتجنبه أو الحذر منه في حالات: {avoid_ar_str}."
        )
        bm25_text = " ".join([
            eid, name, name_ar, category, cat_ar, equipment, eq_ar, level, lvl_ar,
            " ".join(prim), " ".join(prim_ar), " ".join(sec), " ".join(sec_ar),
            " ".join(goals), " ".join(goals_ar), " ".join(tags),
            desc_en, steps_en, tips_en,
        ])

        docs.append(_make_doc(
            doc_id=f"exercises_master.json::{eid}",
            source="exercises_master.json",
            item_id=eid,
            doc_type="exercise",
            language="bilingual",
            title_en=name,
            title_ar=name_ar,
            section=f"{category} | {equipment} | {level}",
            passage_body=" | ".join(passage_parts),
            bm25_text=bm25_text,
            display_en=display_en,
            display_ar=display_ar,
            metadata={
                "category": category,
                "equipment": equipment,
                "level": level,
                "primaryMuscles": prim,
                "primaryMuscles_ar": prim_ar,
                "secondaryMuscles": sec,
                "secondaryMuscles_ar": sec_ar,
                "goals": goals,
                "tags": tags,
                "glb_file": ex.get("glb_file"),
                "met": ex.get("met"),
                "is_bodyweight": bool(ex.get("is_bodyweight", False)),
                "is_unilateral": bool(ex.get("is_unilateral", False)),
                "bodymap_regions": ex.get("bodymap_regions") or [],
                "description_en": desc_en,
                "instructions": ex.get("instructions") or [],
                "tips_en": ex.get("tips_en") or [],
            },
        ))
    return docs


def _ingest_meals(root: Path) -> list[dict[str, Any]]:
    path = root / "data" / "processed" / "egyptian_meals.json"
    meals = json.loads(path.read_text(encoding="utf-8"))
    docs: list[dict[str, Any]] = []

    for meal in meals:
        mid = meal["id"]
        name_en = meal["name_en"]
        name_ar = meal["name_ar"]
        timing = meal["timing"]
        timing_ar = TIMING_AR.get(timing, timing)
        cal = meal["calories"]
        prot = meal["protein_g"]
        carb = meal["carbs_g"]
        fat = meal["fats_g"]
        budget = meal.get("budget_tier", "low")
        budget_ar = "اقتصادي" if budget == "low" else "متوسط التكلفة"
        dtags = meal.get("dietary_tags") or []
        dtags_ar = [DIETARY_TAG_AR.get(t, t) for t in dtags]
        gtags = meal.get("goal_tags") or []
        gtags_ar = [GOAL_AR.get(g, g) for g in gtags]
        ing_en = meal.get("ingredients_en") or []
        ing_ar = meal.get("ingredients_ar") or []
        prep_en = _clean_text(meal.get("prep_en") or "")
        prep_ar = _clean_text(meal.get("prep_ar") or "")

        passage_body = (
            f"Egyptian Sports Meal ({timing} / {timing_ar}): {name_en} | {name_ar} | "
            f"Calories: {cal} kcal, Protein: {prot}g, Carbs: {carb}g, Fats: {fat}g | "
            f"Budget: {budget} | Goals: {', '.join(gtags)} | Dietary: {', '.join(dtags)} | "
            f"Ingredients: {', '.join(ing_en)} ({'، '.join(ing_ar)}) | "
            f"Prep: {prep_en} | التحضير: {prep_ar}"
        )
        display_en = (
            f"Egyptian {timing.replace('_', ' ')} sports meal: {name_en}. "
            f"Nutrition: {cal} kcal, {prot}g protein, {carb}g carbs, {fat}g fats. "
            f"Budget: {budget}. Suitable for goals: {', '.join(gtags)}. "
            f"Dietary tags: {', '.join(dtags)}. Ingredients: {', '.join(ing_en)}. "
            f"Preparation: {prep_en}"
        )
        display_ar = (
            f"وجبة رياضية مصرية ({timing_ar}): {name_ar}. "
            f"القيمة الغذائية: {cal} سعرة حرارية، {prot} جم بروتين، {carb} جم كربوهيدرات، {fat} جم دهون. "
            f"التكلفة: {budget_ar}. الخصائص: {'، '.join(dtags_ar)}. "
            f"الأهداف المناسبة: {'، '.join(gtags_ar)}. "
            f"المكونات: {'، '.join(ing_ar)}. طريقة التحضير: {prep_ar}"
        )
        bm25_text = " ".join([
            mid, name_en, name_ar, timing, timing_ar, budget, budget_ar,
            " ".join(dtags), " ".join(dtags_ar), " ".join(gtags), " ".join(gtags_ar),
            " ".join(ing_en), " ".join(ing_ar), prep_en, prep_ar,
        ])

        docs.append(_make_doc(
            doc_id=f"egyptian_meals.json::{mid}",
            source="egyptian_meals.json",
            item_id=mid,
            doc_type="meal",
            language="bilingual",
            title_en=name_en,
            title_ar=name_ar,
            section=f"{timing} | {budget}",
            passage_body=passage_body,
            bm25_text=bm25_text,
            display_en=display_en,
            display_ar=display_ar,
            metadata={
                "timing": timing,
                "timing_ar": timing_ar,
                "calories": cal,
                "protein_g": prot,
                "carbs_g": carb,
                "fats_g": fat,
                "budget_tier": budget,
                "dietary_tags": dtags,
                "goal_tags": gtags,
                "ingredients_en": ing_en,
                "ingredients_ar": ing_ar,
                "prep_en": prep_en,
                "prep_ar": prep_ar,
            },
        ))
    return docs


def _ingest_sports(root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    path = root / "data" / "knowledge_graph" / "sport_demands.json"
    sports = json.loads(path.read_text(encoding="utf-8"))
    docs: list[dict[str, Any]] = []
    sport_ar_map: dict[str, str] = {}

    for sport_name, info in sports.items():
        ar_name = info["ar_name"]
        sport_ar_map[sport_name] = ar_name
        demands = info["demands"]
        pm = info["priority_muscles"]
        pm_ar = [MUSCLE_AR.get(m, m) for m in pm]

        demands_en = ", ".join(f"{k}: {v}" for k, v in demands.items())
        demands_ar = "، ".join(f"{DEMAND_AR.get(k, k)}: {v}" for k, v in demands.items())

        passage_body = (
            f"Sport Needs Profile: {sport_name} | الرياضة: {ar_name} | "
            f"Demands: {demands_en} ({demands_ar}) | "
            f"Priority muscles: {', '.join(pm)} ({'، '.join(pm_ar)})"
        )
        display_en = (
            f"Sport physical needs profile for {sport_name}. "
            f"Physical demand weights (0 to 1): {demands_en}. "
            f"Priority training muscles: {', '.join(pm)}."
        )
        display_ar = (
            f"ملف المتطلبات البدنية لرياضة {ar_name} ({sport_name}). "
            f"توزيع الأولويات البدنية: {demands_ar}. "
            f"العضلات الأساسية ذات الأولوية في التمرين: {'، '.join(pm_ar)}."
        )
        bm25_text = " ".join([
            sport_name, ar_name, demands_en, demands_ar,
            " ".join(pm), " ".join(pm_ar),
        ])

        docs.append(_make_doc(
            doc_id=f"sport_demands.json::{sport_name}",
            source="sport_demands.json",
            item_id=sport_name,
            doc_type="sport",
            language="bilingual",
            title_en=sport_name,
            title_ar=ar_name,
            section="sport_demands",
            passage_body=passage_body,
            bm25_text=bm25_text,
            display_en=display_en,
            display_ar=display_ar,
            metadata={
                "ar_name": ar_name,
                "demands": demands,
                "priority_muscles": pm,
                "priority_muscles_ar": pm_ar,
            },
        ))
    return docs, sport_ar_map


def _ingest_guardrails(root: Path, sport_ar_map: dict[str, str]) -> list[dict[str, Any]]:
    path = root / "data" / "knowledge_graph" / "safety_guardrails.json"
    sg = json.loads(path.read_text(encoding="utf-8"))
    docs: list[dict[str, Any]] = []

    # 1. Mirwald PHV Guardrails (3)
    for stage, info in sg["mirwald_phv_guardrails"].items():
        item_id = f"phv_{stage}"
        blocked_cat = ", ".join(info.get("blocked_categories") or []) or "none"
        req_tags = ", ".join(info.get("required_exercise_tags") or []) or "none"
        passage_body = (
            f"Mirwald PHV Stage {stage} | Rule: {info['offset_rule']} | "
            f"Max RPE: {info['max_rpe_cap']} | Max 1RM%: {info['max_1rm_pct']}% | "
            f"Axial load restricted: {info['axial_load_restricted']} | "
            f"Allowed levels: {', '.join(info['allowed_levels'])} | "
            f"Blocked categories: {blocked_cat} | Required tags: {req_tags} | "
            f"{info['en_guidance']} | {info['ar_guidance']}"
        )
        display_en = (
            f"Mirwald Peak Height Velocity (PHV) guardrail for {stage} ({info['offset_rule']}). "
            f"Maximum RPE cap is {info['max_rpe_cap']}, max 1RM is {info['max_1rm_pct']}%, "
            f"axial spinal loading restricted: {info['axial_load_restricted']}. "
            f"Guidance: {info['en_guidance']}"
        )
        display_ar = (
            f"إرشادات الأمان لمرحلة النمو الحركي {stage}. "
            f"الحد الأقصى للشدة RPE هو {info['max_rpe_cap']}، وأقصى نسبة من الوزن الأقصى {info['max_1rm_pct']}%. "
            f"{info['ar_guidance']}"
        )
        bm25_text = f"{item_id} {stage} PHV Mirwald {info['en_guidance']} {info['ar_guidance']} rpe {info['max_rpe_cap']}"
        docs.append(_make_doc(
            doc_id=f"safety_guardrails.json::{item_id}",
            source="safety_guardrails.json",
            item_id=item_id,
            doc_type="guardrail",
            language="bilingual",
            title_en=f"Mirwald PHV Guardrail: {stage}",
            title_ar=f"قواعد أمان مرحلة النمو {stage}",
            section="mirwald_phv_guardrails",
            passage_body=passage_body,
            bm25_text=bm25_text,
            display_en=display_en,
            display_ar=display_ar,
            metadata=dict(info, stage=stage),
        ))

    # 2. ACWR & Fatigue Guardrails (1)
    acwr = sg["acwr_and_fatigue_guardrails"]
    passage_body = (
        f"ACWR & Fatigue Load Guardrails | ACWR danger > {acwr['acwr_danger_threshold']}, "
        f"caution > {acwr['acwr_caution_threshold']}, underload < {acwr['acwr_underload_threshold']} | "
        f"Readiness deload < {acwr['readiness_deload_threshold']}, progress >= {acwr['readiness_progress_threshold']} | "
        f"Deload delta: {acwr['deload_load_delta_pct']}% | Blocked in danger: {', '.join(acwr['danger_blocked_categories'])} | "
        f"{acwr['en_note']} | {acwr['ar_note']}"
    )
    display_en = (
        f"ACWR (Acute:Chronic Workload Ratio) and Readiness fatigue guardrails. "
        f"Danger threshold ACWR > {acwr['acwr_danger_threshold']}, caution > {acwr['acwr_caution_threshold']}. "
        f"Readiness deload threshold < {acwr['readiness_deload_threshold']}. {acwr['en_note']}"
    )
    display_ar = (
        f"قواعد مراقبة الحمل التدريبي ACWR والجاهزية والاستشفاء. "
        f"عتبة الخطر ACWR أكبر من {acwr['acwr_danger_threshold']} أو جاهزية أقل من {acwr['readiness_deload_threshold']}. "
        f"{acwr['ar_note']}"
    )
    bm25_text = f"acwr_fatigue ACWR readiness deload fatigue load {acwr['en_note']} {acwr['ar_note']}"
    docs.append(_make_doc(
        doc_id="safety_guardrails.json::acwr_fatigue",
        source="safety_guardrails.json",
        item_id="acwr_fatigue",
        doc_type="guardrail",
        language="bilingual",
        title_en="ACWR & Fatigue Guardrails",
        title_ar="قواعد الحمل التدريبي ACWR والإجهاد",
        section="acwr_and_fatigue_guardrails",
        passage_body=passage_body,
        bm25_text=bm25_text,
        display_en=display_en,
        display_ar=display_ar,
        metadata=dict(acwr),
    ))

    # 3. Contraindication Rules (7)
    for key, info in sg["contraindication_rules"].items():
        item_id = f"contra_{key}"
        key_ar = CONTRA_AR.get(key, key)
        prehab_ar = [MUSCLE_AR.get(m, m) for m in info["prehab_muscles"]]
        caution_ar = [MUSCLE_AR.get(m, m) for m in info["caution_muscles"]]
        passage_body = (
            f"Injury Contraindication Rule: {key} ({key_ar}) | Required safety tag: {info['required_safety_tag']} | "
            f"Aliases: {', '.join(info['aliases'])} | Blocked keywords: {', '.join(info['blocked_keywords'][:12])} | "
            f"Prehab muscles: {', '.join(info['prehab_muscles'])} ({'، '.join(prehab_ar)}) | "
            f"{info['en_note']} | {info['ar_note']}"
        )
        display_en = (
            f"Safety contraindication and prehab guardrail for {key} ({', '.join(info['aliases'])}). "
            f"Requires {info['required_safety_tag']} exercises. "
            f"Prehab target muscles: {', '.join(info['prehab_muscles'])}. {info['en_note']}"
        )
        display_ar = (
            f"قواعد الأمان والوقاية والتأهيل لحالة {key_ar}. "
            f"عضلات التأهيل والوقاية المقترحة: {'، '.join(prehab_ar)}. "
            f"العضلات التي تتطلب حذر: {'، '.join(caution_ar)}. {info['ar_note']}"
        )
        bm25_text = " ".join([
            item_id, key, key_ar, info["required_safety_tag"],
            " ".join(info["aliases"]), " ".join(info["blocked_keywords"][:12]),
            " ".join(info["prehab_muscles"]), " ".join(prehab_ar),
            info["en_note"], info["ar_note"],
        ])
        docs.append(_make_doc(
            doc_id=f"safety_guardrails.json::{item_id}",
            source="safety_guardrails.json",
            item_id=item_id,
            doc_type="guardrail",
            language="bilingual",
            title_en=f"Contraindication Guardrail: {key}",
            title_ar=f"إرشادات السلامة: {key_ar}",
            section="contraindication_rules",
            passage_body=passage_body,
            bm25_text=bm25_text,
            display_en=display_en,
            display_ar=display_ar,
            metadata=dict(info, contraindication_key=key),
        ))

    # 4. Sport Injury Profiles (13)
    for sport, info in sg["sport_injury_profiles"].items():
        item_id = f"sport_injury_{sport}"
        ar_sport = sport_ar_map.get(sport, sport)
        risks = info["primary_injury_risks"]
        risks_ar = [CONTRA_AR.get(r, r) for r in risks]
        prehab = info["prehab_priority_muscles"]
        prehab_ar = [MUSCLE_AR.get(m, m) for m in prehab]
        passage_body = (
            f"Sport Injury & Prehab Profile: {sport} ({ar_sport}) | "
            f"Primary injury risks: {', '.join(risks)} ({'، '.join(risks_ar)}) | "
            f"Prehab priority muscles: {', '.join(prehab)} ({'، '.join(prehab_ar)}) | "
            f"Beginner restrictions: avoid olympic & advanced exercises."
        )
        display_en = (
            f"Injury prevention and prehab profile for {sport}. "
            f"Primary injury risks: {', '.join(risks)}. "
            f"Prehab priority muscles: {', '.join(prehab)}."
        )
        display_ar = (
            f"ملف الوقاية من الإصابات لرياضة {ar_sport} ({sport}). "
            f"الإصابات الشائعة المستهدف الوقاية منها: {'، '.join(risks_ar)}. "
            f"عضلات التأهيل والوقاية ذات الأولوية: {'، '.join(prehab_ar)}."
        )
        bm25_text = " ".join([
            item_id, sport, ar_sport, " ".join(risks), " ".join(risks_ar),
            " ".join(prehab), " ".join(prehab_ar), "prehab injury prevention وقاية إصابات",
        ])
        docs.append(_make_doc(
            doc_id=f"safety_guardrails.json::{item_id}",
            source="safety_guardrails.json",
            item_id=item_id,
            doc_type="guardrail",
            language="bilingual",
            title_en=f"Injury Profile: {sport}",
            title_ar=f"ملف الوقاية من الإصابات: {ar_sport}",
            section="sport_injury_profiles",
            passage_body=passage_body,
            bm25_text=bm25_text,
            display_en=display_en,
            display_ar=display_ar,
            metadata=dict(info, sport=sport, ar_name=ar_sport),
        ))

    # 5. Chatbot Scope Rules (1)
    scope = sg["chatbot_scope_rules"]
    passage_body = (
        f"TA2EER Chatbot Scope Rules | Allowed domains: {', '.join(scope['allowed_domains'])} | "
        f"Refused topics: {', '.join(scope['refuse_topics'])} | "
        f"Medical escalation EN: {scope['medical_escalation_response_en']} | "
        f"AR: {scope['medical_escalation_response_ar']}"
    )
    display_en = (
        f"TA2EER AI Coach domain scope: supports {', '.join(scope['allowed_domains'])}. "
        f"Refuses out-of-domain topics and escalates acute medical symptoms to a sports physician."
    )
    display_ar = (
        "نطاق عمل مساعد TA2EER الرياضي: يجيب عن التدريب الرياضي وتقنية التمارين والتشريح ثلاثي الأبعاد "
        "والوقاية من الإصابات والتغذية الرياضية المصرية والاستشفاء، ويحيل الأعراض الطبية الحادة إلى الطبيب المختص."
    )
    bm25_text = " ".join([
        "chatbot_scope_rules ta2eer scope allowed domains",
        " ".join(scope["allowed_domains"]),
        scope["medical_escalation_response_en"],
        scope["medical_escalation_response_ar"],
    ])
    docs.append(_make_doc(
        doc_id="safety_guardrails.json::chatbot_scope_rules",
        source="safety_guardrails.json",
        item_id="chatbot_scope_rules",
        doc_type="guardrail",
        language="bilingual",
        title_en="TA2EER Chatbot Scope & Medical Escalation Rules",
        title_ar="قواعد نطاق عمل المساعد الرياضي والتحويل الطبي",
        section="chatbot_scope_rules",
        passage_body=passage_body,
        bm25_text=bm25_text,
        display_en=display_en,
        display_ar=display_ar,
        metadata=dict(scope),
    ))

    return docs


def _ingest_benchmarks(root: Path, sport_ar_map: dict[str, str]) -> list[dict[str, Any]]:
    path = root / "data" / "processed" / "sport_benchmarks.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    docs: list[dict[str, Any]] = []

    for sport_name, sdata in data["sports"].items():
        ar_name = sport_ar_map.get(sport_name) or SPORT_AR_FALLBACK.get(sport_name, sport_name)
        src_type = sdata["source"]
        sample_count = sdata["sample_count"]
        metric_lines_en: list[str] = []
        metric_lines_ar: list[str] = []
        for m_name, stats in sdata["metrics"].items():
            m_ar = METRIC_AR.get(m_name, m_name)
            metric_lines_en.append(
                f"{m_name} ({stats['direction']}): p25={stats['p25']}, median p50={stats['p50']}, p75={stats['p75']}, p90={stats['p90']}, mean={stats['mean']}"
            )
            metric_lines_ar.append(
                f"{m_ar}: المتوسط {stats['p50']} (الربع الأدنى {stats['p25']}، الأعلى {stats['p75']}، الممتاز {stats['p90']})"
            )

        passage_body = (
            f"Sport Performance Benchmarks: {sport_name} ({ar_name}) | Source: {src_type} (n={sample_count}) | "
            + " | ".join(metric_lines_en)
        )
        display_en = (
            f"Performance percentile benchmarks for {sport_name} ({src_type}, n={sample_count}): "
            + "; ".join(metric_lines_en)
        )
        display_ar = (
            f"المعايير المئوية للأداء البدني في رياضة {ar_name} ({sport_name}): "
            + "؛ ".join(metric_lines_ar)
        )
        bm25_text = " ".join([
            f"benchmark_{sport_name}", sport_name, ar_name, "benchmarks percentiles معايير مئوية",
            " ".join(metric_lines_en), " ".join(metric_lines_ar),
        ])

        docs.append(_make_doc(
            doc_id=f"sport_benchmarks.json::benchmark_{sport_name}",
            source="sport_benchmarks.json",
            item_id=f"benchmark_{sport_name}",
            doc_type="benchmark",
            language="bilingual",
            title_en=f"Performance Benchmarks: {sport_name}",
            title_ar=f"معايير الأداء الرياضي: {ar_name}",
            section=src_type,
            passage_body=passage_body,
            bm25_text=bm25_text,
            display_en=display_en,
            display_ar=display_ar,
            metadata={
                "sport": sport_name,
                "ar_name": ar_name,
                "benchmark_source": src_type,
                "sample_count": sample_count,
                "metrics": sdata["metrics"],
            },
        ))
    return docs


def _split_long_section(breadcrumb: str, body: str, max_chars: int = 1000, overlap: int = 150) -> list[str]:
    text = body.strip()
    if not text:
        return []
    header = f"[{breadcrumb}]\n"
    if len(header) + len(text) <= max_chars:
        return [header + text]

    budget = max(300, max_chars - len(header))
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for p in paragraphs:
        if len(p) <= budget:
            units.append(p)
        else:
            for line in p.splitlines():
                line_s = line.strip()
                if not line_s:
                    continue
                if len(line_s) <= budget:
                    units.append(line_s)
                else:
                    for start in range(0, len(line_s), max(200, budget - overlap)):
                        units.append(line_s[start:start + budget])

    chunks: list[str] = []
    current = ""
    for unit in units:
        sep = "\n\n" if current else ""
        if len(current) + len(sep) + len(unit) <= budget:
            current = current + sep + unit
        else:
            if current:
                chunks.append(header + current)
                tail = current[-overlap:].strip()
                if len(tail) + 2 + len(unit) <= budget:
                    current = (tail + "\n" + unit).strip()
                else:
                    current = unit
            else:
                chunks.append(header + unit[:budget])
                current = ""
    if current:
        chunks.append(header + current)
    return chunks


def _strip_markdown_noise(text: str) -> str:
    cleaned = re.sub(r"`([^`]+)`", r"\1", text)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[|#>*]+", " ", cleaned)
    return _clean_text(cleaned)


def _ingest_docs(root: Path) -> list[dict[str, Any]]:
    docs_dir = root / "docs"
    docs: list[dict[str, Any]] = []
    heading_re = re.compile(r"^(#{1,4})\s+(.+?)\s*$")

    for md_path in sorted(docs_dir.glob("*.md")):
        filename = md_path.name
        stem = md_path.stem
        is_ar_doc = "_AR" in stem or stem.endswith("AR")
        lang = "ar" if is_ar_doc else "en"
        lines = md_path.read_text(encoding="utf-8").splitlines()

        doc_title = stem
        h2 = ""
        h3 = ""
        h4 = ""
        sections: list[tuple[str, str]] = []
        buf: list[str] = []

        def _current_breadcrumb() -> str:
            parts = [doc_title]
            for h in (h2, h3, h4):
                if h:
                    parts.append(h)
            return " > ".join(parts)

        for line in lines:
            m = heading_re.match(line)
            if m:
                level = len(m.group(1))
                title = m.group(2).strip()
                body_str = "\n".join(buf).strip()
                if body_str and body_str != "---":
                    sections.append((_current_breadcrumb(), body_str))
                buf = []
                if level == 1:
                    doc_title = title
                    h2 = h3 = h4 = ""
                elif level == 2:
                    h2 = title
                    h3 = h4 = ""
                elif level == 3:
                    h3 = title
                    h4 = ""
                elif level == 4:
                    h4 = title
            else:
                buf.append(line)

        body_str = "\n".join(buf).strip()
        if body_str and body_str != "---":
            sections.append((_current_breadcrumb(), body_str))

        chunk_idx = 0
        for breadcrumb, sec_body in sections:
            for chunk in _split_long_section(breadcrumb, sec_body, max_chars=1000, overlap=150):
                chunk_idx += 1
                item_id = f"{stem}_c{chunk_idx:03d}"
                clean_prose = _strip_markdown_noise(chunk)
                if len(clean_prose) < 20:
                    continue
                if lang == "ar":
                    display_ar = clean_prose
                    display_en = f"TA2EER documentation section ({breadcrumb}): {clean_prose[:350]}"
                    title_ar = breadcrumb
                    title_en = f"{stem}: {breadcrumb.split('>')[-1].strip()}"
                else:
                    display_en = clean_prose
                    display_ar = f"وثيقة نظام TA2EER ({breadcrumb}): {clean_prose[:350]}"
                    title_en = breadcrumb
                    title_ar = f"توثيق TA2EER: {breadcrumb.split('>')[-1].strip()}"

                docs.append(_make_doc(
                    doc_id=f"{filename}::{item_id}",
                    source=filename,
                    item_id=item_id,
                    doc_type="doc",
                    language=lang,
                    title_en=title_en,
                    title_ar=title_ar,
                    section=breadcrumb,
                    passage_body=chunk,
                    bm25_text=f"{filename} {breadcrumb} {clean_prose}",
                    display_en=display_en,
                    display_ar=display_ar,
                    metadata={"breadcrumb": breadcrumb, "raw_excerpt": chunk[:700]},
                ))
    return docs


def _ingest_domain_guides() -> list[dict[str, Any]]:
    """Three grounded domain-reference cards bridging Egyptian dialect, RPE intensity, and 3D anatomy."""
    guides: list[dict[str, Any]] = []

    # 1. RPE & Training Intensity Guide
    rpe_en = (
        "How to calculate training intensity and RPE (Rate of Perceived Exertion, 1-10 scale) and %1RM in TA2EER: "
        "RPE 7 means ~3 reps in reserve (RIR 3), RPE 8 means ~2 RIR, RPE 9 means ~1 RIR, and RPE 10 is maximal effort. "
        "Safety caps by Mirwald PHV stage: Pre-PHV max RPE 7.0 (<=65% 1RM, >=8 reps, no axial spinal load), "
        "Circa-PHV max RPE 8.0 (<=75% 1RM, >=6 reps, no heavy axial load), Post-PHV up to RPE 10.0 (100% 1RM). "
        "Monitor ACWR (acute/chronic workload ratio): keep between 0.8 and 1.3; if ACWR > 1.5 or readiness < 45, deload -10%."
    )
    rpe_ar = (
        "كيف تحسب شدة التمرين باستخدام مقياس الجهد المدرك RPE (من 1 إلى 10) ونسبة 1RM في نظام TA2EER: "
        "شدة RPE 7 تعني أنك تستطيع أداء 3 عدّات إضافية قبل الفشل، وRPE 8 تعني عدّتين متبقيتين، وRPE 9 تعني عدّة واحدة. "
        "سقف الشدة الآمن حسب مرحلة النمو PHV: مرحلة Pre-PHV بحد أقصى RPE 7.0 و65% من الوزن الأقصى؛ "
        "مرحلة Circa-PHV بحد أقصى RPE 8.0 و75%؛ ومرحلة Post-PHV حتى RPE 10.0. "
        "كما يُنصح بمتابعة نسبة الحمل ACWR بين 0.8 و1.3 وتخفيف الحمل 10% إذا تجاوزت 1.5."
    )
    guides.append(_make_doc(
        doc_id="safety_guardrails.json::rpe_intensity_guide",
        source="safety_guardrails.json",
        item_id="rpe_intensity_guide",
        doc_type="guide",
        language="bilingual",
        title_en="Training Intensity & RPE / %1RM / ACWR Guide",
        title_ar="دليل حساب شدة التمرين (RPE و 1RM و ACWR)",
        section="rpe_intensity_guide",
        passage_body=f"{rpe_en} | {rpe_ar}",
        bm25_text=f"rpe_intensity_guide RPE 1RM ACWR intensity شدة التمرين حساب شدة معدل الجهد {rpe_en} {rpe_ar}",
        display_en=rpe_en,
        display_ar=rpe_ar,
        metadata={"guide_topic": "rpe_intensity"},
    ))

    # 2. TA2EER 3D Anatomy Guide
    anat_en = (
        "TA2EER 3D Anatomy & Muscle Mapping architecture: maps all 1,486 exercises across 32 canonical muscles, "
        "13 2D SVG bodymap regions (chest, abs, quads, biceps, forearms, shoulders, calves, traps, lats, lower back, glutes, hamstrings, triceps), "
        "MakeHuman rig bone anchors (e.g., spine02, upperleg01.L/R, shoulder01.L/R), and 24 interactive Three.js .glb 3D avatar models "
        "(exact + biomechanical variant links for 423 exercises). Endpoint: GET /api/v1/anatomy/map/{exercise_id} returns mesh_highlights, "
        "bodymap_regions, bone_anchors, and glb_file."
    )
    anat_ar = (
        "تشريح العضلات والمجسمات ثلاثية الأبعاد 3D في نظام TA2EER: يربط التمارين بـ 32 عضلة قياسية و13 منطقة تشريحية على خريطة الجسم SVG، "
        "مع نقاط ارتكاز العظام في هيكل MakeHuman و24 مجسماً تفاعلياً ثلاثي الأبعاد بصيغة .glb عبر Three.js "
        "تتيح تدوير المجسم 360 درجة وإبراز العضلات الأساسية والمساعدة بالألوان."
    )
    guides.append(_make_doc(
        doc_id="Full_Project_Documentation_EN.md::ta2eer_3d_anatomy_guide",
        source="Full_Project_Documentation_EN.md",
        item_id="ta2eer_3d_anatomy_guide",
        doc_type="guide",
        language="bilingual",
        title_en="TA2EER 3D Anatomy & Muscle Mapping Guide",
        title_ar="دليل التشريح والعضلات والمجسمات ثلاثية الأبعاد في TA2EER",
        section="ta2eer_3d_anatomy_guide",
        passage_body=f"{anat_en} | {anat_ar}",
        bm25_text=f"ta2eer_3d_anatomy_guide 3D anatomy muscle_mapper glb bodymap bone_anchors تشريح مجسم ثلاثي الأبعاد عضلات {anat_en} {anat_ar}",
        display_en=anat_en,
        display_ar=anat_ar,
        metadata={"guide_topic": "3d_anatomy"},
    ))

    # 3. Egyptian Everyday Dishes & Sports Nutrition Guide
    dishes_en = (
        "Egyptian Everyday Dishes & Sports Nutrition Pairing Guide (Koshari / كشري and staples): "
        "Traditional Koshari is a complex carbohydrate-dense dish (rice, pasta, lentils, chickpeas, tomato sauce) great for glycogen loading "
        "pre-workout or high-volume endurance days, but relatively moderate in complete protein and higher in calories if topped with heavy fried onions/oil. "
        "For muscle gain or weight loss, control oil/pasta portions and pair with lean protein from TA2EER Egyptian meals such as "
        "Grilled Chicken Breast (eg_meal_07), Egyptian Red Lentil Soup (eg_meal_11), or Spiced Chickpeas Hummus El-Sham (eg_meal_30)."
    )
    dishes_ar = (
        "دليل الأكلات المصرية الشائعة والتغذية الرياضية (مثل الكشري): "
        "الكشري وجبة غنية بالكربوهيدرات المعقدة (أرز ومكرونة وعدس وحمص) ومناسبة لتخزين الجليكوجين قبل التمرين أو في أيام الجهد العالي، "
        "لكنها متوسطة البروتين وقد تزيد سعراتها بسبب البصل المقلي والزيت. "
        "للتوازن الرياضي أو التنشيف، قلل الزيت والمكرونة وأضف مصدراً للبروتين الصافي مثل صدور الفراخ المشوية (eg_meal_07) "
        "أو شوربة العدس (eg_meal_11) أو حمص الشام (eg_meal_30) من قاعدة الوجبات المصرية."
    )
    guides.append(_make_doc(
        doc_id="egyptian_meals.json::egyptian_dishes_nutrition_guide",
        source="egyptian_meals.json",
        item_id="egyptian_dishes_nutrition_guide",
        doc_type="guide",
        language="bilingual",
        title_en="Egyptian Everyday Dishes & Koshari Sports Nutrition Guide",
        title_ar="دليل الأكلات المصرية والكشري في التغذية الرياضية",
        section="egyptian_dishes_nutrition_guide",
        passage_body=f"{dishes_en} | {dishes_ar}",
        bm25_text=f"egyptian_dishes_nutrition_guide koshari كشري عدس حمص فول تغذية مصرية أكل مصري كارب بروتين {dishes_en} {dishes_ar}",
        display_en=dishes_en,
        display_ar=dishes_ar,
        metadata={"guide_topic": "egyptian_dishes", "referenced_meals": ["eg_meal_07", "eg_meal_11", "eg_meal_30"]},
    ))

    return guides


def build_rag_index(root: Path | None = None) -> dict[str, Any]:
    """Build unified RAG corpus JSON and L2-normalized E5 embeddings NPZ offline."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    base_root = root or get_root()

    exercises_docs = _ingest_exercises(base_root)
    meals_docs = _ingest_meals(base_root)
    sports_docs, sport_ar_map = _ingest_sports(base_root)
    guardrail_docs = _ingest_guardrails(base_root, sport_ar_map)
    benchmark_docs = _ingest_benchmarks(base_root, sport_ar_map)
    md_docs = _ingest_docs(base_root)
    guide_docs = _ingest_domain_guides()

    documents = (
        exercises_docs
        + meals_docs
        + sports_docs
        + guardrail_docs
        + benchmark_docs
        + md_docs
        + guide_docs
    )

    # Validate unique doc_ids and minimum corpus size
    doc_ids = [d["doc_id"] for d in documents]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("Duplicate doc_id detected during RAG corpus build.")
    if len(documents) < 1600:
        raise ValueError(f"Expected >= 1600 corpus documents, got {len(documents)}")

    from sentence_transformers import SentenceTransformer

    e5 = SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True, device="cpu")
    passages = [d["passage_text"] for d in documents]
    embeddings = e5.encode(
        passages,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)

    expected_dim = int(e5.get_embedding_dimension())
    if embeddings.shape != (len(documents), expected_dim):
        raise ValueError(f"Unexpected embedding shape {embeddings.shape}, expected {(len(documents), expected_dim)}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite values found in embeddings.")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError(f"Embedding L2 norms out of tolerance: min={norms.min()}, max={norms.max()}")

    source_counts: dict[str, int] = {}
    for d in documents:
        src = d["source"]
        source_counts[src] = source_counts.get(src, 0) + 1

    corpus_payload = {
        "version": "1.0.0",
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dim": expected_dim,
        "normalize_embeddings": True,
        "doc_count": len(documents),
        "source_counts": source_counts,
        "documents": documents,
    }

    models_dir = base_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = models_dir / "rag_corpus.json"
    index_path = models_dir / "rag_index.npz"

    corpus_path.write_text(json.dumps(corpus_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(
        index_path,
        embeddings=embeddings,
        doc_ids=np.array(doc_ids, dtype=str),
    )

    return {
        "doc_count": len(documents),
        "embedding_shape": list(embeddings.shape),
        "source_counts": source_counts,
        "corpus_path": str(corpus_path),
        "index_path": str(index_path),
    }


def main() -> None:
    summary = build_rag_index()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
