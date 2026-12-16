"""Canonical 32-muscle anatomical taxonomy, 2D bodymap regions, and deterministic Arabic translations."""
from __future__ import annotations

import re

CANONICAL_MUSCLES: tuple[str, ...] = (
    "abductors",
    "adductors",
    "anterior_deltoid",
    "biceps_brachii",
    "brachialis",
    "brachioradialis",
    "erector_spinae",
    "forearm_extensors",
    "forearm_flexors",
    "gastrocnemius",
    "gluteus_maximus",
    "gluteus_medius",
    "hamstrings",
    "hip_flexors",
    "infraspinatus_teres_minor",
    "lateral_deltoid",
    "latissimus_dorsi",
    "neck",
    "obliques",
    "pectoralis_major",
    "posterior_deltoid",
    "quadratus_lumborum",
    "quadriceps",
    "rectus_abdominis",
    "rhomboids",
    "serratus_anterior",
    "soleus",
    "supraspinatus",
    "tibialis_anterior",
    "transverse_abdominis",
    "trapezius",
    "triceps_brachii",
)

CANONICAL_MUSCLE_SET: frozenset[str] = frozenset(CANONICAL_MUSCLES)

BODYMAP_SVG_KEYS: frozenset[str] = frozenset({
    "chest",
    "abs",
    "quads",
    "biceps",
    "forearms",
    "shoulders",
    "calves",
    "traps",
    "lats",
    "lower back",
    "glutes",
    "hamstrings",
    "triceps",
})

CANONICAL_TO_BODYMAP: dict[str, str] = {
    "rectus_abdominis": "abs",
    "obliques": "abs",
    "transverse_abdominis": "abs",
    "pectoralis_major": "chest",
    "serratus_anterior": "chest",
    "quadriceps": "quads",
    "hip_flexors": "quads",
    "adductors": "quads",
    "abductors": "quads",
    "hamstrings": "hamstrings",
    "gluteus_maximus": "glutes",
    "gluteus_medius": "glutes",
    "gastrocnemius": "calves",
    "soleus": "calves",
    "tibialis_anterior": "calves",
    "biceps_brachii": "biceps",
    "brachialis": "biceps",
    "triceps_brachii": "triceps",
    "forearm_flexors": "forearms",
    "forearm_extensors": "forearms",
    "brachioradialis": "forearms",
    "anterior_deltoid": "shoulders",
    "lateral_deltoid": "shoulders",
    "posterior_deltoid": "shoulders",
    "infraspinatus_teres_minor": "shoulders",
    "supraspinatus": "shoulders",
    "trapezius": "traps",
    "neck": "traps",
    "latissimus_dorsi": "lats",
    "rhomboids": "lats",
    "erector_spinae": "lower back",
    "quadratus_lumborum": "lower back",
}

MUSCLE_AR: dict[str, str] = {
    "abductors": "العضلات المبعدة للفخذ",
    "adductors": "العضلات المقربة للفخذ",
    "anterior_deltoid": "الكتف الأمامي (الدالية الأمامية)",
    "biceps_brachii": "العضلة ذات الرأسين (البايسبس)",
    "brachialis": "العضلة العضدية",
    "brachioradialis": "العضلة العضدية الكعبرية (الساعد)",
    "erector_spinae": "عضلات أسفل الظهر (ناصبة الفقار)",
    "forearm_extensors": "باسطات الساعد",
    "forearm_flexors": "قابضات الساعد",
    "gastrocnemius": "عضلة السمانة (التوأمية)",
    "gluteus_maximus": "عضلة الألوية الكبرى (المؤخرة)",
    "gluteus_medius": "عضلة الألوية الوسطى",
    "hamstrings": "العضلة الخلفية للفخذ (الهامسترينج)",
    "hip_flexors": "قابضات الورك",
    "infraspinatus_teres_minor": "المدورة الصغرى وتحت الشوكة (الكفة المدورة)",
    "lateral_deltoid": "الكتف الجانبي (الدالية الوسطى)",
    "latissimus_dorsi": "العضلة العريضة الظهرية (اللاتس)",
    "neck": "عضلات الرقبة",
    "obliques": "العضلات المائلة للبطن (الأوبليكس)",
    "pectoralis_major": "عضلة الصدر الكبرى",
    "posterior_deltoid": "الكتف الخلفي (الدالية الخلفية)",
    "quadratus_lumborum": "المربعة القطنية (أسفل الظهر الجانبي)",
    "quadriceps": "العضلة الرباعية للفخذ (الأمامية)",
    "rectus_abdominis": "عضلات البطن المستقيمة",
    "rhomboids": "العضلات المعينية (أعلى/وسط الظهر)",
    "serratus_anterior": "العضلة المنشارية الأمامية",
    "soleus": "العضلة النعلية (أسفل السمانة)",
    "supraspinatus": "فوق الشوكة (الكفة المدورة)",
    "tibialis_anterior": "القصبية الأمامية (مقدمة الساق)",
    "transverse_abdominis": "عضلة البطن المستعرضة (العميقة)",
    "trapezius": "العضلة شبه المنحرفة (الترابيس)",
    "triceps_brachii": "العضلة ثلاثية الرؤوس (الترايسبس)",
}

FREE_TO_CANONICAL_BASE: dict[str, str] = {
    "abdominals": "rectus_abdominis",
    "abductors": "abductors",
    "adductors": "adductors",
    "biceps": "biceps_brachii",
    "calves": "gastrocnemius",
    "chest": "pectoralis_major",
    "forearms": "forearm_flexors",
    "glutes": "gluteus_maximus",
    "hamstrings": "hamstrings",
    "lats": "latissimus_dorsi",
    "lower back": "erector_spinae",
    "lower_back": "erector_spinae",
    "middle back": "rhomboids",
    "middle_back": "rhomboids",
    "neck": "neck",
    "quadriceps": "quadriceps",
    "shoulders": "anterior_deltoid",
    "traps": "trapezius",
    "triceps": "triceps_brachii",
}

CATEGORY_AR: dict[str, str] = {
    "strength": "قوة",
    "stretching": "إطالة ومرونة",
    "plyometrics": "بلايومترك وقدرة انفجارية",
    "cardio": "كارديو ولياقة هوائية",
    "olympic": "رفع أثقال أولمبي",
}

# Longest-match movement phrases (Tier 1)
PHRASE_AR: list[tuple[str, str]] = [
    ("bulgarian split squat", "سكوات بلغاري أحادي الساق"),
    ("romanian deadlift", "الرفعة الميتة الرومانية"),
    ("stiff-legged deadlift", "الرفعة الميتة بأرجل مستقيمة"),
    ("stiff legged deadlift", "الرفعة الميتة بأرجل مستقيمة"),
    ("straight-leg deadlift", "الرفعة الميتة بأرجل مستقيمة"),
    ("sumo deadlift", "الرفعة الميتة سومو"),
    ("trap bar deadlift", "الرفعة الميتة بالتراب بار"),
    ("overhead tricep extension", "تمديد الترايسبس فوق الرأس"),
    ("overhead triceps extension", "تمديد الترايسبس فوق الرأس"),
    ("triceps pushdown", "دفع الترايسبس للأسفل بالكابل"),
    ("tricep pushdown", "دفع الترايسبس للأسفل بالكابل"),
    ("skull crusher", "تمديد الترايسبس استلقاء (سكل كراشر)"),
    ("skullcrusher", "تمديد الترايسبس استلقاء (سكل كراشر)"),
    ("incline bench press", "ضغط الصدر المائل للأعلى"),
    ("decline bench press", "ضغط الصدر المائل للأسفل"),
    ("close-grip bench press", "ضغط الصدر بقبضة ضيقة"),
    ("bench press", "ضغط الصدر على البنش"),
    ("chest press", "ضغط الصدر"),
    ("chest fly", "تفتيح الصدر"),
    ("chest dip", "غطس الصدر"),
    ("floor press", "ضغط الصدر الأرضي"),
    ("overhead press", "ضغط الكتف فوق الرأس"),
    ("shoulder press", "ضغط الكتف"),
    ("military press", "الضغط العسكري للكتف"),
    ("arnold press", "ضغط أرنولد للكتف"),
    ("push press", "ضغط الكتف بالدفع"),
    ("bent-over row", "تجديف منحنٍ للظهر"),
    ("bent over row", "تجديف منحنٍ للظهر"),
    ("pendlay row", "تجديف بندلي للظهر"),
    ("t-bar row", "تجديف تي بار للظهر"),
    ("lat pulldown", "سحب عالي للظهر"),
    ("face pull", "سحب للوجه للكتف الخلفي"),
    ("upright row", "سحب عمودي للكتف والترابيس"),
    ("rear delt fly", "تفتيح الكتف الخلفي"),
    ("reverse fly", "تفتيح عكسي للكتف الخلفي"),
    ("lateral raise", "رفرفة جانبية للكتف"),
    ("front raise", "رفرفة أمامية للكتف"),
    ("external rotation", "دوران خارجي للكفة المدورة"),
    ("internal rotation", "دوران داخلي للكفة المدورة"),
    ("band pull apart", "سحب الحزام للخلف"),
    ("goblet squat", "سكوات جوبليت"),
    ("front squat", "سكوات أمامي"),
    ("back squat", "سكوات خلفي"),
    ("sumo squat", "سومو سكوات"),
    ("box squat", "سكوات على الصندوق"),
    ("hack squat", "هاك سكوات"),
    ("split squat", "سكوات منقسم"),
    ("bodyweight squat", "سكوات بوزن الجسم"),
    ("pistol squat", "سكوات أحادي الساق (بيستول)"),
    ("sissy squat", "سيسي سكوات للأمامية"),
    ("wall sit", "الجلوس على الحائط"),
    ("reverse lunge", "طعن خلفي"),
    ("forward lunge", "طعن أمامي"),
    ("walking lunge", "طعن بالمشي"),
    ("side lunge", "طعن جانبي"),
    ("lateral lunge", "طعن جانبي"),
    ("curtsy lunge", "طعن كيرتسي"),
    ("step-up", "صعود الصندوق (ستيب أب)"),
    ("step up", "صعود الصندوق (ستيب أب)"),
    ("glute bridge", "جسر الألوية"),
    ("hip thrust", "دفع الورك للأعلى"),
    ("hip abduction", "إبعاد الورك"),
    ("hip adduction", "تقريب الورك"),
    ("good morning", "انحناء صباح الخير"),
    ("back extension", "تمديد أسفل الظهر"),
    ("hyperextension", "تمديد أسفل الظهر"),
    ("leg press", "دفع الساقين بالماكينة"),
    ("leg extension", "فرد الركبة للأمامية"),
    ("leg curl", "ثني الركبة للخلفية"),
    ("hamstring curl", "ثني الركبة للخلفية"),
    ("nordic hamstring", "تمرين نورديك للخلفية"),
    ("calf raise", "رفع السمانة"),
    ("hammer curl", "تمرين هامر كيرل للبايسبس"),
    ("preacher curl", "تمرين بايسبس على البريشر"),
    ("concentration curl", "تمرين بايسبس تركيز"),
    ("bicep curl", "تمرين بايسبس كيرل"),
    ("biceps curl", "تمرين بايسبس كيرل"),
    ("wrist curl", "ثني المعصم للساعد"),
    ("reverse curl", "كيرل معكوس للساعد"),
    ("pull-up", "تمرين العقلة"),
    ("pullup", "تمرين العقلة"),
    ("chin-up", "عقلة بقبضة معكوسة"),
    ("push-up", "تمرين الضغط"),
    ("pushup", "تمرين الضغط"),
    ("side plank", "بلانك جانبي"),
    ("plank", "تمرين البلانك"),
    ("bicycle crunch", "طحن البطن بالدراجة"),
    ("reverse crunch", "طحن البطن العكسي"),
    ("crunches", "طحن البطن"),
    ("crunch", "طحن البطن"),
    ("sit-up", "تمرين البطن (سيت أب)"),
    ("sit up", "تمرين البطن (سيت أب)"),
    ("russian twist", "التفاف روسي للبطن"),
    ("hanging leg raise", "رفع الساقين معلقاً"),
    ("leg raise", "رفع الساقين للبطن"),
    ("dead bug", "تمرين الحشرة الميتة للثبات"),
    ("bird dog", "تمرين بيرد دوج لتوازن الظهر"),
    ("mountain climber", "متسلق الجبال"),
    ("jumping jack", "قفز النجمة"),
    ("jumping jacks", "قفز النجمة"),
    ("high knees", "رفع الركبتين عالياً"),
    ("box jump", "القفز على الصندوق"),
    ("broad jump", "الوثب الطويل"),
    ("burpee", "تمرين بيربي"),
    ("kettlebell swing", "أرجحة الكيتل بيل"),
    ("farmer's walk", "مشي المزارع بالأوزان"),
    ("farmers walk", "مشي المزارع بالأوزان"),
    ("clean and jerk", "النتر والخطف الأولمبي"),
    ("power clean", "الكلين الانفجاري"),
    ("hang clean", "كلين من التعليق"),
    ("snatch", "رفعة الخطف الأولمبية"),
    ("thruster", "ثراستر (سكوات مع ضغط)"),
    ("turkish get-up", "النهوض التركي"),
    ("superman", "تمرين سوبرمان لأسفل الظهر"),
    ("shrug", "هز الأكتاف للترابيس"),
    ("dip", "تمرين الغطس"),
    ("deadlift", "الرفعة الميتة (ديدليفت)"),
    ("squat", "تمرين السكوات"),
    ("lunge", "تمرين الطعن (لانج)"),
    ("row", "تمرين التجديف"),
    ("pullover", "تمرين البول أوفر"),
    ("flye", "تفتيح الصدر"),
    ("fly", "تمرين التفتيح"),
    ("kickback", "ركلة للخلف"),
    ("stretch", "تمرين إطالة"),
    ("foam roll", "تدليك عضلي بالفوم رولر"),
    ("smr", "تدليك عضلي بالفوم رولر"),
]

EQUIPMENT_AR: dict[str, str] = {
    "barbell": "بالبار",
    "dumbbell": "بالدامبل",
    "kettlebell": "بالكيتل بيل",
    "cable": "بالكابل",
    "machine": "بالماكينة",
    "resistance_band": "بحزام المقاومة",
    "ez_bar": "بالبار المتعرج",
    "smith_machine": "على جهاز السميث",
    "bodyweight": "بوزن الجسم",
    "stability_ball": "على كرة التوازن",
    "medicine_ball": "بالكرة الطبية",
    "foam_roller": "بالفوم رولر",
    "trap_bar": "بالتراب بار",
    "bench": "على البنش",
}

MODIFIER_AR: list[tuple[str, str]] = [
    ("single-arm", "بذراع واحدة"),
    ("single arm", "بذراع واحدة"),
    ("one-arm", "بذراع واحدة"),
    ("one arm", "بذراع واحدة"),
    ("single-leg", "بساق واحدة"),
    ("single leg", "بساق واحدة"),
    ("one-leg", "بساق واحدة"),
    ("one leg", "بساق واحدة"),
    ("alternating", "بالتبادل"),
    ("seated", "جالساً"),
    ("standing", "واقفاً"),
    ("lying", "مستلقياً"),
    ("incline", "مائل علوي"),
    ("decline", "مائل سفلي"),
    ("wide-grip", "بقبضة واسعة"),
    ("wide grip", "بقبضة واسعة"),
    ("close-grip", "بقبضة ضيقة"),
    ("close grip", "بقبضة ضيقة"),
    ("reverse-grip", "بقبضة معكوسة"),
    ("underhand", "بقبضة سفلية"),
    ("neutral-grip", "بقبضة محايدة"),
    ("isometric", "ثبات أيزومتري"),
    ("weighted", "بوزن إضافي"),
    ("kneeling", "على الركبتين"),
    ("elevated", "مرتفع"),
]


def disambiguate_muscle(raw_token: str, exercise_name: str) -> str:
    """Map raw RepDB or free-exercise-db muscle token into the exact 32-token canonical set."""
    tok = raw_token.strip().lower().replace("-", "_")
    name_l = exercise_name.lower()

    if tok in CANONICAL_MUSCLE_SET:
        return tok

    if tok == "calves":
        if "seated calf" in name_l or "soleus" in name_l or "bent-knee calf" in name_l:
            return "soleus"
        return "gastrocnemius"

    if tok == "forearms":
        if "reverse wrist" in name_l or "extensor" in name_l or "reverse curl" in name_l:
            return "forearm_extensors"
        return "forearm_flexors"

    if tok == "glutes":
        if any(k in name_l for k in ("abduction", "side", "clamshell", "lateral", "fire hydrant", "monster walk")):
            return "gluteus_medius"
        return "gluteus_maximus"

    if tok == "shoulders":
        if any(k in name_l for k in ("rear", "posterior", "reverse fly", "face pull", "bent-over", "bent over")):
            return "posterior_deltoid"
        if any(k in name_l for k in ("lateral raise", "side raise", "upright row", "side lateral")):
            return "lateral_deltoid"
        return "anterior_deltoid"

    mapped = FREE_TO_CANONICAL_BASE.get(tok) or FREE_TO_CANONICAL_BASE.get(tok.replace("_", " "))
    if mapped and mapped in CANONICAL_MUSCLE_SET:
        return mapped

    raise ValueError(f"Unmapped muscle token '{raw_token}' in exercise '{exercise_name}'")


def canonicalize_muscle_list(raw_list: list[str] | None, exercise_name: str) -> list[str]:
    """Deduplicated canonical muscle list preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for m in raw_list or []:
        c = disambiguate_muscle(str(m), exercise_name)
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def muscles_to_bodymap_regions(primary: list[str], secondary: list[str]) -> list[str]:
    """Return deduplicated list of bodymap.js SVG region keys (13 valid keys)."""
    seen: set[str] = set()
    regions: list[str] = []
    for m in list(primary) + list(secondary):
        reg = CANONICAL_TO_BODYMAP.get(m)
        if reg and reg in BODYMAP_SVG_KEYS and reg not in seen:
            seen.add(reg)
            regions.append(reg)
    return regions


def translate_exercise_name_ar(
    name: str,
    category: str,
    equipment: str,
    primary_muscles: list[str],
) -> str:
    """3-tier deterministic Arabic naming: phrase match -> modifier/equipment -> clean fallback."""
    name_l = re.sub(r"\s+", " ", name.lower()).strip()

    # Tier 1: Longest phrase match
    matched_phrase_ar: str | None = None
    for eng, ar in PHRASE_AR:
        if re.search(rf"(?<![a-z]){re.escape(eng)}(?![a-z])", name_l):
            matched_phrase_ar = ar
            break

    # Tier 2: Modifiers & equipment
    mods: list[str] = []
    for eng_mod, ar_mod in MODIFIER_AR:
        if eng_mod in name_l and ar_mod not in mods:
            mods.append(ar_mod)

    eq_ar = EQUIPMENT_AR.get(equipment, "")
    if equipment == "bodyweight" and "bodyweight" not in name_l:
        eq_ar = ""

    if matched_phrase_ar:
        parts = [matched_phrase_ar]
        if mods:
            parts.append(" ".join(mods[:2]))
        if eq_ar and eq_ar not in matched_phrase_ar:
            parts.append(eq_ar)
        return " - ".join(parts)

    # Tier 3: Clean anatomical Arabic composition preserving original name for exact reference
    cat_ar = CATEGORY_AR.get(category, "تدريب")
    if primary_muscles:
        prim_ar = MUSCLE_AR.get(primary_muscles[0], primary_muscles[0])
    else:
        prim_ar = "الجسم الكامل"

    mod_suffix = f" ({' '.join(mods[:2])})" if mods else ""
    eq_suffix = f" {eq_ar}" if eq_ar else ""
    return f"تمرين {cat_ar} لـ {prim_ar}{eq_suffix}{mod_suffix} — {name}"
