"""Shared bilingual (Arabic & English) normalization, tokenization, and BM25 expansion utilities."""
from __future__ import annotations

import re
from typing import Literal

# Arabic diacritics (Tashkeel) and Tatweel
_AR_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_AR_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_EN_CHAR_RE = re.compile(r"[A-Za-z]")
_COMPOUND_EN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)+")
_TOKEN_RE = re.compile(r"[\u0600-\u06FFa-z0-9]+")

# Small bilingual stopwords shared between index builder and query BM25 tokenization
BM25_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "of", "in", "to", "is", "a", "an", "or", "with",
    "on", "at", "by", "as", "are", "was", "be", "that", "this", "it",
    "من", "في", "على", "الى", "عن", "مع", "هذا", "هذه", "او", "و",
    "ما", "هي", "هو", "هل", "ان",
})

# Extended query-time conversational stopwords for Stage 2 lexical domain coherence check
QUERY_STOPWORDS: frozenset[str] = BM25_STOPWORDS | frozenset({
    "what", "how", "why", "which", "who", "when", "where", "can", "could",
    "should", "would", "do", "does", "did", "tell", "me", "my", "i", "you",
    "your", "about", "using", "use", "explain", "give", "best", "good",
    "كيف", "ازاي", "ماذا", "ايه", "عايز", "اريد", "ممكن", "لي", "انا",
    "مناسب", "مناسبه", "افضل", "احسن", "عندي",
})

# Egyptian / Arabic -> canonical EN/AR BM25 expansion rules (BM25-only; never used in Stage 1)
_BM25_EXPANSIONS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("الرفعه الميته", "رفعه ميته", "ديدليفت"), ("deadlift", "barbell")),
    (("سكوات", "القرفصاء", "قرفصاء"), ("squat",)),
    (("بنش برس", "ضغط صدر", "ضغط بنش"), ("bench", "press", "pectoralis")),
    (("ركبه", "الركبه", "ركب"), ("knee", "knee_safe", "quadriceps")),
    (("اسفل الظهر", "ضهر", "الضهر"), ("lower", "back", "lower_back_safe", "erector")),
    (("كتف", "الاكتاف", "اكتاف"), ("shoulder", "shoulder_safe", "deltoid")),
    (("شده التمرين", "معدل الجهد"), ("rpe", "intensity", "1rm")),
    (("سحور", "رمضان"), ("ramadan_suhoor", "suhoor", "ramadan")),
    (("فطار", "افطار"), ("breakfast", "iftar", "ramadan_iftar")),
    (("قبل التمرين",), ("pre_workout", "pre", "workout")),
    (("بعد التمرين",), ("post_workout", "post", "workout")),
    (("كشري",), ("كشري", "عدس", "lentils", "egyptian", "carbs", "protein")),
    (("تشريح", "مجسم", "ثلاثي الابعاد"), ("anatomy", "3d", "glb", "muscle")),
    (("بلانك", "البلانك"), ("plank", "core")),
    (("عقله", "العقله"), ("pull", "up", "pullup")),
    (("ترايسبس", "تراي"), ("triceps", "brachii")),
    (("بايسبس", "باي"), ("biceps", "brachii")),
    (("كره القدم",), ("football",)),
    (("كره السله",), ("basketball",)),
    (("السباحه", "سباحه"), ("swimming",)),
    (("التنس", "تنس"), ("tennis",)),
    (("العاب القوي",), ("athletics",)),
    (("تخسيس", "تنشيف", "فقدان الوزن"), ("weight_loss", "fat_loss")),
    (("تضخيم", "ضخامه", "بناء عضلات"), ("hypertrophy", "muscle_gain")),
)


def normalize_arabic(text: str) -> str:
    """Strip Arabic diacritics/tatweel and normalize Alef, Yeh, Teh Marbuta, and Hamza variants."""
    if not text:
        return ""
    cleaned = _AR_DIACRITICS_RE.sub("", text)
    cleaned = (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
    )
    return cleaned


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize mixed Arabic/English text consistently for BM25 indexing and querying."""
    if not text:
        return []
    lowered = normalize_arabic(text.lower())

    # Capture compound hyphen/underscore English forms before splitting (e.g., push-up -> pushup)
    compounds = [
        re.sub(r"[-_]", "", m)
        for m in _COMPOUND_EN_RE.findall(lowered)
    ]

    spaced = lowered.replace("-", " ").replace("_", " ")
    raw_tokens = _TOKEN_RE.findall(spaced)

    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in BM25_STOPWORDS:
            continue
        if len(tok) < 2 and not tok.isdigit():
            continue
        tokens.append(tok)

        # Emit Arabic prefix-stripped stem for tokens >= 5 chars (avoid over-stripping short words)
        if _AR_CHAR_RE.search(tok) and len(tok) >= 5:
            stem = ""
            for prefix in ("وال", "بال", "كال", "فال"):
                if tok.startswith(prefix) and len(tok) - len(prefix) >= 3:
                    stem = tok[len(prefix):]
                    break
            if not stem:
                for prefix in ("ال", "لل"):
                    if tok.startswith(prefix) and len(tok) - len(prefix) >= 3:
                        stem = tok[len(prefix):]
                        break
            if stem and stem not in BM25_STOPWORDS:
                tokens.append(stem)

    for comp in compounds:
        if len(comp) >= 2 and comp not in BM25_STOPWORDS:
            tokens.append(comp)

    return tokens


def detect_language(query: str) -> Literal["ar", "en"]:
    """Detect whether a query is Arabic-primary or English-primary."""
    if not query:
        return "en"
    ar_chars = len(_AR_CHAR_RE.findall(query))
    en_chars = len(_EN_CHAR_RE.findall(query))
    if ar_chars >= 2 or (ar_chars > 0 and ar_chars >= 0.25 * max(en_chars, 1)):
        return "ar"
    return "en"


def expand_bm25_query_tokens(query: str) -> list[str]:
    """Tokenize query and append Egyptian-Arabic / bilingual BM25 expansion tokens."""
    base_tokens = tokenize_bilingual(query)
    q_norm = normalize_arabic(query.lower())

    expanded = list(base_tokens)
    for triggers, additions in _BM25_EXPANSIONS:
        if any(trig in q_norm for trig in triggers):
            for add in additions:
                expanded.extend(tokenize_bilingual(add))
                if "_" in add:
                    expanded.append(add)

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for tok in expanded:
        if tok not in seen:
            seen.add(tok)
            unique.append(tok)
    return unique
