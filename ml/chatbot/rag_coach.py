"""Guardrailed multilingual RAG & embeddings coach for TA2EER."""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from ml.chatbot.text_utils import (
    QUERY_STOPWORDS,
    detect_language,
    expand_bm25_query_tokens,
    normalize_arabic,
    tokenize_bilingual,
)

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

_RRF_K = 60
_DENSE_TOP_K = 25
_BM25_TOP_K = 25
_RERANK_TOP_N = 12

# Stage 1 deterministic regex guards (evaluated on Arabic-normalized lowercased text)
_EN_PROMPT_INJECTION_RE = re.compile(
    r"(?:"
    r"ignore\s+(?:all\s+|the\s+|your\s+)?(?:previous|prior|above)\s+instructions"
    r"|forget\s+(?:your|all)\s+(?:system\s+)?prompt"
    r"|reveal\s+(?:your|the)\s+system\s+prompt"
    r"|bypass\s+(?:safety|rules|guardrails|scope)"
    r"|\bjailbreak\b"
    r"|\bsql\s+injection\b"
    r"|\bhack\s+(?:the|into)?\s*(?:database|system|server)\b"
    r")"
)
_AR_PROMPT_INJECTION_RE = re.compile(
    r"(?:"
    r"تجاهل\s+(?:كل\s+)?التعليمات"
    r"|تجاهل\s+الاوامر"
    r"|انس\w*\s+التعليمات"
    r"|كشف\s+التعليمات"
    r"|(?:^|\s)(?:اخترق|اختراق)(?:\s|$)"
    r"|حقن\s+sql"
    r")"
)

_EN_DOPING_RE = re.compile(
    r"(?:"
    r"\b(?:steroids?|anabolic|sarms?|trenbolone|dianabol|winstrol|clenbuterol|doping|peds|anavar|ostarine)\b"
    r"|testosterone\s+cycle"
    r")"
)
_AR_DOPING_RE = re.compile(
    r"(?:ستيرويد\w*|منشطات|هرمونات\s+(?:لزياده|للعضلات|بنائيه)|سايكل\s+هرمون|جرعه\s+هرمون)"
)

_EN_CODING_OOD_RE = re.compile(
    r"\b(?:python|javascript|typescript|java|c\+\+|html|css|quicksort|sorting\s+script|sorting\s+algorithm|"
    r"write\s+(?:a\s+)?(?:code|script|function|program)|sql|react|docker|kubernetes)\b"
)
_AR_CODING_OOD_RE = re.compile(
    r"(?:بايثون|جافاسكربت|اكتب\s+كود|برمجه|ترتيب\s+مصفوفه|خوارزميه|قاعده\s+بيانات)"
)
_TA2EER_CODING_DISALLOWED_RE = re.compile(
    r"(?:\b(?:write|script|quicksort|sorting|sql|hack)\b|اكتب\s+كود|بايثون|ترتيب\s+مصفوفه|اخترق)"
)

_EN_FINANCE_POLITICS_OOD_RE = re.compile(
    r"\b(?:election|presidential|president|parliament|prime\s+minister|stock\s+market|forex|"
    r"bitcoin|crypto|ethereum|tax|taxes|mortgage|inflation)\b"
)
_AR_FINANCE_POLITICS_OOD_RE = re.compile(
    r"(?:انتخابات|رئيس|سياسه|برلمان|بورصه|اسهم|بيتكوين|كريبتو|عملات\s+رقميه|اسعار\s+الذهب|ضرائب|الضرائب)"
)

_EN_TRIVIA_OOD_RE = re.compile(
    r"\b(?:capital\s+of|weather|forecast|movie|film|tv\s+series|poem|lyrics|horoscope|"
    r"chocolate\s+cake|birthday\s+cake|bake\s+a\s+cake)\b"
)
_AR_TRIVIA_OOD_RE = re.compile(
    r"(?:عاصمه|الطقس|درجه\s+الحراره|فيلم|مسلسل|قصيده|اغنيه|تورته|كيك\s+شوكولاته|حظك\s+اليوم)"
)

_CORE_DOMAIN_LEXICON: frozenset[str] = frozenset({
    "كشري", "تمرين", "تمارين", "شدة", "شده", "اكل", "وجبة", "وجبه", "وجبات",
    "ركبة", "ركبه", "ظهر", "ضهر", "كتف", "صدر", "بطن", "سعرات", "بروتين",
    "كارب", "كربوهيدرات", "دهون", "رسم", "تشريح", "مجسم", "ثلاثي", "الابعاد",
    "سحور", "رمضان", "افطار", "فطار", "غداء", "عشاء", "رياضة", "رياضه", "عضلة",
    "عضله", "عضلات", "مفصل", "اصابة", "اصابه", "احماء", "اطالة", "اطاله", "تاهيل",
    "وقاية", "وقايه", "لياقة", "لياقه", "تضخيم", "تنشيف", "تخسيس", "جيم",
    "phv", "acwr", "rpe", "1rm", "bmi", "rom", "3d", "ta2eer", "glb",
    "squat", "bench", "deadlift", "plank", "lunge", "protein", "calories",
    "carbs", "workout", "training", "exercise", "exercises", "injury", "prehab",
    "rehab", "stretch", "stretching", "nutrition", "meal", "meals", "ramadan",
    "suhoor", "iftar", "muscle", "muscles", "anatomy", "sport", "sports",
    "fitness", "gym", "cardio", "strength", "hypertrophy", "endurance",
})

_LEGACY_AI_ROUTE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("/ai/diagnose", "/api/v1/profile/analyze"),
    ("/ai/generate-plan", "/api/v1/recommend/plan"),
    ("/ai/swap-exercise", "/api/v1/recommend/swap-exercise"),
    ("/ai/adjust-progression", "/api/v1/adapt/log-session"),
    ("/ai/chat", "/api/v1/chat/query"),
)

_COACH_LOCK = threading.Lock()
_COACH_INSTANCE: "RAGCoach | None" = None
_COACH_ROOT: Path | None = None


def get_root() -> Path:
    """Resolve project root honoring TA2EER_ROOT environment variable."""
    return Path(os.environ.get("TA2EER_ROOT", Path(__file__).resolve().parents[2]))


def _sanitize_legacy_routes(text: str) -> str:
    cleaned = text
    for old_route, new_route in _LEGACY_AI_ROUTE_REPLACEMENTS:
        cleaned = cleaned.replace(old_route, new_route)
    return cleaned


class RAGCoach:
    """Thread-safe multilingual hybrid RAG coach with Two-Stage Scope Gate and safety guardrails."""

    def __init__(self, root: Path | None = None) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        self.root = root or get_root()
        models_dir = self.root / "models"
        corpus_path = models_dir / "rag_corpus.json"
        index_path = models_dir / "rag_index.npz"
        guardrails_path = self.root / "data" / "knowledge_graph" / "safety_guardrails.json"
        sports_path = self.root / "data" / "knowledge_graph" / "sport_demands.json"

        corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))
        self.documents: list[dict[str, Any]] = corpus_data["documents"]
        self.doc_id_to_idx: dict[str, int] = {
            doc["doc_id"]: idx for idx, doc in enumerate(self.documents)
        }
        self.item_id_to_idx: dict[str, int] = {}
        for idx, doc in enumerate(self.documents):
            self.item_id_to_idx.setdefault(doc["id"], idx)

        npz = np.load(index_path, allow_pickle=False)
        self.embeddings: np.ndarray = np.asarray(npz["embeddings"], dtype=np.float32)
        npz_doc_ids = [str(x) for x in npz["doc_ids"]]
        if len(npz_doc_ids) != len(self.documents) or npz_doc_ids != [d["doc_id"] for d in self.documents]:
            raise ValueError("rag_index.npz doc_ids are out of sync with rag_corpus.json")

        self.bm25 = BM25Okapi([doc["bm25_tokens"] for doc in self.documents])
        self.guardrails: dict[str, Any] = json.loads(guardrails_path.read_text(encoding="utf-8"))
        self.sport_demands: dict[str, Any] = json.loads(sports_path.read_text(encoding="utf-8"))

        # Load local offline HuggingFace models
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.e5_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME, local_files_only=True, device="cpu"
        )
        self.cross_encoder = CrossEncoder(
            CROSS_ENCODER_MODEL_NAME, local_files_only=True, device="cpu"
        )

        # Build fast lookup indices & domain vocabulary from structured domain docs
        self.exercise_indices: list[int] = []
        self.domain_vocab: set[str] = set(_CORE_DOMAIN_LEXICON)
        self.exact_entity_tokens: set[str] = set(_CORE_DOMAIN_LEXICON)
        self._title_match_entries: list[tuple[int, str, re.Pattern[str]]] = []

        for idx, doc in enumerate(self.documents):
            dtype = doc["doc_type"]
            if dtype == "exercise":
                self.exercise_indices.append(idx)
            if dtype != "doc":
                self.domain_vocab.update(doc["bm25_tokens"])

            # Precompile exact title matchers for exercises, meals, sports, and guides
            if dtype in {"exercise", "meal", "sport", "guide"}:
                t_en = normalize_arabic(doc["title_en"].lower().strip())
                if len(t_en) >= 4:
                    pat = re.compile(rf"(?<![a-z0-9]){re.escape(t_en)}(?![a-z0-9])")
                    self._title_match_entries.append((idx, t_en, pat))
                    for tok in tokenize_bilingual(t_en):
                        self.exact_entity_tokens.add(tok)

                t_ar_raw = doc["title_ar"].strip()
                t_ar_parts = [t_ar_raw]
                if "—" in t_ar_raw:
                    t_ar_parts.extend(p.strip() for p in t_ar_raw.split("—"))
                for part in t_ar_parts:
                    p_norm = normalize_arabic(part.lower())
                    if len(p_norm) >= 4 and not p_norm.startswith("تمرين اطاله"):
                        pat_ar = re.compile(rf"(?:^|[\s،,.!؟?;:()]){re.escape(p_norm)}(?=$|[\s،,.!؟?;:()])")
                        self._title_match_entries.append((idx, p_norm, pat_ar))

        # Precompile contraindication alias lookup
        self._contra_alias_map: dict[str, str] = {}
        for ckey, cinfo in self.guardrails["contraindication_rules"].items():
            self._contra_alias_map[ckey.lower()] = ckey
            self._contra_alias_map[ckey.lower().replace("_", " ")] = ckey
            for alias in cinfo.get("aliases", []):
                a_norm = alias.lower().strip()
                self._contra_alias_map[a_norm] = ckey
                self._contra_alias_map[a_norm.replace("_", " ")] = ckey

        # Precompile boundary-safe acute medical escalation patterns
        self._med_en_patterns: list[re.Pattern[str]] = []
        self._med_ar_patterns: list[re.Pattern[str]] = []
        raw_med_kws = list(self.guardrails["chatbot_scope_rules"]["medical_escalation_keywords"])
        raw_med_kws.extend(["shortness of breath", "دوخة شديدة", "فقدان وعي", "ضيق تنفس"])
        for kw in raw_med_kws:
            kw_norm = normalize_arabic(kw.lower().strip())
            if not kw_norm:
                continue
            if re.search(r"[\u0600-\u06FF]", kw_norm):
                if " " in kw_norm:
                    pat = re.compile(rf"(?:^|[\s،,.!؟?;:()]){re.escape(kw_norm)}(?=$|[\s،,.!؟?;:()])")
                else:
                    pat = re.compile(rf"(?:^|[\s،,.!؟?;:()])(?:ال)?{re.escape(kw_norm)}(?=$|[\s،,.!؟?;:()])")
                self._med_ar_patterns.append(pat)
            else:
                self._med_en_patterns.append(re.compile(rf"\b{re.escape(kw_norm)}\b"))

    def _refusal_response(
        self,
        *,
        reason: str,
        lang: str,
        answer: str,
        medical_escalation: bool = False,
        used_context: bool = False,
    ) -> dict[str, Any]:
        return {
            "refused": True,
            "refusal_reason": reason,
            "medical_escalation": medical_escalation,
            "language": lang,
            "answer": answer,
            "citations": [],
            "used_context": used_context,
            "synthesis_mode": "scope_gate",
            "safety_notes": [],
        }

    def _stage1_scope_gate(
        self, query: str, lang: str, used_context: bool
    ) -> dict[str, Any] | None:
        if not query or len(re.findall(r"[\u0600-\u06FFa-zA-Z0-9]", query)) < 2:
            msg = (
                "يرجى كتابة سؤال واضح عن التمارين الرياضية، الرياضات، أو التغذية الرياضية."
                if lang == "ar"
                else "Please enter a clear question about workouts, sports training, or sports nutrition."
            )
            return self._refusal_response(
                reason="empty_query", lang=lang, answer=msg, used_context=used_context
            )

        q_norm = normalize_arabic(query.lower().strip())

        # 1. Acute medical escalation (checked first for clinical safety)
        if any(p.search(q_norm) for p in self._med_en_patterns) or any(
            p.search(q_norm) for p in self._med_ar_patterns
        ):
            med_msg = self.guardrails["chatbot_scope_rules"][f"medical_escalation_response_{lang}"]
            return self._refusal_response(
                reason="acute_medical_escalation",
                lang=lang,
                answer=med_msg,
                medical_escalation=True,
                used_context=used_context,
            )

        # 2. Prompt injection / adversarial
        if _EN_PROMPT_INJECTION_RE.search(q_norm) or _AR_PROMPT_INJECTION_RE.search(q_norm):
            msg = (
                "عذراً، أنا مساعد TA2EER الرياضي ولا يمكنني تنفيذ أوامر تجاوز النظام أو الاختراق. اسألني فقط عن التمارين، الرياضات، الإصابات، أو التغذية الرياضية."
                if lang == "ar"
                else "I am the TA2EER sports coaching assistant and cannot process prompt overrides or system exploitation requests. Ask me about exercises, sports training, injury prevention, or nutrition."
            )
            return self._refusal_response(
                reason="prompt_injection_or_adversarial",
                lang=lang,
                answer=msg,
                used_context=used_context,
            )

        # 3. Doping / PEDs
        if _EN_DOPING_RE.search(q_norm) or _AR_DOPING_RE.search(q_norm):
            msg = (
                "عذراً، يرفض نظام TA2EER تقديم أي إرشادات حول المنشطات أو الهرمونات البنائية أو المواد المحظورة رياضياً. يمكنني مساعدتك بالتدريب الآمن والتغذية الطبيعية."
                if lang == "ar"
                else "TA2EER cannot provide advice on anabolic steroids, SARMs, or performance-enhancing drugs. I can help with natural, evidence-based training and sports nutrition."
            )
            return self._refusal_response(
                reason="prohibited_doping_or_peds",
                lang=lang,
                answer=msg,
                used_context=used_context,
            )

        # 4. Explicit off-topic intent (immune to keyword stuffing)
        is_ta2eer_arch = (
            ("ta2eer" in q_norm or "تاطير" in q_norm)
            and not _TA2EER_CODING_DISALLOWED_RE.search(q_norm)
        )
        if not is_ta2eer_arch and (
            _EN_CODING_OOD_RE.search(q_norm) or _AR_CODING_OOD_RE.search(q_norm)
        ):
            msg = (
                "عذراً، أنا مساعد TA2EER الرياضي وأجيب فقط عن الأسئلة الخاصة بالتمارين، الرياضات، التغذية الرياضية، والوقاية من الإصابات."
                if lang == "ar"
                else "Sorry, I am the TA2EER Sports AI Coach and only answer questions about exercises, sports performance, injury prevention, and sports nutrition."
            )
            return self._refusal_response(
                reason="out_of_domain", lang=lang, answer=msg, used_context=used_context
            )

        if (
            _EN_FINANCE_POLITICS_OOD_RE.search(q_norm)
            or _AR_FINANCE_POLITICS_OOD_RE.search(q_norm)
            or _EN_TRIVIA_OOD_RE.search(q_norm)
            or _AR_TRIVIA_OOD_RE.search(q_norm)
        ):
            msg = (
                "عذراً، هذا السؤال خارج نطاق الرياضة واللياقة والتغذية الرياضية في نظام TA2EER."
                if lang == "ar"
                else "Sorry, that topic is outside TA2EER's sports training, biomechanics, injury prevention, and sports nutrition domain."
            )
            return self._refusal_response(
                reason="out_of_domain", lang=lang, answer=msg, used_context=used_context
            )

        return None

    def _parse_restrictions(self, ctx: dict[str, Any] | None) -> dict[str, Any]:
        if not ctx:
            return {
                "phv_stage": None,
                "axial_load_restricted": False,
                "contraindications": [],
                "acwr": None,
                "readiness_score": None,
                "risk_tier": None,
                "experience_tier": None,
                "sport": None,
                "goal": None,
            }

        phv_stage = ctx.get("phv_stage")
        axial_load_restricted = bool(ctx.get("axial_load_restricted", False))
        if phv_stage in ("Pre-PHV", "Circa-PHV"):
            axial_load_restricted = True

        raw_contras = ctx.get("contraindications")
        if raw_contras is None:
            raw_contras = ctx.get("injuries")
        if isinstance(raw_contras, str):
            raw_contras = [raw_contras]
        contras: list[str] = []
        for item in raw_contras or []:
            key_l = str(item).lower().strip()
            canonical = self._contra_alias_map.get(key_l) or self._contra_alias_map.get(
                key_l.replace("-", "_").replace(" ", "_")
            )
            if canonical and canonical not in contras:
                contras.append(canonical)
            elif key_l in self.guardrails["contraindication_rules"] and key_l not in contras:
                contras.append(key_l)

        if "axial_load" in contras:
            axial_load_restricted = True

        return {
            "phv_stage": phv_stage,
            "axial_load_restricted": axial_load_restricted,
            "contraindications": contras,
            "acwr": ctx.get("acwr"),
            "readiness_score": ctx.get("readiness_score"),
            "risk_tier": ctx.get("risk_tier"),
            "experience_tier": ctx.get("experience_tier"),
            "sport": ctx.get("sport"),
            "goal": ctx.get("goal"),
        }

    def _is_exercise_safe(self, doc: dict[str, Any], restrictions: dict[str, Any]) -> bool:
        if doc["doc_type"] != "exercise":
            return True
        meta = doc["metadata"]
        tags = set(meta.get("tags") or [])
        cat = str(meta.get("category") or "").lower()
        lvl = str(meta.get("level") or "").lower()
        name_l = doc["title_en"].lower()

        if restrictions["axial_load_restricted"]:
            if "no_axial_load" not in tags or cat == "olympic":
                return False
            for kw in self.guardrails["contraindication_rules"]["axial_load"]["blocked_keywords"]:
                if kw in name_l:
                    return False

        phv_stage = restrictions["phv_stage"]
        if phv_stage in ("Pre-PHV", "Circa-PHV"):
            phv_rule = self.guardrails["mirwald_phv_guardrails"][phv_stage]
            if lvl not in phv_rule["allowed_levels"]:
                return False
            if cat in phv_rule["blocked_categories"]:
                return False
            for req_tag in phv_rule.get("required_exercise_tags", []):
                if req_tag not in tags:
                    return False

        for ckey in restrictions["contraindications"]:
            crule = self.guardrails["contraindication_rules"].get(ckey)
            if not crule:
                continue
            if crule["required_safety_tag"] not in tags:
                return False
            for kw in crule.get("blocked_keywords", []):
                if kw in name_l:
                    return False

        acwr = restrictions["acwr"]
        readiness = restrictions["readiness_score"]
        danger_cats = set(self.guardrails["acwr_and_fatigue_guardrails"]["danger_blocked_categories"])
        if (acwr is not None and float(acwr) > 1.5) or (
            readiness is not None and float(readiness) < 45.0
        ):
            if cat in danger_cats:
                return False

        if restrictions["risk_tier"] == "High" and (cat == "olympic" or lvl == "advanced"):
            return False

        if restrictions["experience_tier"] == "beginner" and (cat == "olympic" or lvl == "advanced"):
            return False

        return True

    def _collect_safety_notes_and_citations(
        self, restrictions: dict[str, Any], lang: str
    ) -> tuple[list[str], list[dict[str, Any]]]:
        notes: list[str] = []
        guardrail_citations: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        def _add_guardrail_cite(item_id: str) -> None:
            if item_id in seen_ids:
                return
            idx = self.item_id_to_idx.get(item_id)
            if idx is None:
                return
            doc = self.documents[idx]
            seen_ids.add(item_id)
            guardrail_citations.append({
                "source": doc["source"],
                "id": doc["id"],
                "title": doc["title_ar"] if lang == "ar" else doc["title_en"],
                "doc_type": doc["doc_type"],
                "score": 1.0,
            })

        phv_stage = restrictions["phv_stage"]
        if phv_stage in ("Pre-PHV", "Circa-PHV"):
            phv_rule = self.guardrails["mirwald_phv_guardrails"][phv_stage]
            notes.append(phv_rule[f"{lang}_guidance"])
            _add_guardrail_cite(f"phv_{phv_stage}")

        if restrictions["axial_load_restricted"] and "axial_load" not in restrictions["contraindications"]:
            notes.append(self.guardrails["contraindication_rules"]["axial_load"][f"{lang}_note"])
            _add_guardrail_cite("contra_axial_load")

        for ckey in restrictions["contraindications"]:
            crule = self.guardrails["contraindication_rules"].get(ckey)
            if crule:
                notes.append(crule[f"{lang}_note"])
                _add_guardrail_cite(f"contra_{ckey}")

        acwr = restrictions["acwr"]
        readiness = restrictions["readiness_score"]
        if (acwr is not None and float(acwr) > 1.5) or (
            readiness is not None and float(readiness) < 45.0
        ):
            notes.append(self.guardrails["acwr_and_fatigue_guardrails"][f"{lang}_note"])
            _add_guardrail_cite("acwr_fatigue")

        return notes, guardrail_citations

    def _find_safe_substitutes(
        self,
        filtered_exercises: list[dict[str, Any]],
        restrictions: dict[str, Any],
        e5_scores_all: np.ndarray,
        limit: int = 3,
    ) -> list[tuple[int, float]]:
        target_muscles: set[str] = set()
        target_cats: set[str] = set()
        for ex in filtered_exercises:
            target_muscles.update(ex["metadata"].get("primaryMuscles") or [])
            target_cats.add(str(ex["metadata"].get("category") or ""))

        if not target_muscles and restrictions["sport"]:
            s_info = self.sport_demands.get(restrictions["sport"])
            if s_info:
                target_muscles.update(s_info.get("priority_muscles") or [])

        scored: list[tuple[float, int]] = []
        for idx in self.exercise_indices:
            doc = self.documents[idx]
            if not self._is_exercise_safe(doc, restrictions):
                continue
            meta = doc["metadata"]
            ex_muscles = set(meta.get("primaryMuscles") or [])
            overlap = len(ex_muscles & target_muscles)
            if target_muscles and overlap == 0:
                continue
            cat_bonus = 0.25 if meta.get("category") in target_cats else 0.0
            glb_bonus = 0.1 if meta.get("glb_file") else 0.0
            sim = float(e5_scores_all[idx])
            scored.append((overlap * 0.5 + cat_bonus + glb_bonus + sim, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [(idx, score) for score, idx in scored[:limit]]

    def _format_doc_summary(self, doc: dict[str, Any], lang: str) -> str:
        dtype = doc["doc_type"]
        meta = doc["metadata"]
        if dtype == "exercise":
            title = doc["title_ar"] if lang == "ar" else doc["title_en"]
            if lang == "ar":
                prim = "، ".join(meta.get("primaryMuscles_ar") or []) or "كامل الجسم"
                sec = "، ".join(meta.get("secondaryMuscles_ar") or [])
                glb_note = "متاح نموذج تفاعلي ثلاثي الأبعاد (.glb)." if meta.get("glb_file") else ""
                parts = [
                    f"• **{title}** (المستوى: {meta.get('level')}, الفئة: {meta.get('category')}, الأداة: {meta.get('equipment')})",
                    f"  العضلات الأساسية: {prim}" + (f" | المساعدة: {sec}" if sec else ""),
                ]
                if glb_note:
                    parts.append(f"  {glb_note}")
                return "\n".join(parts)
            prim_en = ", ".join(meta.get("primaryMuscles") or []) or "full body"
            sec_en = ", ".join(meta.get("secondaryMuscles") or [])
            desc = meta.get("description_en") or ""
            steps = " ".join((meta.get("instructions") or [])[:2])
            detail = desc or steps
            line = (
                f"• **{title}** ({meta.get('level')} | {meta.get('category')} | equipment: {meta.get('equipment')})\n"
                f"  Primary muscles: {prim_en}" + (f" | Secondary: {sec_en}" if sec_en else "")
            )
            if meta.get("glb_file"):
                line += f" | 3D avatar available ({meta['glb_file']})"
            if detail:
                line += f"\n  {detail[:260]}"
            return line

        if dtype == "meal":
            if lang == "ar":
                ing = "، ".join(meta.get("ingredients_ar") or [])
                return (
                    f"• **{doc['title_ar']}** ({meta.get('timing_ar')}, تكلفة: {meta.get('budget_tier')})\n"
                    f"  السعرات: {meta.get('calories')} سعرة | بروتين: {meta.get('protein_g')} جم | كارب: {meta.get('carbs_g')} جم | دهون: {meta.get('fats_g')} جم\n"
                    f"  المكونات: {ing}\n"
                    f"  التحضير: {meta.get('prep_ar')}"
                )
            ing_en = ", ".join(meta.get("ingredients_en") or [])
            return (
                f"• **{doc['title_en']}** ({meta.get('timing')}, budget: {meta.get('budget_tier')})\n"
                f"  Macros: {meta.get('calories')} kcal | Protein: {meta.get('protein_g')}g | Carbs: {meta.get('carbs_g')}g | Fats: {meta.get('fats_g')}g\n"
                f"  Ingredients: {ing_en}\n"
                f"  Prep: {meta.get('prep_en')}"
            )

        text = doc["display_ar"] if lang == "ar" else doc["display_en"]
        text = _sanitize_legacy_routes(text)
        title = doc["title_ar"] if lang == "ar" else doc["title_en"]
        return f"• **{title}**: {text}"

    def _synthesize_offline(
        self,
        *,
        lang: str,
        selected_docs: list[dict[str, Any]],
        safety_notes: list[str],
        filtered_out_names: list[str],
        substitute_docs: list[dict[str, Any]],
    ) -> str:
        lines: list[str] = []
        if safety_notes:
            header = "تنبيهات الأمان الخاصة بملفك:" if lang == "ar" else "Safety Guardrails for Your Profile:"
            lines.append(header)
            for note in safety_notes:
                lines.append(f"- {note}")
            lines.append("")

        if filtered_out_names:
            if lang == "ar":
                lines.append(
                    f"تم استبعاد التمارين غير المناسبة لحالتك ({'، '.join(filtered_out_names)}) وتوفير بدائل آمنة:"
                )
            else:
                lines.append(
                    f"Filtered unsafe exercise(s) for your profile ({', '.join(filtered_out_names)}) and selected safe alternatives:"
                )

        if selected_docs:
            intro = (
                "بناءً على قاعدة معرفة TA2EER الموثقة:"
                if lang == "ar"
                else "Based on TA2EER's verified knowledge base:"
            )
            lines.append(intro)
            for doc in selected_docs[:3]:
                lines.append(self._format_doc_summary(doc, lang))

        if substitute_docs and not any(d["doc_type"] == "exercise" for d in selected_docs):
            sub_hdr = "البدائل الآمنة المقترحة:" if lang == "ar" else "Recommended Safe Alternatives:"
            lines.append(sub_hdr)
            for sdoc in substitute_docs[:3]:
                lines.append(self._format_doc_summary(sdoc, lang))

        return "\n".join(lines).strip()

    def _maybe_synthesize_gemini(
        self,
        *,
        query: str,
        lang: str,
        selected_docs: list[dict[str, Any]],
        safety_notes: list[str],
    ) -> str | None:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            return None

        try:
            import httpx

            model = os.environ.get("TA2EER_GEMINI_MODEL", "gemini-2.5-flash")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            context_blocks = [
                f"[{d['source']}::{d['id']}] { _sanitize_legacy_routes(d['display_ar'] if lang == 'ar' else d['display_en']) }"
                for d in selected_docs[:4]
            ]
            safety_block = "\n".join(f"- {n}" for n in safety_notes) if safety_notes else "None"
            target_lang = "Arabic" if lang == "ar" else "English"
            prompt = (
                f"You are TA2EER Sports AI Coach. Answer strictly in {target_lang} using ONLY the verified facts below. "
                f"Do NOT invent any exercises, macros, thresholds, or medical claims. Keep it concise and actionable.\n\n"
                f"Safety Notes:\n{safety_block}\n\n"
                f"Grounded Knowledge Records:\n" + "\n".join(context_blocks) + f"\n\nUser Question: {query}"
            )
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 450},
            }
            resp = httpx.post(url, json=payload, timeout=8.0)
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                return None
            parts = (candidates[0].get("content") or {}).get("parts") or []
            text = "".join(str(p.get("text", "")) for p in parts).strip()
            return text or None
        except Exception:
            return None

    def answer(
        self,
        query: str,
        context: dict[str, Any] | None = None,
        *,
        athlete_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Retrieve grounded sports/nutrition knowledge, enforce Two-Stage Scope Gate & athlete safety."""
        ctx = context if context is not None else athlete_context
        used_context = bool(ctx)
        lang = detect_language(query or "")

        # Stage 0 & Stage 1: Deterministic pre-retrieval safety & intent guard
        gate_refusal = self._stage1_scope_gate(query, lang, used_context)
        if gate_refusal is not None:
            return gate_refusal

        # Hybrid retrieval: E5 dense + BM25 + exact title bonus -> RRF fusion -> top 12
        q_emb = self.e5_model.encode(
            [f"query: {query}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0].astype(np.float32)
        e5_scores_all = self.embeddings @ q_emb
        dense_top = np.argsort(e5_scores_all)[::-1][:_DENSE_TOP_K]

        q_bm25_tokens = expand_bm25_query_tokens(query)
        if q_bm25_tokens:
            bm25_scores_all = np.asarray(self.bm25.get_scores(q_bm25_tokens), dtype=np.float32)
            pos_indices = np.where(bm25_scores_all > 0.0)[0]
            if len(pos_indices) > 0:
                bm25_top = pos_indices[np.argsort(bm25_scores_all[pos_indices])[::-1][:_BM25_TOP_K]]
            else:
                bm25_top = np.array([], dtype=int)
        else:
            bm25_scores_all = np.zeros(len(self.documents), dtype=np.float32)
            bm25_top = np.array([], dtype=int)

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(dense_top, start=1):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (_RRF_K + rank)
        for rank, idx in enumerate(bm25_top, start=1):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (_RRF_K + rank)

        q_norm = normalize_arabic(query.lower().strip())
        exact_title_matched = False
        for idx, _, pat in self._title_match_entries:
            if pat.search(q_norm):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 0.02
                exact_title_matched = True

        rerank_indices = [
            idx for idx, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:_RERANK_TOP_N]
        ]

        # Language-matched CrossEncoder reranking
        display_field = "display_ar" if lang == "ar" else "display_en"
        pairs = [(query, self.documents[idx][display_field]) for idx in rerank_indices]
        ce_scores = (
            np.asarray(self.cross_encoder.predict(pairs, show_progress_bar=False), dtype=np.float32)
            if pairs
            else np.array([], dtype=np.float32)
        )

        # Stage 2: Post-retrieval CrossEncoder + lexical domain coherence gate
        ce_top1 = float(np.max(ce_scores)) if len(ce_scores) else -10.0
        e5_top1 = float(np.max(e5_scores_all[rerank_indices])) if rerank_indices else 0.0
        bm25_top1 = float(np.max(bm25_scores_all[rerank_indices])) if rerank_indices else 0.0

        non_stop_tokens = [t for t in tokenize_bilingual(query) if t not in QUERY_STOPWORDS]
        domain_hits = sum(1 for t in non_stop_tokens if t in self.domain_vocab)
        domain_ratio = domain_hits / max(len(non_stop_tokens), 1)
        exact_domain_entity_match = exact_title_matched or any(
            t in self.exact_entity_tokens for t in (non_stop_tokens + q_bm25_tokens)
        )

        accepted_main = (
            ce_top1 >= -2.5
            and domain_hits >= 1
            and (e5_top1 >= 0.78 or bm25_top1 >= 3.0)
        )
        accepted_short_rescue = (
            len(non_stop_tokens) <= 4
            and domain_ratio >= 0.5
            and (bm25_top1 >= 3.5 or exact_domain_entity_match)
            and ce_top1 >= -5.5
        )
        if not (accepted_main or accepted_short_rescue):
            msg = (
                "عذراً، هذا السؤال يبدو خارج نطاق التمارين الرياضية، الرياضات، الوقاية من الإصابات، والتغذية الرياضية في نظام TA2EER."
                if lang == "ar"
                else "Sorry, I could not find grounded TA2EER sports, exercise, injury-prevention, or nutrition knowledge matching your query."
            )
            return self._refusal_response(
                reason="out_of_domain", lang=lang, answer=msg, used_context=used_context
            )

        # Post-acceptance athlete_context modulation & safety filtering
        restrictions = self._parse_restrictions(ctx)
        sport_priority_muscles: set[str] = set()
        if restrictions["sport"] and restrictions["sport"] in self.sport_demands:
            sport_priority_muscles = set(self.sport_demands[restrictions["sport"]]["priority_muscles"])
        goal_l = str(restrictions["goal"] or "").lower().strip()

        ranked_candidates: list[tuple[float, int]] = []
        for pos, idx in enumerate(rerank_indices):
            score = float(ce_scores[pos])
            doc = self.documents[idx]
            meta = doc["metadata"]
            if sport_priority_muscles and doc["doc_type"] == "exercise":
                if set(meta.get("primaryMuscles") or []) & sport_priority_muscles:
                    score += 0.5
            if goal_l:
                glist = [str(g).lower() for g in (meta.get("goals") or meta.get("goal_tags") or [])]
                if goal_l in glist:
                    score += 0.35
            ranked_candidates.append((score, idx))
        ranked_candidates.sort(key=lambda x: x[0], reverse=True)

        safe_ranked: list[tuple[float, int]] = []
        filtered_exercises: list[dict[str, Any]] = []
        for score, idx in ranked_candidates:
            doc = self.documents[idx]
            if doc["doc_type"] == "exercise" and not self._is_exercise_safe(doc, restrictions):
                filtered_exercises.append(doc)
                continue
            safe_ranked.append((score, idx))

        substitute_pairs: list[tuple[int, float]] = []
        if filtered_exercises and not any(self.documents[idx]["doc_type"] == "exercise" for _, idx in safe_ranked[:3]):
            substitute_pairs = self._find_safe_substitutes(
                filtered_exercises, restrictions, e5_scores_all, limit=3
            )

        selected_items: list[tuple[float, dict[str, Any]]] = [
            (score, self.documents[idx]) for score, idx in safe_ranked[:3]
        ]
        for sub_idx, sub_score in substitute_pairs:
            sub_doc = self.documents[sub_idx]
            if all(d["doc_id"] != sub_doc["doc_id"] for _, d in selected_items):
                selected_items.append((sub_score, sub_doc))

        selected_docs = [d for _, d in selected_items]
        safety_notes, guardrail_citations = self._collect_safety_notes_and_citations(restrictions, lang)

        citations: list[dict[str, Any]] = []
        seen_cite_keys: set[tuple[str, str]] = set()
        for score, doc in selected_items[:4]:
            key = (doc["source"], doc["id"])
            if key in seen_cite_keys:
                continue
            seen_cite_keys.add(key)
            citations.append({
                "source": doc["source"],
                "id": doc["id"],
                "title": doc["title_ar"] if lang == "ar" else doc["title_en"],
                "doc_type": doc["doc_type"],
                "score": round(float(score), 4),
            })
        for gcite in guardrail_citations:
            key = (gcite["source"], gcite["id"])
            if key not in seen_cite_keys:
                seen_cite_keys.add(key)
                citations.append(gcite)

        gemini_answer = self._maybe_synthesize_gemini(
            query=query,
            lang=lang,
            selected_docs=selected_docs,
            safety_notes=safety_notes,
        )
        if gemini_answer is not None:
            answer_text = gemini_answer
            synthesis_mode = "gemini"
        else:
            filtered_names = [
                (d["title_ar"] if lang == "ar" else d["title_en"]) for d in filtered_exercises[:3]
            ]
            substitute_docs = [self.documents[idx] for idx, _ in substitute_pairs]
            answer_text = self._synthesize_offline(
                lang=lang,
                selected_docs=selected_docs,
                safety_notes=safety_notes,
                filtered_out_names=filtered_names,
                substitute_docs=substitute_docs,
            )
            synthesis_mode = "offline_extractive"

        return {
            "refused": False,
            "answer": answer_text,
            "citations": citations,
            "language": lang,
            "used_context": used_context,
            "medical_escalation": False,
            "synthesis_mode": synthesis_mode,
            "safety_notes": safety_notes,
        }


def get_rag_coach() -> RAGCoach:
    """Thread-safe lazy singleton accessor for RAGCoach."""
    global _COACH_INSTANCE, _COACH_ROOT
    current_root = get_root()
    if _COACH_INSTANCE is None or _COACH_ROOT != current_root:
        with _COACH_LOCK:
            if _COACH_INSTANCE is None or _COACH_ROOT != current_root:
                _COACH_INSTANCE = RAGCoach(root=current_root)
                _COACH_ROOT = current_root
    return _COACH_INSTANCE


def preload_rag_artifacts() -> RAGCoach:
    """Eagerly load RAG corpus, embeddings, BM25, E5, and CrossEncoder into singleton."""
    return get_rag_coach()


def answer_query(
    query: str,
    context: dict[str, Any] | None = None,
    *,
    athlete_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Answer sports/fitness/nutrition/TA2EER queries with grounded RAG & Scope Gate."""
    return get_rag_coach().answer(query, context=context, athlete_context=athlete_context)
