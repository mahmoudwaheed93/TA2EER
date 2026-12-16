"""TA2EER multilingual RAG chatbot package."""
from __future__ import annotations

from ml.chatbot.rag_coach import (
    RAGCoach,
    answer_query,
    get_rag_coach,
    preload_rag_artifacts,
)

__all__ = [
    "RAGCoach",
    "answer_query",
    "get_rag_coach",
    "preload_rag_artifacts",
]
