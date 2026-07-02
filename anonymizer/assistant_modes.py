from __future__ import annotations


def resolve_assistant_mode(semantic_enabled: bool, genai_enabled: bool) -> str:
    if semantic_enabled and genai_enabled:
        return "rules + embeddings + gemma"
    if semantic_enabled:
        return "rules + embeddings"
    if genai_enabled:
        return "rules + gemma"
    return "rules only"


def should_trigger_gemma(confidence: float, classification: str, avg_length: float | int | None = None) -> bool:
    avg_len = float(avg_length or 0.0)
    is_complex = classification in {"unknown_or_free_text"} or avg_len > 45
    return bool(confidence < 0.7 or is_complex)
