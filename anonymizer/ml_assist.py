"""
Optional ML/LLM-assisted helpers for column classification.
Fallbacks to heuristics if the required libraries are not available.
"""
from functools import lru_cache
from typing import Dict, List, Tuple

import pandas as pd


LABEL_DESCRIPTIONS = {
    "identifier": "Direct identifier such as name, email, phone number, patient id, matriculation id, address.",
    "quasi_identifier": "Attribute that in combination can identify a person such as age, zipcode, city, gender, birth year, education, occupation.",
    "sensitive": "Sensitive content such as health condition, diagnosis, income, religion, politics, mental health.",
    "insensitive": "Non-identifying, non-sensitive survey responses or derived attributes.",
    "unknown_or_free_text": "Free text, comments, unstructured content that is not clearly classified.",
}


@lru_cache(maxsize=1)
def _load_st_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    try:
        return SentenceTransformer(model_name)
    except Exception:
        return None


def _embed_texts(model, texts: List[str]):
    return model.encode(texts, normalize_embeddings=True)


def classify_with_embeddings(
    col_name: str,
    sample_values: List[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    context_text: str = "",
) -> Tuple[str | None, float | None]:
    """
    Zero-shot style: embed column context and label descriptions, choose highest cosine similarity.
    Returns (label, score) or (None, None) if model not available.
    """
    model = _load_st_model(model_name)
    if model is None:
        return None, None

    context_parts = [
        f"column: {col_name}",
        f"samples: {', '.join(sample_values[:5])}",
    ]
    if context_text:
        context_parts.append(f"metadata: {context_text}")
    context = ". ".join(context_parts)
    label_texts = [f"{label}: {desc}" for label, desc in LABEL_DESCRIPTIONS.items()]

    try:
        ctx_emb = _embed_texts(model, [context])[0]
        lbl_embs = _embed_texts(model, label_texts)
    except Exception:
        return None, None

    import numpy as np

    sims = np.dot(lbl_embs, ctx_emb)
    best_idx = int(np.argmax(sims))
    best_label = list(LABEL_DESCRIPTIONS.keys())[best_idx]
    best_score = float(sims[best_idx])
    return best_label, best_score


def ml_classify_columns(
    df: pd.DataFrame,
    profiles: List[dict],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Tuple[Dict[str, str], Dict[str, float]]:
    """
    Attempt ML-based classification for all columns.
    Returns (labels, scores); empty dicts if model unavailable.
    """
    labels: Dict[str, str] = {}
    scores: Dict[str, float] = {}
    for p in profiles:
        col = p.get("column")
        if col not in df.columns:
            continue
        series = df[col]
        samples = list(series.dropna().astype(str).unique())[:5]
        context_text = _profile_context_text(p)
        label, score = classify_with_embeddings(col, samples, model_name=model_name, context_text=context_text)
        if label is None:
            continue
        labels[col] = label
        scores[col] = score if score is not None else 0.5
    return labels, scores


def _profile_context_text(profile: dict) -> str:
    parts: list[str] = []
    for key in ["variable_label", "description", "value_labels", "semantic_context"]:
        value = profile.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text and text.lower() != "nan":
            parts.append(text)
    return ". ".join(parts)
