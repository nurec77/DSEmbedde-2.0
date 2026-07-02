from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Tuple

import numpy as np

from .prompts import PROMPT_LIBRARY, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from .schemas import (
    BASE_CLASS_LABELS,
    OPTIONAL_CLASS_LABELS,
    ClassificationConfig,
    VariableMetadata,
)

CLASS_DESCRIPTIONS = {
    "direct_identifier": "Directly identifies a person, such as full name, email, phone, unique account id.",
    "quasi_identifier": "Can identify a person in combination, such as age, zipcode, location, gender, occupation.",
    "sensitive_variable": "Sensitive attribute such as health diagnosis, income, religion, political orientation.",
    "other": "Not directly identifying and not clearly sensitive.",
    "design_variable": "Survey design/support variable such as weight, strata, cluster, PSU.",
    "uncertain": "Insufficient context for confident classification.",
    "multi_label_possible": "Variable can plausibly belong to multiple classes depending on context.",
}


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return None
    try:
        return SentenceTransformer(model_name)
    except Exception:
        return None


def build_prompt_payload(var: VariableMetadata, prompt_variant: str) -> Dict[str, str]:
    template = PROMPT_LIBRARY.get(prompt_variant, USER_PROMPT_TEMPLATE)
    prompt = template.format(
        dataset_description=var.dataset_description or "",
        variable_name=var.variable_name,
        variable_label=var.variable_label or "",
        variable_description=var.variable_description or "",
        dtype=var.dtype or "",
        n_unique=var.n_unique if var.n_unique is not None else "",
        n_total=var.n_total if var.n_total is not None else "",
        n_missing=var.n_missing if var.n_missing is not None else "",
        release_mode=var.release_mode or "",
        legal_context=var.legal_context or "",
        country_context=var.country_context or "",
        reidentification_scenario=var.reidentification_scenario or "",
        value_labels=str(var.value_labels)[:1000],
    )
    return {
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": prompt,
        "prompt_variant": prompt_variant,
    }


def semantic_classify_variable(
    var: VariableMetadata,
    config: ClassificationConfig,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    Semantic classification adapter.
    Current implementation uses embedding similarity as a local semantic proxy.
    """
    prompt_payload = build_prompt_payload(var, prompt_variant=config.prompt_variant)
    model = _load_model(config.semantic_model_name) if config.semantic_enabled else None
    if model is None:
        return (
            {
                label: 0.0
                for label in (BASE_CLASS_LABELS + OPTIONAL_CLASS_LABELS)
            },
            {
                "enabled": config.semantic_enabled,
                "model_name": config.semantic_model_name,
                "model_version": "local_sentence_transformer",
                "model_available": False,
                "parameters": {
                    "temperature": config.temperature,
                    "top_p": config.top_p,
                    "max_tokens": config.max_tokens,
                },
                "prompt_payload": prompt_payload,
                "raw_output": None,
                "parsed_output": None,
                "parser_error": None,
                "reason": "semantic model unavailable; fallback to heuristics only",
            },
        )

    context = " ".join(
        [
            var.variable_name,
            var.variable_label,
            var.variable_description,
            str(var.value_labels),
            var.dataset_description,
        ]
    )
    labels = list(BASE_CLASS_LABELS)
    if config.label_set_mode == "extended":
        labels += list(OPTIONAL_CLASS_LABELS)
    label_texts = [f"{k}: {v}" for k, v in CLASS_DESCRIPTIONS.items()]
    label_texts = [f"{k}: {CLASS_DESCRIPTIONS[k]}" for k in labels]

    ctx_emb = model.encode([context], normalize_embeddings=True)[0]
    lbl_embs = model.encode(label_texts, normalize_embeddings=True)
    sims = np.dot(lbl_embs, ctx_emb)

    scores = {labels[i]: float(sims[i]) for i in range(len(labels))}
    best_idx = int(np.argmax(sims))
    parsed = {
        "predicted_class": labels[best_idx],
        "confidence": float(sims[best_idx]),
        "reason": "embedding similarity to class descriptions",
        "alternative_class": labels[int(np.argsort(sims)[-2])] if len(labels) > 1 else None,
    }
    return (
        scores,
        {
            "enabled": config.semantic_enabled,
            "model_name": config.semantic_model_name,
            "model_version": "local_sentence_transformer",
            "model_available": True,
            "parameters": {
                "temperature": config.temperature,
                "top_p": config.top_p,
                "max_tokens": config.max_tokens,
            },
            "prompt_payload": prompt_payload,
            "raw_output": {"similarities": scores},
            "parsed_output": parsed,
            "parser_error": None,
            "reason": "local semantic embedding scorer",
        },
    )
