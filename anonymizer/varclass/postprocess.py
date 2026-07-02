from __future__ import annotations

from typing import Dict, Tuple

from .schemas import BASE_CLASS_LABELS, OPTIONAL_CLASS_LABELS, ClassificationConfig


def active_labels(config: ClassificationConfig) -> list[str]:
    labels = list(BASE_CLASS_LABELS)
    if config.label_set_mode == "extended":
        labels += list(OPTIONAL_CLASS_LABELS)
    return labels


def _normalize(scores: Dict[str, float]) -> Dict[str, float]:
    labels = list(scores.keys())
    clipped = {k: max(0.0, float(v)) for k, v in scores.items()}
    total = sum(clipped.values())
    if total <= 0:
        return {k: 1.0 / len(labels) for k in labels}
    return {k: clipped.get(k, 0.0) / total for k in labels}


def merge_scores(
    heuristic_scores: Dict[str, float],
    semantic_scores: Dict[str, float],
    config: ClassificationConfig,
) -> Dict[str, float]:
    merged: Dict[str, float] = {}
    for label in active_labels(config):
        merged[label] = (
            config.heuristic_weight * heuristic_scores.get(label, 0.0)
            + config.semantic_weight * semantic_scores.get(label, 0.0)
        )
    return _normalize(merged)


def choose_prediction(
    merged_scores: Dict[str, float],
    config: ClassificationConfig,
) -> Tuple[str, float, str | None, bool]:
    ordered = sorted(merged_scores.items(), key=lambda kv: kv[1], reverse=True)
    best_class, best_score = ordered[0]
    second_class, second_score = ordered[1] if len(ordered) > 1 else (None, 0.0)

    margin = best_score - second_score
    needs_review = bool(
        best_score < config.review_confidence_threshold or margin < config.ambiguity_margin
    )

    alternative = None
    if config.mode == "flexible" and second_class and margin < (config.ambiguity_margin * 1.5):
        alternative = second_class
    elif config.mode == "single_label" and second_class and margin < config.ambiguity_margin:
        alternative = second_class

    return best_class, float(best_score), alternative, needs_review
