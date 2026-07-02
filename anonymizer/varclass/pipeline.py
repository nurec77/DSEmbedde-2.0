from __future__ import annotations

from dataclasses import asdict
from typing import List, Tuple

import pandas as pd

from .heuristics import score_variable_heuristics
from .logging_run import build_run_record, ensure_run_dir, new_run_id, persist_run_artifacts
from .metadata_builder import build_dataset_metadata_from_dataframe
from .postprocess import choose_prediction, merge_scores
from .schemas import ClassificationConfig, ClassificationResult, DatasetMetadata
from .semantic_llm import semantic_classify_variable


def _reason_text(heuristic_reasons: list[str], semantic_reason: str, predicted_class: str) -> str:
    pieces = [f"predicted as {predicted_class}"]
    if heuristic_reasons:
        pieces.append("heuristics: " + "; ".join(heuristic_reasons[:3]))
    if semantic_reason:
        pieces.append("semantic: " + semantic_reason)
    return " | ".join(pieces)


def _missing_context_fields(var) -> list[str]:
    missing: list[str] = []
    if not (var.variable_label or "").strip():
        missing.append("variable_label")
    if not (var.variable_description or "").strip():
        missing.append("variable_description")
    if not var.value_labels:
        missing.append("value_labels")
    if not (var.dataset_description or "").strip():
        missing.append("dataset_description")
    if not (var.release_mode or "").strip():
        missing.append("release_mode")
    if not (var.legal_context or "").strip():
        missing.append("legal_context")
    if not (var.country_context or "").strip():
        missing.append("country_context")
    if not (var.reidentification_scenario or "").strip():
        missing.append("reidentification_scenario")
    return missing


def classify_dataset_metadata(
    dataset_meta: DatasetMetadata,
    config: ClassificationConfig | None = None,
    output_dir: str = "outputs",
    enable_logging: bool = True,
) -> Tuple[List[ClassificationResult], dict]:
    cfg = config or ClassificationConfig()
    run_id = cfg.run_id or new_run_id()
    run_record = build_run_record(run_id=run_id, config=cfg, dataset_meta=dataset_meta)

    results: List[ClassificationResult] = []
    for var in dataset_meta.variables:
        heuristic_scores, heuristic_reasons = score_variable_heuristics(var)
        semantic_scores, semantic_meta = semantic_classify_variable(var, cfg)
        merged_scores = merge_scores(heuristic_scores, semantic_scores, cfg)
        predicted_class, confidence, alternative_class, needs_human_review = choose_prediction(merged_scores, cfg)
        missing_context = _missing_context_fields(var)
        needs_more_context = len(missing_context) > 0
        ambiguous = bool(alternative_class is not None or needs_human_review)
        review_priority = "high" if confidence < 0.5 or ambiguous else ("medium" if needs_more_context else "low")

        reason = _reason_text(
            heuristic_reasons,
            str(semantic_meta.get("reason", "")),
            predicted_class,
        )
        result = ClassificationResult(
            variable_name=var.variable_name,
            predicted_class=predicted_class,
            confidence=round(confidence, 4),
            reason=reason,
            alternative_class=alternative_class,
            needs_human_review=needs_human_review,
            needs_more_context=needs_more_context,
            missing_context_fields=missing_context,
            ambiguous=ambiguous,
            review_priority=review_priority,
            mode=cfg.mode,
            class_scores={k: round(v, 6) for k, v in merged_scores.items()},
            heuristic_signals={
                "scores": heuristic_scores,
                "reasons": heuristic_reasons,
            },
            semantic_signals=semantic_meta,
            postprocessing_trace={
                "mode": cfg.mode,
                "review_confidence_threshold": cfg.review_confidence_threshold,
                "ambiguity_margin": cfg.ambiguity_margin,
                "confidence": confidence,
                "alternative_class": alternative_class,
                "ambiguous": ambiguous,
            },
        )
        results.append(result)

        # reproducibility logs
        run_record.prompt_log.append(
            {
                "variable_name": var.variable_name,
                "prompt_payload": semantic_meta.get("prompt_payload"),
            }
        )
        run_record.semantic_raw_outputs.append(
            {
                "variable_name": var.variable_name,
                "raw_output": semantic_meta.get("raw_output"),
            }
        )
        run_record.semantic_parsed_outputs.append(
            {
                "variable_name": var.variable_name,
                "parsed_output": semantic_meta.get("parsed_output"),
                "parser_error": semantic_meta.get("parser_error"),
            }
        )
        run_record.final_predictions.append(asdict(result))

    run_meta = {"run_id": run_id, "n_variables": len(results)}
    if enable_logging:
        run_dir = ensure_run_dir(output_dir, run_id)
        persist_run_artifacts(run_dir, run_record)
        run_meta["run_dir"] = run_dir
    return results, run_meta


def classify_from_dataframe(
    df: pd.DataFrame,
    dataset_id: str = "dataset",
    dataset_description: str = "",
    variable_docs: dict | None = None,
    config: ClassificationConfig | None = None,
    output_dir: str = "outputs",
    enable_logging: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    meta = build_dataset_metadata_from_dataframe(
        df=df,
        dataset_id=dataset_id,
        dataset_description=dataset_description,
        variable_docs=variable_docs,
    )
    results, run_meta = classify_dataset_metadata(
        dataset_meta=meta,
        config=config,
        output_dir=output_dir,
        enable_logging=enable_logging,
    )
    rows = [asdict(r) for r in results]
    return pd.DataFrame(rows), run_meta
