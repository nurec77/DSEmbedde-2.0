import logging
import os
from typing import Any, Dict, List

from .classifier import classify_all_columns, is_strict_identifier_column_name
from .ml_assist import ml_classify_columns
from .exporter import build_metadata_df, export_metadata, export_preview
from .loader import load_dataset
from .profiler import profile_dataframe
from .risk import compute_risk_metrics
from .suggestions import build_preview, suggest_action_with_context

DEFAULT_STEPS = ["load", "profile", "classify", "risk", "export", "preview"]


def run(
    input_path: str,
    output_dir: str,
    sep: str = ",",
    encoding: str | None = None,
    steps: List[str] | None = None,
    generate_preview: bool = True,
    preview_rows: int = 20,
    ml_enabled: bool = False,
    ml_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Dict[str, Any]:
    """Run the anonymization preprocessing pipeline."""
    os.makedirs(output_dir, exist_ok=True)
    pipeline_steps = [s.lower() for s in (steps or DEFAULT_STEPS)]
    if "load" not in pipeline_steps:
        raise ValueError("The 'load' step is required.")

    df = load_dataset(input_path, sep=sep, encoding=encoding)

    profiles: List[dict] = profile_dataframe(df) if "profile" in pipeline_steps else []
    classifications: Dict[str, str] = {}
    confidences: Dict[str, float] = {}
    if "classify" in pipeline_steps:
        classifications, confidences = classify_all_columns(df, profiles)
        if ml_enabled:
            ml_labels, ml_scores = ml_classify_columns(df, profiles, model_name=ml_model)
            for col, lbl in ml_labels.items():
                heuristic_label = classifications.get(col)
                heuristic_conf = confidences.get(col, 0.5)
                # Safety guard: do not override obvious/high-confidence identifiers with ML.
                if heuristic_label == "identifier" and (is_strict_identifier_column_name(col) or heuristic_conf >= 0.75):
                    if lbl != "identifier":
                        continue
                ml_score = ml_scores.get(col, 0.5)
                # only allow non-identifier override if ML signal is reasonably strong
                if lbl != heuristic_label and ml_score < 0.6 and heuristic_conf >= 0.6:
                    continue
                classifications[col] = lbl
                confidences[col] = max(heuristic_conf, ml_score)
    risk_metrics: Dict[str, Dict[str, float]] = (
        compute_risk_metrics(df, classifications) if "risk" in pipeline_steps else {}
    )
    suggestions: Dict[str, str] = {}
    if "classify" in pipeline_steps:
        profile_map = {p.get("column"): p for p in profiles}
        for col, label in classifications.items():
            if col not in df.columns:
                continue
            suggestions[col] = suggest_action_with_context(
                col_name=col,
                classification=label,
                risk=risk_metrics.get(col, {}),
                series=df[col],
                profile=profile_map.get(col),
                ml_enabled=ml_enabled,
            )

    metadata_df = None
    metadata_path = None
    if "export" in pipeline_steps:
        # risk levels can be inferred from risk_metrics (if present)
        risk_levels = {}
        for col, metrics in risk_metrics.items():
            min_c = metrics.get("min_count")
            singleton = metrics.get("singleton_share")
            # simple mapping: high/medium/low
            if min_c is None or singleton is None:
                risk_levels[col] = "unknown"
            elif min_c <= 1 or singleton > 0.2:
                risk_levels[col] = "high"
            elif min_c <= 2 or singleton > 0.1:
                risk_levels[col] = "medium"
            else:
                risk_levels[col] = "low"

        metadata_df = build_metadata_df(
            profiles,
            classifications,
            risk_metrics,
            suggestions,
            confidences=confidences,
            risk_levels=risk_levels,
        )
        metadata_df, metadata_path = export_metadata(metadata_df, output_dir)
        logging.info("Metadata saved to %s", metadata_path)

    preview_path = None
    if generate_preview and "preview" in pipeline_steps:
        preview_df = build_preview(df, classifications, profiles, max_rows=preview_rows)
        preview_path = export_preview(preview_df, output_dir)
        logging.info("Preview saved to %s", preview_path)

    if classifications:
        summary_counts = {}
        for label in ["identifier", "quasi_identifier", "sensitive", "insensitive", "unknown_or_free_text"]:
            summary_counts[label] = sum(1 for v in classifications.values() if v == label)
        logging.info(
            "Summary - columns: %d | identifiers: %d | quasi-identifiers: %d | sensitive: %d",
            len(classifications),
            summary_counts.get("identifier", 0),
            summary_counts.get("quasi_identifier", 0),
            summary_counts.get("sensitive", 0),
        )

    logging.info("Pipeline completed.")
    return {
        "dataframe": df,
        "profiles": profiles,
        "classifications": classifications,
        "risk_metrics": risk_metrics,
        "suggestions": suggestions,
        "confidences": confidences,
        "metadata": metadata_df,
        "metadata_path": metadata_path,
        "preview_path": preview_path,
    }
