from __future__ import annotations

import logging
import re
from typing import Dict, List

from .consistency import normalize_name
from .schemas import CodebookEntry, DatasetColumnProfile, MergeReport, VariableContext


QI_HINTS = [
    "age",
    "alter",
    "zip",
    "plz",
    "gender",
    "birth",
    "region",
    "city",
    "occupation",
    "education",
    "income",
    "einkommen",
    "salary",
]
SENSITIVE_HINTS = ["diagnosis", "health", "mental", "income", "religion", "politic", "disease", "krank"]


def _review_from_confidence(metadata_confidence: float) -> tuple[bool, str, str]:
    if metadata_confidence < 0.5:
        return True, "high", "low semantic confidence (<0.5)"
    if metadata_confidence <= 0.7:
        return True, "medium", "moderate semantic confidence (0.5-0.7)"
    return False, "low", "high semantic confidence (>0.7)"


def _is_ambiguous_semantics(name: str, label: str | None, desc: str | None, value_labels: object) -> bool:
    text = " ".join([name or "", label or "", desc or "", str(value_labels or "")]).lower()
    has_qi = any(k in text for k in QI_HINTS)
    has_sensitive = any(k in text for k in SENSITIVE_HINTS)
    return bool(has_qi and has_sensitive)


def build_variable_contexts(
    dataset_profiles: List[DatasetColumnProfile],
    codebook_entries: List[CodebookEntry],
    merge_report: MergeReport,
    dataset_filename: str,
    codebook_filename: str | None = None,
    additional_metadata_note: str | None = None,
    additional_metadata_filenames: List[str] | None = None,
) -> List[VariableContext]:
    cb_map: Dict[str, CodebookEntry] = {normalize_name(e.variable_name): e for e in codebook_entries}
    out: List[VariableContext] = []
    additional_metadata_filenames = additional_metadata_filenames or []

    for p in dataset_profiles:
        key = normalize_name(p.variable_name)
        entry = cb_map.get(key)
        source_files = [dataset_filename]
        metadata_confidence = 0.45
        review_reasons: List[str] = []
        needs_review = False
        label = None
        desc = None
        value_labels = None

        if entry:
            label = entry.variable_label
            desc = entry.description
            value_labels = entry.value_labels
            if codebook_filename:
                source_files.append(codebook_filename)
            metadata_confidence = 0.8
        else:
            review_reasons.append("no_codebook_context_for_variable")

        if additional_metadata_note:
            desc = (desc + "\n\n" if desc else "") + "Additional metadata context available."
            metadata_confidence += 0.05 if entry else 0.15
            source_files.extend(additional_metadata_filenames or ["additional_metadata"])

        if key in merge_report.codebook_only_variables:
            needs_review = True
            review_priority = "high"
            review_reasons.append("codebook_dataset_mismatch")
        if key in merge_report.dataset_only_variables and codebook_entries:
            needs_review = True
            review_priority = "high"
            review_reasons.append("dataset_variable_missing_in_codebook")

        metadata_confidence = round(min(0.95, metadata_confidence), 2)
        threshold_review, threshold_priority, threshold_reason = _review_from_confidence(metadata_confidence)
        review_priority = threshold_priority
        if threshold_review:
            needs_review = True
            review_reasons.append(threshold_reason)
        elif metadata_confidence < 1.0:
            review_reasons.append("metadata_confidence_below_1_manual_validation_still_recommended")

        if _is_ambiguous_semantics(p.variable_name, label, desc, value_labels):
            needs_review = True
            review_priority = "high"
            review_reasons.append("ambiguous_classification_signals")

        # Avoid duplicate reasons while preserving order.
        review_reasons = list(dict.fromkeys(review_reasons))
        logging.info(
            "VariableContext review | var=%s confidence=%.2f threshold_rule=%s review=%s priority=%s reasons=%s",
            p.variable_name,
            metadata_confidence,
            threshold_reason,
            needs_review,
            review_priority,
            ",".join(review_reasons) if review_reasons else "none",
        )

        out.append(
            VariableContext(
                variable_name=p.variable_name,
                inferred_dtype=p.inferred_dtype,
                sample_values=p.sample_values,
                missing_rate=round(p.missing_rate, 4),
                unique_count=p.unique_count,
                variable_label=label,
                description=desc,
                value_labels=value_labels,
                source_files=source_files,
                metadata_confidence=metadata_confidence,
                needs_human_review=needs_review,
                review_priority=review_priority,  # additional layer, keeps boolean compatibility
                review_reasons=review_reasons,
            )
        )
    return out
