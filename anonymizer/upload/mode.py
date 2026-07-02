from __future__ import annotations

from .schemas import AnalysisMode


def determine_mode(has_dataset: bool, has_codebook: bool, has_additional_metadata: bool) -> AnalysisMode:
    if not has_dataset:
        return "dataset_only_mode"
    if has_codebook and has_additional_metadata:
        return "enriched_metadata_mode"
    if has_codebook or has_additional_metadata:
        return "dataset_plus_codebook_mode" if has_codebook else "enriched_metadata_mode"
    return "dataset_only_mode"

