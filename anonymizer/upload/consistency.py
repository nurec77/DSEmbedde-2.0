from __future__ import annotations

from typing import Dict, List, Set

from .schemas import CodebookEntry, MergeReport


def normalize_name(name: str) -> str:
    return str(name).strip().lower()


def evaluate_consistency(dataset_vars: List[str], codebook_entries: List[CodebookEntry]) -> MergeReport:
    ds_set: Set[str] = {normalize_name(v) for v in dataset_vars}
    cb_set: Set[str] = {normalize_name(e.variable_name) for e in codebook_entries}

    matched = sorted(ds_set.intersection(cb_set))
    ds_only = sorted(ds_set - cb_set)
    cb_only = sorted(cb_set - ds_set)

    inconsistencies: List[str] = []
    human_items: List[str] = []
    if cb_only:
        inconsistencies.append(f"{len(cb_only)} codebook variables not found in dataset")
        human_items.extend([f"codebook_only:{v}" for v in cb_only])
    if ds_only:
        inconsistencies.append(f"{len(ds_only)} dataset variables without codebook entry")

    return MergeReport(
        matched_variables=matched,
        dataset_only_variables=ds_only,
        codebook_only_variables=cb_only,
        inconsistencies=inconsistencies,
        human_review_items=human_items,
    )

