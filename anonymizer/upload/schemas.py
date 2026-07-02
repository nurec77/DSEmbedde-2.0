from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal

AnalysisMode = Literal[
    "dataset_only_mode",
    "dataset_plus_codebook_mode",
    "enriched_metadata_mode",
]


@dataclass
class UploadedFileInfo:
    filename: str
    file_type: Literal["dataset", "codebook", "metadata"]
    format: str
    required: bool
    parsed_successfully: bool
    notes: List[str] = field(default_factory=list)


@dataclass
class DatasetColumnProfile:
    variable_name: str
    inferred_dtype: str
    n_total: int
    missing_rate: float
    unique_count: int
    sample_values: List[str]


@dataclass
class CodebookEntry:
    variable_name: str
    variable_label: str | None = None
    description: str | None = None
    value_labels: Dict[str, str] | List[str] | str | None = None
    categories: List[str] | None = None
    source_file: str = ""


@dataclass
class VariableContext:
    variable_name: str
    inferred_dtype: str
    sample_values: List[str]
    missing_rate: float
    unique_count: int
    variable_label: str | None
    description: str | None
    value_labels: Dict[str, str] | List[str] | str | None
    source_files: List[str]
    metadata_confidence: float
    needs_human_review: bool
    review_priority: Literal["low", "medium", "high"]
    review_reasons: List[str] = field(default_factory=list)


@dataclass
class MergeReport:
    matched_variables: List[str] = field(default_factory=list)
    dataset_only_variables: List[str] = field(default_factory=list)
    codebook_only_variables: List[str] = field(default_factory=list)
    inconsistencies: List[str] = field(default_factory=list)
    human_review_items: List[str] = field(default_factory=list)


@dataclass
class UploadAnalysisSession:
    detected_files: List[UploadedFileInfo]
    active_mode: AnalysisMode
    dataset_required_satisfied: bool
    variable_contexts: List[VariableContext]
    inconsistencies: List[str]
    user_messages: List[str]
