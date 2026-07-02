from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional


BASE_CLASS_LABELS = [
    "direct_identifier",
    "quasi_identifier",
    "sensitive_variable",
    "other",
]
OPTIONAL_CLASS_LABELS = [
    "design_variable",
    "uncertain",
    "multi_label_possible",
]

Mode = Literal["single_label", "flexible"]
LabelSetMode = Literal["base", "extended"]


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class VariableMetadata:
    variable_name: str
    variable_label: str = ""
    variable_description: str = ""
    value_labels: Dict[str, str] | List[str] | str | None = None
    dtype: str | None = None
    n_total: int | None = None
    n_unique: int | None = None
    n_missing: int | None = None
    dataset_description: str = ""
    release_mode: str = ""
    legal_context: str = ""
    country_context: str = ""
    reidentification_scenario: str = ""


@dataclass
class DatasetMetadata:
    dataset_id: str
    dataset_description: str = ""
    variables: List[VariableMetadata] = field(default_factory=list)


@dataclass
class ClassificationConfig:
    mode: Mode = "single_label"
    semantic_enabled: bool = True
    semantic_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    semantic_weight: float = 0.45
    heuristic_weight: float = 0.55
    review_confidence_threshold: float = 0.6
    ambiguity_margin: float = 0.15
    max_value_label_items_in_prompt: int = 20
    label_set_mode: LabelSetMode = "base"
    parser_strict_json: bool = False
    prompt_variant: str = "context_rich_prompt"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 500
    run_id: str | None = None


@dataclass
class ClassificationResult:
    variable_name: str
    predicted_class: str
    confidence: float
    reason: str
    alternative_class: Optional[str]
    needs_human_review: bool
    needs_more_context: bool
    missing_context_fields: List[str]
    ambiguous: bool
    review_priority: str
    mode: Mode
    class_scores: Dict[str, float]
    heuristic_signals: Dict[str, Any]
    semantic_signals: Dict[str, Any]
    postprocessing_trace: Dict[str, Any]


@dataclass
class RunRecord:
    run_id: str
    timestamp_utc: str
    config: Dict[str, Any]
    model: Dict[str, Any]
    input_snapshot: Dict[str, Any]
    prompt_log: List[Dict[str, Any]]
    semantic_raw_outputs: List[Dict[str, Any]]
    semantic_parsed_outputs: List[Dict[str, Any]]
    final_predictions: List[Dict[str, Any]]
