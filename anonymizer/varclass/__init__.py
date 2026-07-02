"""Variable classification package (metadata-first, hybrid heuristic + semantic)."""

from .pipeline import classify_dataset_metadata, classify_from_dataframe
from .schemas import (
    ClassificationConfig,
    ClassificationResult,
    DatasetMetadata,
    VariableMetadata,
)

__all__ = [
    "VariableMetadata",
    "DatasetMetadata",
    "ClassificationConfig",
    "ClassificationResult",
    "classify_dataset_metadata",
    "classify_from_dataframe",
]

