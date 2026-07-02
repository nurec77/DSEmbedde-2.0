from __future__ import annotations

from typing import Dict

import pandas as pd

from .schemas import DatasetMetadata, VariableMetadata


def _value_label_snapshot(series: pd.Series, limit: int = 20) -> Dict[str, str]:
    values = series.dropna().astype(str).value_counts().head(limit).index.tolist()
    return {v: v for v in values}


def build_dataset_metadata_from_dataframe(
    df: pd.DataFrame,
    dataset_id: str = "dataset",
    dataset_description: str = "",
    variable_docs: Dict[str, Dict[str, str]] | None = None,
) -> DatasetMetadata:
    """
    Build metadata-first structure from a DataFrame.

    `variable_docs` can provide optional per-column text fields:
    {
      "col_name": {"label": "...", "description": "..."}
    }
    """
    variable_docs = variable_docs or {}
    variables: list[VariableMetadata] = []

    for col in df.columns:
        docs = variable_docs.get(col, {})
        series = df[col]
        variables.append(
            VariableMetadata(
                variable_name=str(col),
                variable_label=str(docs.get("label", "")),
                variable_description=str(docs.get("description", "")),
                value_labels=_value_label_snapshot(series),
                dtype=str(series.dtype),
                n_total=int(len(series)),
                n_unique=int(series.nunique(dropna=True)),
                n_missing=int(series.isna().sum()),
                dataset_description=dataset_description,
            )
        )

    return DatasetMetadata(
        dataset_id=dataset_id,
        dataset_description=dataset_description,
        variables=variables,
    )

