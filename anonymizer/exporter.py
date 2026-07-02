import logging
import os
from typing import Dict, List, Tuple

import pandas as pd


def build_metadata_df(
    profiles: List[dict],
    classifications: Dict[str, str],
    risk_metrics: Dict[str, Dict[str, float]],
    suggestions: Dict[str, str],
    confidences: Dict[str, float] | None = None,
    risk_levels: Dict[str, str] | None = None,
) -> pd.DataFrame:
    """Combine profiling, classification, risk, and suggestions into a DataFrame."""
    rows: List[dict] = []
    for profile in profiles:
        col = profile.get("column")
        row = {**profile}
        row["classification"] = classifications.get(col, "unknown_or_free_text")
        row["suggested_action"] = suggestions.get(col, "keep_as_is")
        row["confidence"] = round(confidences.get(col, 0.5), 2) if confidences else None
        row["risk_level"] = risk_levels.get(col, "unknown") if risk_levels else None
        # risk values flat (no prefix) to match spec
        for key, value in risk_metrics.get(col, {}).items():
            row[key] = value
        rows.append(row)
    return pd.DataFrame(rows)


def export_metadata(metadata_df: pd.DataFrame, output_dir: str) -> Tuple[pd.DataFrame, str]:
    """Write columns_metadata.csv."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "columns_metadata.csv")
    metadata_df.to_csv(path, index=False)
    logging.info("Wrote column metadata to %s", path)
    return metadata_df, path


def export_preview(preview_df: pd.DataFrame, output_dir: str) -> str:
    """Write transformed preview to CSV."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "transformed_preview.csv")
    preview_df.to_csv(path, index=False)
    logging.info("Wrote transformed preview to %s", path)
    return path
