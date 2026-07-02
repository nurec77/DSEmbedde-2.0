import logging
from typing import Any, Dict, List

import pandas as pd


def _sample_values(series: pd.Series, limit: int = 3) -> str:
    """Return a small comma-separated sample of non-null unique values."""
    samples = list(series.dropna().astype(str).unique())[:limit]
    return ", ".join(samples)


def profile_dataframe(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Compute simple column-level profiling metrics."""
    profiles: List[Dict[str, Any]] = []
    total_rows = len(df)
    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        n_missing = int(series.isna().sum())
        n_unique = int(non_null.nunique())
        pct_missing = (n_missing / total_rows * 100) if total_rows else 0
        profile: Dict[str, Any] = {
            "column": col,
            "dtype": str(series.dtype),
            "n_total": total_rows,
            "n_unique": n_unique,
            "n_missing": n_missing,
            "pct_missing": round(pct_missing, 2),
            "sample_values": _sample_values(series),
        }

        if pd.api.types.is_numeric_dtype(series):
            profile.update(
                {
                    "min": float(non_null.min()) if not non_null.empty else None,
                    "max": float(non_null.max()) if not non_null.empty else None,
                    "mean": float(non_null.mean()) if not non_null.empty else None,
                }
            )
        elif pd.api.types.is_datetime64_any_dtype(series):
            profile.update(
                {
                    "min": str(non_null.min()) if not non_null.empty else None,
                    "max": str(non_null.max()) if not non_null.empty else None,
                }
            )
        else:
            lengths = non_null.astype(str).str.len()
            profile.update(
                {
                    "avg_length": float(lengths.mean()) if not lengths.empty else None,
                    "max_length": int(lengths.max()) if not lengths.empty else None,
                    "min_length": int(lengths.min()) if not lengths.empty else None,
                    "most_common": non_null.mode().iloc[0] if not non_null.empty else None,
                }
            )

        profiles.append(profile)

    logging.info("Profiled %d columns", len(profiles))
    return profiles
