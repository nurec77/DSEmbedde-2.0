from __future__ import annotations

from io import BytesIO
from typing import List, Tuple

import pandas as pd

from .schemas import DatasetColumnProfile


def _sample_values(series: pd.Series, limit: int = 5) -> List[str]:
    vals = series.dropna().astype(str).unique().tolist()[:limit]
    return vals


def parse_dataset_bytes(file_bytes: bytes, filename: str, sep: str = ",", encoding: str = "utf-8-sig") -> Tuple[pd.DataFrame, List[DatasetColumnProfile]]:
    df = pd.read_csv(BytesIO(file_bytes), sep=sep, encoding=encoding)
    profiles: List[DatasetColumnProfile] = []
    n_total = len(df)
    for col in df.columns:
        s = df[col]
        profiles.append(
            DatasetColumnProfile(
                variable_name=str(col),
                inferred_dtype=str(s.dtype),
                n_total=n_total,
                missing_rate=float(s.isna().mean()) if n_total else 0.0,
                unique_count=int(s.nunique(dropna=True)),
                sample_values=_sample_values(s),
            )
        )
    return df, profiles

