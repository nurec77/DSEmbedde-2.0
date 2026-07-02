import logging
import re
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd


EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_REGEX = re.compile(r"^[\d\+\-\(\)\s]{7,}$")
ZIP_REGEX = re.compile(r"^\d{4,5}$")


@dataclass(frozen=True)
class GeneralizationPolicy:
    age_group_step: int = 10
    zip_prefix_len: int = 3
    datetime_granularity: str = "month"  # month|year
    numeric_method: str = "quantile"  # quantile|equal_width|round_to_10
    numeric_bucket_count: int = 10
    text_keep_top: int = 5


def make_generalization_policy(
    mode: str = "recommended",
    age_group_step: int = 10,
    zip_prefix_len: int = 3,
    datetime_granularity: str = "month",
    numeric_method: str = "quantile",
    numeric_bucket_count: int = 10,
    text_keep_top: int = 5,
) -> GeneralizationPolicy:
    """Build a validated policy from a preset or custom settings."""
    mode_l = str(mode).lower().strip()
    if mode_l == "strict":
        return GeneralizationPolicy(
            age_group_step=5,
            zip_prefix_len=2,
            datetime_granularity="year",
            numeric_method="equal_width",
            numeric_bucket_count=6,
            text_keep_top=4,
        )
    if mode_l == "recommended":
        return GeneralizationPolicy()

    # custom
    return GeneralizationPolicy(
        age_group_step=max(1, int(age_group_step)),
        zip_prefix_len=max(1, min(5, int(zip_prefix_len))),
        datetime_granularity="year" if str(datetime_granularity).lower() == "year" else "month",
        numeric_method=(
            str(numeric_method).lower()
            if str(numeric_method).lower() in {"quantile", "equal_width", "round_to_10"}
            else "quantile"
        ),
        numeric_bucket_count=max(2, int(numeric_bucket_count)),
        text_keep_top=max(0, int(text_keep_top)),
    )


def _generalize_age(series: pd.Series, step: int = 10) -> pd.Series:
    """Generalize ages into fixed-size buckets."""
    step = max(1, int(step))
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.dropna().empty:
        return pd.Series(["nan"] * len(series), index=series.index)

    min_age = int(numeric.min(skipna=True))
    max_age = int(numeric.max(skipna=True))
    if min_age == max_age:
        return pd.Series([f"{min_age}-{min_age}"] * len(series), index=series.index)

    start = (min_age // step) * step
    end = ((max_age // step) + 2) * step
    bins = list(range(start, end + 1, step))
    if len(bins) < 2:
        bins = [start, start + step, start + 2 * step]

    labels: list[str] = []
    for idx in range(len(bins) - 1):
        bin_start = int(bins[idx])
        bin_end = int(bins[idx + 1]) - 1
        labels.append(f"{bin_start}-{bin_end}")

    return pd.cut(numeric, bins=bins, labels=labels, right=False).astype(str)


def _generalize_zip(series: pd.Series, prefix: int = 3) -> pd.Series:
    text = series.fillna("").astype(str)
    suffix = "*" * max(0, 5 - prefix)
    return text.str.slice(0, prefix) + suffix


def _generalize_datetime(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    return parsed.dt.to_period("M").astype(str)


def _generalize_datetime_year(series: pd.Series) -> pd.Series:
    # If values already look like explicit calendar years (e.g. 1942, 2001),
    # keep them as years instead of interpreting integers as Unix timestamps.
    numeric = pd.to_numeric(series, errors="coerce")
    year_like_mask = numeric.between(1900, 2100, inclusive="both")
    if bool(year_like_mask.notna().any()) and float(year_like_mask.fillna(False).mean()) >= 0.7:
        out = numeric.round().astype("Int64").astype(str)
        out = out.where(~numeric.isna(), other="nan")
        return out

    parsed = pd.to_datetime(series, errors="coerce")
    return parsed.dt.year.astype("Int64").astype(str)


def _generalize_year_group(series: pd.Series, step: int = 10) -> pd.Series:
    """Generalize explicit years into fixed-size year ranges (e.g., 1990-1999)."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.dropna().empty:
        return pd.Series(["nan"] * len(series), index=series.index)
    years = numeric.round().astype("Int64")

    def _bucket(y):
        if pd.isna(y):
            return "nan"
        start = int(y // step) * step
        end = start + step - 1
        return f"{start}-{end}"

    return years.apply(_bucket)


def _generalize_numeric(series: pd.Series) -> pd.Series:
    return _generalize_numeric_with_method(series, method="quantile", bucket_count=10)


def _format_bucket_edge(value: float) -> str:
    """Format bucket edges without collapsing distinct decimals into duplicate labels."""
    if pd.isna(value):
        return "nan"
    if float(value).is_integer():
        return str(int(value))
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


def _bucket_labels(edges: list[float]) -> list[str]:
    """Create readable, unique interval labels for pd.cut."""
    labels: list[str] = []
    seen: dict[str, int] = {}
    for idx in range(len(edges) - 1):
        label = f"{_format_bucket_edge(edges[idx])}-{_format_bucket_edge(edges[idx + 1])}"
        if label in seen:
            seen[label] += 1
            label = f"{label} #{seen[label]}"
        else:
            seen[label] = 1
        labels.append(label)
    return labels


def _generalize_numeric_with_method(
    series: pd.Series,
    method: str = "quantile",
    bucket_count: int = 10,
) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if method == "round_to_10":
        binned = (numeric / 10).round() * 10
        return binned.astype("Int64").astype(str)

    if method == "equal_width":
        finite = numeric.dropna()
        if finite.empty:
            return pd.Series(["nan"] * len(series), index=series.index)
        n_bins = max(2, min(int(bucket_count), 20))
        min_v, max_v = float(finite.min()), float(finite.max())
        if min_v == max_v:
            return numeric.fillna(min_v).astype(float).round(2).astype(str)
        edges = [min_v + i * (max_v - min_v) / n_bins for i in range(n_bins + 1)]
        labels = _bucket_labels(edges)
        return pd.cut(numeric, bins=edges, labels=labels, include_lowest=True).astype(str)

    # quantile buckets (default)
    n_bins = max(2, min(int(bucket_count), 20))
    quantiles = [i / n_bins for i in range(n_bins + 1)]
    q = numeric.quantile(quantiles)
    bins = sorted(q.unique())
    if len(bins) < 3:
        binned = (numeric / 10).round() * 10
        return binned.astype("Int64").astype(str)
    labels = _bucket_labels([float(b) for b in bins])
    return pd.cut(numeric, bins=bins, labels=labels, include_lowest=True).astype(str)


def _generalize_text(series: pd.Series, keep_top: int = 5) -> pd.Series:
    """Group frequent values and map less frequent values to 'other'."""
    text = series.fillna("").astype(str).str.strip()
    top = text.value_counts().nlargest(keep_top).index
    return text.where(text.isin(top), other="other")


def suggest_action(col_name: str, classification: str, risk: Dict[str, float]) -> str:
    """Return a human-readable suggested action for the column."""
    lower = col_name.lower()
    singleton_share = risk.get("singleton_share", 0.0) if risk else 0.0
    parts: list[str] = []

    if classification == "identifier":
        parts.append("remove_column")
    elif classification == "sensitive":
        parts.append("keep_but_protect_with_l_diversity_in_later_step")
    elif classification == "quasi_identifier":
        if any(key in lower for key in ["age", "alter"]):
            parts.append("generalize_to: age_group_10")
        elif any(key in lower for key in ["plz", "postleitzahl", "zip"]):
            parts.append("generalize_to: 3digit_prefix")
        else:
            parts.append("generalize_or_bucketize")
    else:
        parts.append("keep_as_is")

    if singleton_share > 0.2:
        parts.append("high_singleton_share: consider stronger generalization or suppression")

    return "; ".join(parts)


def _series_match_share(series: pd.Series, pattern: re.Pattern) -> float:
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return 0.0
    return float(non_null.str.fullmatch(pattern).mean())


def _looks_age_value_distribution(series: pd.Series) -> bool:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return False
    if (numeric < 0).mean() > 0.05:
        return False
    # most human ages are in a moderate range; allow some outliers
    return bool(((numeric >= 0) & (numeric <= 120)).mean() >= 0.8)


def _looks_datetime_values(series: pd.Series) -> bool:
    text = series.dropna().astype(str).str.strip()
    if text.empty:
        return False
    # only attempt datetime parsing if strings look date-like
    date_like = text.str.contains(r"[-/:T]", regex=True).mean()
    if date_like < 0.4:
        return False
    parsed = pd.to_datetime(text, errors="coerce")
    return bool(parsed.notna().mean() >= 0.7)


def _looks_year_value_distribution(series: pd.Series) -> bool:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return False
    return bool(((numeric >= 1900) & (numeric <= 2100)).mean() >= 0.8)


def suggest_action_with_context(
    col_name: str,
    classification: str,
    risk: Dict[str, float],
    series: pd.Series,
    profile: dict | None = None,
    ml_enabled: bool = False,
    multi_label_possible: bool = False,
    policy: GeneralizationPolicy | None = None,
) -> str:
    """
    Enhanced suggestion logic that can use observed values.
    If ml_enabled is True, value signals are used more assertively.
    """
    policy = policy or make_generalization_policy("recommended")
    base_action = suggest_action(col_name, classification, risk)
    if classification not in {"quasi_identifier", "identifier", "sensitive", "insensitive"}:
        return base_action

    lower = str(col_name).lower()
    signal_notes: list[str] = []

    email_share = _series_match_share(series, EMAIL_REGEX)
    phone_share = _series_match_share(series, PHONE_REGEX)
    zip_share = _series_match_share(series, ZIP_REGEX)
    age_like = _looks_age_value_distribution(series)
    year_like = _looks_year_value_distribution(series)
    datetime_like = _looks_datetime_values(series)

    if classification == "identifier":
        if email_share >= 0.4:
            signal_notes.append("value_evidence: email_pattern")
        if phone_share >= 0.4:
            signal_notes.append("value_evidence: phone_pattern")
        return base_action + ("; " + "; ".join(signal_notes) if signal_notes else "")

    if classification == "sensitive" and multi_label_possible:
        # sensitive + quasi-like behavior: keep sensitive protection and add generalization
        action = "keep_but_protect_with_l_diversity_in_later_step; generalize_or_bucketize"
        if _looks_age_value_distribution(series):
            action = f"keep_but_protect_with_l_diversity_in_later_step; generalize_to: age_group_{policy.age_group_step}"
            signal_notes.append("value_evidence: age_like_distribution")
        elif _series_match_share(series, ZIP_REGEX) >= 0.6:
            action = f"keep_but_protect_with_l_diversity_in_later_step; generalize_to: {policy.zip_prefix_len}digit_prefix"
            signal_notes.append("value_evidence: postal_code_pattern")
        if signal_notes:
            action += "; " + "; ".join(signal_notes)
        return action

    if classification == "insensitive" and multi_label_possible:
        classification = "quasi_identifier"

    # quasi_identifier branch: choose precise generalization by values
    if any(k in lower for k in ["birth_year", "geburtsjahr", "year_of_birth", "year"]) or year_like:
        action = f"generalize_to: year_group_{policy.age_group_step}"
        signal_notes.append("value_evidence: year_like_distribution" if year_like else "name_evidence: year_keyword")
    elif any(k in lower for k in ["age", "alter"]) or (ml_enabled and age_like):
        action = f"generalize_to: age_group_{policy.age_group_step}"
        signal_notes.append("value_evidence: age_like_distribution" if age_like else "name_evidence: age_keyword")
    elif any(k in lower for k in ["plz", "postleitzahl", "zip"]) or (
        ml_enabled and zip_share >= 0.6 and not year_like and "year" not in lower and "birth" not in lower
    ):
        action = f"generalize_to: {policy.zip_prefix_len}digit_prefix"
        signal_notes.append("value_evidence: postal_code_pattern" if zip_share >= 0.6 else "name_evidence: zip_keyword")
    elif datetime_like:
        action = f"generalize_to: {policy.datetime_granularity}"
        signal_notes.append("value_evidence: datetime_pattern")
    elif pd.api.types.is_numeric_dtype(series):
        action = "generalize_or_bucketize"
        signal_notes.append("value_evidence: numeric_distribution")
    else:
        # strong ML mode: use value distribution for text grouping
        nunique = int(series.nunique(dropna=True))
        n = len(series)
        uniq_ratio = float(nunique / n) if n else 0.0
        action = "generalize_or_bucketize"
        if ml_enabled and uniq_ratio > 0.5:
            signal_notes.append("value_evidence: high_text_uniqueness")

    singleton_share = risk.get("singleton_share", 0.0) if risk else 0.0
    if singleton_share > 0.2:
        action += "; high_singleton_share: consider stronger generalization or suppression"
    if signal_notes:
        action += "; " + "; ".join(signal_notes)
    return action


def suggest_actions_from_metadata_row(row: dict) -> str:
    """Convenience wrapper to derive suggestion from a metadata row."""
    return suggest_action(
        col_name=row.get("column", ""),
        classification=row.get("classification", ""),
        risk={"singleton_share": row.get("singleton_share", 0.0)},
    )


def apply_suggested_actions(df: pd.DataFrame, suggestions: Dict[str, str]) -> pd.DataFrame:
    """
    Apply simple anonymization actions based on suggested_action strings.
    Actions:
      - remove_column
      - generalize_to: age_group_10
      - generalize_to: 3digit_prefix
      - generalize_or_bucketize
      - keep_as_is / keep_but_protect...
    """
    return apply_suggested_actions_with_policy(df, suggestions, policy=make_generalization_policy("recommended"))


def apply_suggested_actions_with_policy(
    df: pd.DataFrame,
    suggestions: Dict[str, str],
    policy: GeneralizationPolicy | None = None,
) -> pd.DataFrame:
    """Apply suggested actions using a configurable generalization policy."""
    anon_df = df.copy()
    policy = policy or make_generalization_policy("recommended")
    for col, action in suggestions.items():
        if col not in anon_df.columns:
            continue
        action_lower = action.lower()
        if "remove_column" in action_lower:
            anon_df = anon_df.drop(columns=[col])
            continue
        age_match = re.search(r"age_group_(\d+)", action_lower)
        if age_match:
            step = int(age_match.group(1))
            anon_df[col] = _generalize_age(anon_df[col], step=step)
            continue
        if "generalize_to: age_group" in action_lower:
            anon_df[col] = _generalize_age(anon_df[col], step=policy.age_group_step)
            continue
        zip_match = re.search(r"(\d+)digit_prefix", action_lower)
        if zip_match:
            prefix = int(zip_match.group(1))
            anon_df[col] = _generalize_zip(anon_df[col], prefix=prefix)
            continue
        if "digit_prefix" in action_lower:
            anon_df[col] = _generalize_zip(anon_df[col], prefix=policy.zip_prefix_len)
            continue
        year_group_match = re.search(r"year_group_(\d+)", action_lower)
        if year_group_match:
            step = int(year_group_match.group(1))
            anon_df[col] = _generalize_year_group(anon_df[col], step=step)
            continue
        if "generalize_to: year" in action_lower:
            anon_df[col] = _generalize_datetime_year(anon_df[col])
            continue
        if "generalize_to: month" in action_lower:
            anon_df[col] = _generalize_datetime(anon_df[col])
            continue
        if "generalize_or_bucketize" in action_lower:
            if pd.api.types.is_numeric_dtype(anon_df[col]):
                anon_df[col] = _generalize_numeric_with_method(
                    anon_df[col],
                    method=policy.numeric_method,
                    bucket_count=policy.numeric_bucket_count,
                )
            else:
                anon_df[col] = _generalize_text(anon_df[col], keep_top=policy.text_keep_top)
            continue
    return anon_df


def apply_strict_actions(df: pd.DataFrame, classifications: Dict[str, str]) -> pd.DataFrame:
    """
    Strict preset:
      - remove identifiers
      - quasi-identifiers: stronger generalization
      - sensitive: masked
    """
    anon_df = df.copy()
    for col, label in classifications.items():
        if col not in anon_df.columns:
            continue
        lower = str(col).lower()
        if label == "identifier":
            anon_df = anon_df.drop(columns=[col])
        elif label == "sensitive":
            anon_df[col] = anon_df[col].apply(lambda x: "[masked]" if pd.notna(x) else x)
        elif label == "quasi_identifier":
            if any(key in lower for key in ["age", "alter"]):
                anon_df[col] = _generalize_age(anon_df[col], step=5)
            elif any(key in lower for key in ["plz", "postleitzahl", "zip"]):
                anon_df[col] = _generalize_zip(anon_df[col], prefix=2)
            elif pd.api.types.is_datetime64_any_dtype(anon_df[col]):
                anon_df[col] = _generalize_datetime_year(anon_df[col])
            elif pd.api.types.is_numeric_dtype(anon_df[col]):
                anon_df[col] = _generalize_numeric(anon_df[col])
            else:
                anon_df[col] = _generalize_text(anon_df[col], keep_top=4)
    return anon_df


def build_preview(
    df: pd.DataFrame,
    classifications: Dict[str, str],
    profiles: List[dict],
    max_rows: int = 20,
) -> pd.DataFrame:
    """Return a lightly generalized preview dataframe."""
    preview = df.copy()
    profile_map = {p.get("column"): p for p in profiles}

    for col, label in classifications.items():
        _ = profile_map.get(col, {})
        lower = str(col).lower()
        if label == "identifier":
            preview[col] = preview[col].apply(lambda x: "[redacted]" if pd.notna(x) else x)
        elif label == "sensitive":
            preview[col] = preview[col].apply(lambda x: "[masked]" if pd.notna(x) else x)
        elif label == "quasi_identifier":
            if any(key in lower for key in ["age", "alter"]):
                preview[f"{col}_age_group_10"] = _generalize_age(preview[col], step=10)
                preview[col] = _generalize_age(preview[col], step=10)
            elif any(key in lower for key in ["plz", "postleitzahl", "zip"]):
                preview[f"{col}_3digit"] = _generalize_zip(preview[col], prefix=3)
                preview[col] = _generalize_zip(preview[col], prefix=3)
            elif pd.api.types.is_datetime64_any_dtype(preview[col]):
                preview[col] = _generalize_datetime(preview[col])
            elif pd.api.types.is_numeric_dtype(preview[col]):
                preview[col] = _generalize_numeric(preview[col])
            else:
                preview[col] = _generalize_text(preview[col], keep_top=5)

    limited = preview.head(max_rows)
    logging.info("Built transformed preview with %d rows", len(limited))
    return limited
