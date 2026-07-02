from __future__ import annotations

import logging
from typing import Dict

import pandas as pd

from .suggestions import (
    apply_suggested_actions_with_policy,
    make_generalization_policy,
    suggest_action_with_context,
)


def compute_risk_metrics(df: pd.DataFrame, classifications: Dict[str, str]) -> Dict[str, Dict[str, float]]:
    """
    Compute simple risk metrics for identifier and quasi-identifier columns.
    Metrics:
      - min_count: minimum value count
      - singleton_share: share of rows that are singletons
      - distinct_ratio: distinct values / total rows
    """
    risk: Dict[str, Dict[str, float]] = {}
    total_rows = len(df)
    for col, label in classifications.items():
        if label not in {"quasi_identifier", "identifier"} or col not in df.columns:
            continue
        counts = df[col].value_counts(dropna=False)
        if counts.empty:
            risk[col] = {"min_count": 0, "singleton_share": 0.0, "distinct_ratio": 0.0}
            continue
        min_count = int(counts.min())
        singleton_share = float(counts[counts == 1].sum() / total_rows) if total_rows else 0.0
        distinct_ratio = float(len(counts) / total_rows) if total_rows else 0.0
        risk[col] = {
            "min_count": min_count,
            "singleton_share": round(singleton_share, 4),
            "distinct_ratio": round(distinct_ratio, 4),
        }
        logging.debug("Risk for '%s': %s", col, risk[col])
    return risk


def risk_level(min_count: int | None, singleton_share: float | None) -> str:
    """Return simple risk level string."""
    if min_count is None or singleton_share is None:
        return "unknown"
    if min_count <= 1 or singleton_share > 0.2:
        return "high"
    if min_count <= 2 or singleton_share > 0.1:
        return "medium"
    return "low"


def evaluate_k_anonymity(df: pd.DataFrame, qi_columns: list[str], k: int) -> dict:
    """
    Evaluate k-anonymity for a set of quasi-identifier columns.
    Returns summary and group counts dataframe.
    """
    if not qi_columns:
        return {"k": k, "satisfied": True, "message": "No quasi-identifiers selected.", "groups": pd.DataFrame()}

    group_counts = df[qi_columns].value_counts(dropna=False).reset_index(name="count")
    failing = group_counts[group_counts["count"] < k]
    total_groups = len(group_counts)
    fail_share = len(failing) / total_groups if total_groups else 0.0

    return {
        "k": k,
        "satisfied": len(failing) == 0,
        "message": f"{len(failing)} of {total_groups} groups violate k (k={k})." if total_groups else "No groups found.",
        "groups": group_counts,
        "failing_groups": failing,
        "fail_share": fail_share,
    }


def evaluate_l_diversity(df: pd.DataFrame, qi_columns: list[str], sensitive_col: str | None, l: int) -> dict:
    """
    Evaluate l-diversity for one sensitive column within QI groups.
    Returns summary and diversity dataframe.
    """
    if not sensitive_col:
        return {"l": l, "satisfied": True, "message": "No sensitive variable selected.", "diversity": pd.DataFrame()}
    if not qi_columns:
        return {
            "l": l,
            "satisfied": True,
            "message": "No quasi-identifiers selected; l-diversity not evaluated.",
            "diversity": pd.DataFrame(),
        }

    group_div = (
        df.groupby(qi_columns)[sensitive_col]
        .nunique(dropna=True)
        .reset_index(name="sensitive_unique")
        .sort_values(by="sensitive_unique")
    )
    failing = group_div[group_div["sensitive_unique"] < l]
    total_groups = len(group_div)
    fail_share = len(failing) / total_groups if total_groups else 0.0

    return {
        "l": l,
        "satisfied": len(failing) == 0,
        "message": f"{len(failing)} of {total_groups} groups violate l (l={l})." if total_groups else "No groups found.",
        "diversity": group_div,
        "failing_groups": failing,
        "fail_share": fail_share,
    }


def _suppression_enforcement(
    df: pd.DataFrame,
    qi_columns: list[str],
    sensitive_col: str | None,
    k: int | None = None,
    l: int | None = None,
) -> pd.DataFrame:
    """Suppression-based enforcement by dropping violating rows."""
    if not qi_columns:
        return df.copy()

    working_df = df.copy()
    mask = pd.Series([True] * len(working_df), index=working_df.index)

    if k is not None:
        group_counts = working_df[qi_columns].value_counts(dropna=False)
        failing_keys = group_counts[group_counts < k].index
        if len(failing_keys):
            failing_mask = working_df[qi_columns].apply(tuple, axis=1).isin(failing_keys)
            mask &= ~failing_mask

    if l is not None and sensitive_col:
        diversity = (
            working_df.groupby(qi_columns)[sensitive_col]
            .nunique(dropna=True)
            .reset_index(name="sensitive_unique")
        )
        failing_keys = diversity[diversity["sensitive_unique"] < l][qi_columns].apply(tuple, axis=1)
        if len(failing_keys):
            failing_mask = working_df[qi_columns].apply(tuple, axis=1).isin(set(failing_keys))
            mask &= ~failing_mask

    return working_df[mask].copy()


def _mask_rare_values_to_other(
    df: pd.DataFrame,
    qi_columns: list[str],
    k: int | None,
) -> pd.DataFrame:
    """Optional step to reduce rare categories before row suppression."""
    if not qi_columns or k is None or k <= 1:
        return df.copy()

    threshold = max(2, int(k))
    working = df.copy()
    for col in qi_columns:
        if col not in working.columns:
            continue
        series = working[col]
        if pd.api.types.is_numeric_dtype(series):
            # Numeric values are handled by binning/generalization, not by 'other'.
            continue
        counts = series.fillna("__nan__").value_counts(dropna=False)
        rare_values = set(counts[counts < threshold].index.astype(str))
        if not rare_values:
            continue
        text = working[col].astype(str)
        working[col] = text.where(~text.isin(rare_values), other="other")
        logging.info("Masked %d rare values to 'other' in '%s' (k=%s)", len(rare_values), col, k)

    return working


def enforce_constraints(
    df: pd.DataFrame,
    qi_columns: list[str],
    sensitive_col: str | None,
    k: int | None = None,
    l: int | None = None,
) -> pd.DataFrame:
    """Enforce k/l using adaptive generalization + suppression."""
    details = enforce_constraints_with_details(df, qi_columns, sensitive_col, k=k, l=l)
    return details["dataframe"]


def _build_qi_suggestions(
    df: pd.DataFrame,
    qi_columns: list[str],
    policy_mode: str,
    policy_kwargs: dict | None = None,
) -> dict[str, str]:
    policy = make_generalization_policy(policy_mode, **(policy_kwargs or {}))
    suggestions: dict[str, str] = {}
    for col in qi_columns:
        if col not in df.columns:
            continue
        suggestions[col] = suggest_action_with_context(
            col_name=col,
            classification="quasi_identifier",
            risk={},
            series=df[col],
            profile=None,
            ml_enabled=True,
            multi_label_possible=False,
            policy=policy,
        )
    return suggestions


def _is_satisfied(df: pd.DataFrame, qi_columns: list[str], sensitive_col: str | None, k: int | None, l: int | None) -> bool:
    if len(df) == 0 and (k is not None or (l is not None and sensitive_col)):
        return False
    k_ok = True
    l_ok = True
    if k is not None:
        k_ok = bool(evaluate_k_anonymity(df, qi_columns, k).get("satisfied", False))
    if l is not None and sensitive_col:
        l_ok = bool(evaluate_l_diversity(df, qi_columns, sensitive_col, l).get("satisfied", False))
    return bool(k_ok and l_ok)


def enforce_constraints_with_details(
    df: pd.DataFrame,
    qi_columns: list[str],
    sensitive_col: str | None,
    k: int | None = None,
    l: int | None = None,
) -> dict:
    """
    Adaptive enforcement:
      1) Try progressively stronger generalization policies on QIs
      2) Apply rare-category masking to "other"
      3) Apply local suppression only as a last resort
      4) Return the best result and diagnostics
    """
    if not qi_columns:
        return {
            "dataframe": df.copy(),
            "satisfied": True,
            "strategy": "no_qi_columns",
            "kept_rows": len(df),
            "removed_rows": 0,
        }

    qi_cols = [c for c in qi_columns if c in df.columns]
    if not qi_cols:
        return {
            "dataframe": df.copy(),
            "satisfied": True,
            "strategy": "no_qi_columns_in_dataframe",
            "kept_rows": len(df),
            "removed_rows": 0,
        }

    policy_steps: list[tuple[str, dict]] = [
        ("recommended", {}),
        ("custom", {"age_group_step": 10, "zip_prefix_len": 2, "datetime_granularity": "year", "numeric_method": "equal_width", "numeric_bucket_count": 8, "text_keep_top": 4}),
        ("custom", {"age_group_step": 15, "zip_prefix_len": 2, "datetime_granularity": "year", "numeric_method": "equal_width", "numeric_bucket_count": 6, "text_keep_top": 2}),
        ("custom", {"age_group_step": 20, "zip_prefix_len": 1, "datetime_granularity": "year", "numeric_method": "round_to_10", "numeric_bucket_count": 4, "text_keep_top": 0}),
    ]

    stages: list[dict] = []
    best_df = df.copy()
    best_kept = len(best_df)
    best_satisfied = _is_satisfied(best_df, qi_cols, sensitive_col, k, l)
    best_strategy = "no_generalization_no_suppression"

    stages.append(
        {
            "step": "baseline",
            "strategy": "no_generalization",
            "satisfied": best_satisfied,
            "kept_rows": len(best_df),
            "removed_rows": 0,
        }
    )
    if best_satisfied:
        logging.info("Adaptive enforcement baseline already satisfies constraints.")
        return {
            "dataframe": best_df,
            "satisfied": True,
            "strategy": best_strategy,
            "kept_rows": len(best_df),
            "removed_rows": 0,
            "stages": stages,
        }

    # 1) Try generalization policies first.
    for idx, (mode, kwargs) in enumerate(policy_steps, start=1):
        suggestions = _build_qi_suggestions(df, qi_cols, policy_mode=mode, policy_kwargs=kwargs)
        policy = make_generalization_policy(mode, **kwargs)
        generalized = apply_suggested_actions_with_policy(df, suggestions, policy=policy)
        generalized_qis = [c for c in qi_cols if c in generalized.columns]
        sat_generalization = _is_satisfied(generalized, generalized_qis, sensitive_col, k, l)
        kept_generalization = len(generalized)

        stages.append(
            {
                "step": f"policy_{idx}_{mode}",
                "strategy": f"generalization_{mode}",
                "satisfied": sat_generalization,
                "kept_rows": kept_generalization,
                "removed_rows": len(df) - kept_generalization,
            }
        )

        logging.info(
            "Adaptive enforcement generalization step=%s satisfied=%s",
            f"policy_{idx}_{mode}",
            sat_generalization,
        )
        if sat_generalization:
            return {
                "dataframe": generalized,
                "satisfied": True,
                "strategy": f"policy_{idx}_{mode}",
                "kept_rows": kept_generalization,
                "removed_rows": len(df) - kept_generalization,
                "stages": stages,
            }

        # 2) Apply rare-category masking as non-suppressive utility-preserving step.
        masked = _mask_rare_values_to_other(generalized, generalized_qis, k)
        sat_masked = _is_satisfied(masked, generalized_qis, sensitive_col, k, l)
        kept_masked = len(masked)
        stages.append(
            {
                "step": f"policy_{idx}_{mode}_rare_to_other",
                "strategy": f"generalization_{mode}_plus_rare_value_masking",
                "satisfied": sat_masked,
                "kept_rows": kept_masked,
                "removed_rows": len(df) - kept_masked,
            }
        )
        if sat_masked:
            return {
                "dataframe": masked,
                "satisfied": True,
                "strategy": f"policy_{idx}_{mode}_plus_rare_value_masking",
                "kept_rows": kept_masked,
                "removed_rows": len(df) - kept_masked,
                "stages": stages,
            }

        # 3) As last resort, suppress violating rows.
        candidate = _suppression_enforcement(masked, generalized_qis, sensitive_col, k=k, l=l)
        sat = _is_satisfied(candidate, [c for c in generalized_qis if c in candidate.columns], sensitive_col, k, l)
        kept = len(candidate)
        strategy = f"policy_{idx}_{mode}_suppression"
        stages.append(
            {
                "step": strategy,
                "strategy": strategy,
                "satisfied": sat,
                "kept_rows": kept,
                "removed_rows": len(df) - kept,
            }
        )
        logging.info(
            "Adaptive enforcement step=%s kept=%d satisfied=%s",
            strategy,
            kept,
            sat,
        )

        if sat:
            return {
                "dataframe": candidate,
                "satisfied": True,
                "strategy": strategy,
                "kept_rows": kept,
                "removed_rows": len(df) - kept,
                "stages": stages,
            }

        if kept > best_kept:
            best_df = candidate
            best_kept = kept
            best_strategy = strategy
            best_satisfied = sat

    return {
        "dataframe": best_df,
        "satisfied": bool(best_satisfied),
        "strategy": best_strategy,
        "kept_rows": len(best_df),
        "removed_rows": len(df) - len(best_df),
        "stages": stages,
    }
