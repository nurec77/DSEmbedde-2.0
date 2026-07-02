#!/usr/bin/env python3
"""
Streamlit UI for anonymization preprocessing.
"""
from pathlib import Path
import logging
import os
import hmac
import re
import time
from typing import Callable

import pandas as pd
import streamlit as st

from anonymizer.classifier import classify_all_columns, is_strict_identifier_column_name, name_hint_category
from anonymizer.assistant_modes import resolve_assistant_mode, should_trigger_gemma
from anonymizer.exporter import build_metadata_df
from anonymizer.llm_client_ollama import classify_and_suggest_with_gemma, detect_ollama, smoke_test_ollama_generation
from anonymizer.profiler import profile_dataframe
from anonymizer.upload.orchestrator import run_upload_pipeline, session_to_dataframe
from anonymizer.risk import (
    compute_risk_metrics,
    enforce_constraints_with_details,
    evaluate_k_anonymity,
    evaluate_l_diversity,
    risk_level,
)
from anonymizer.settings import load_ui_settings
from anonymizer.update_check import is_newer_version, load_update_manifest
from anonymizer.version import __version__
from anonymizer.suggestions import (
    apply_strict_actions,
    apply_suggested_actions_with_policy,
    build_preview,
    make_generalization_policy,
    suggest_action_with_context,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ML_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
GEMMA_SECONDS_PER_VARIABLE = 11
CATEGORY_OPTIONS = ["identifier", "quasi_identifier", "sensitive", "insensitive", "unknown_or_free_text"]
CATEGORY_BADGES = {
    "identifier": "🔴 identifier",
    "quasi_identifier": "🟠 quasi_identifier",
    "sensitive": "🟣 sensitive",
    "insensitive": "🔵 insensitive",
    "unknown_or_free_text": "⚪ uncertain",
}
CATEGORY_OPTIONS_DISPLAY = [CATEGORY_BADGES[c] for c in CATEGORY_OPTIONS]
RISK_LEVEL_ORDER = {"high": 3, "medium": 2, "low": 1, "unknown": 0, None: 0}


def _ollama_generate_timeout() -> float:
    """Configurable timeout for local Ollama generation calls."""
    try:
        return float(os.getenv("OLLAMA_GENERATE_TIMEOUT", "30"))
    except ValueError:
        return 30.0


def _format_duration(seconds: float | int | None) -> str:
    """Format a short user-facing duration."""
    if seconds is None:
        return "estimating..."
    seconds_int = max(0, int(round(float(seconds))))
    if seconds_int < 60:
        return f"{seconds_int}s"
    minutes, rest = divmod(seconds_int, 60)
    return f"{minutes}m {rest}s"


def _estimate_remaining_analysis_time(
    msg: str,
    elapsed: float,
    pct_norm: int,
    estimated_total_seconds: float | None,
) -> str:
    """Estimate remaining analysis time, using variable-count estimates for Gemma scans."""
    gemma_match = re.search(r"Gemma scan:\s*(\d+)\s*/\s*(\d+)", str(msg))
    if gemma_match:
        done = int(gemma_match.group(1))
        total = int(gemma_match.group(2))
        remaining_vars = max(0, total - done)
        return _format_duration(remaining_vars * GEMMA_SECONDS_PER_VARIABLE)

    if estimated_total_seconds is not None:
        return _format_duration(max(0.0, estimated_total_seconds - elapsed))

    if 0 < pct_norm < 100:
        estimated_total = elapsed / (pct_norm / 100)
        return _format_duration(max(0.0, estimated_total - elapsed))

    if pct_norm >= 100:
        return "0s"

    return "estimating..."


def _normalise_action(action: str) -> str:
    """Normalize a suggested action to lowercase text for parsing."""
    return str(action or "").strip().lower()


def _risk_level_score(risk_level_value: str | None) -> int:
    return RISK_LEVEL_ORDER.get(str(risk_level_value or "").lower(), 0)


def _render_styles() -> None:
    st.markdown(
        """
        <style>
          :root {
            --bg-top: #f8fafc;
            --bg-bottom: #eaf1f7;
            --text-main: #0f172a;
            --text-muted: #475569;
            --card-bg: #ffffff;
            --card-border: #dbe4ee;
            --accent: #0ea5e9;
            --accent-soft: #e0f2fe;
          }
          .stApp {
            background: linear-gradient(180deg, var(--bg-top) 0%, var(--bg-bottom) 100%);
            color: var(--text-main);
          }
          .stApp, .stApp * {
            color: var(--text-main) !important;
          }
          [data-testid="stHeader"] {
            background: transparent;
          }
          .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
          [data-testid="stVerticalBlock"] > [style*="flex-direction: column;"] > [data-testid="stVerticalBlock"] {
            background: transparent;
          }
          .metric-box {
            border: 1px solid var(--card-border);
            border-radius: 12px;
            padding: 0.8rem 1rem;
            background: var(--card-bg);
          }
          .small-note { color: var(--text-muted); font-size: 0.9rem; }
          .hover-info {
            font-size: 1.35rem;
            font-weight: 800;
            color: #0369a1 !important;
            cursor: help;
            line-height: 1.1;
          }

          div[data-testid="stExpander"] {
            border: 1px solid var(--card-border) !important;
            border-radius: 12px !important;
            background: var(--card-bg) !important;
          }
          div[data-testid="stExpander"] details,
          div[data-testid="stExpander"] summary {
            background: var(--card-bg) !important;
            color: var(--text-main) !important;
          }
          div[data-testid="stExpander"] details > div {
            background: var(--card-bg) !important;
          }

          [data-testid="stFileUploaderDropzone"] {
            background: #f8fbff !important;
            border: 1.5px dashed #93c5fd !important;
            border-radius: 12px !important;
          }
          [data-testid="stFileUploaderDropzone"] * {
            color: var(--text-main) !important;
          }
          [data-testid="stFileUploader"] > section,
          [data-testid="stFileUploader"] > div {
            background: #f8fbff !important;
            border-radius: 12px !important;
          }
          [data-testid="stFileUploader"] button {
            background: #e0f2fe !important;
            color: #0c4a6e !important;
            border: 1px solid #7dd3fc !important;
          }
          [data-testid="stFileUploaderFile"] {
            background: #f8fbff !important;
            border: 1px solid #bfdbfe !important;
            border-radius: 10px !important;
          }
          [data-testid="stFileUploaderFile"] * {
            color: var(--text-main) !important;
          }

          div[data-baseweb="select"] > div {
            background-color: #ffffff !important;
            color: var(--text-main) !important;
            border: 1px solid var(--card-border) !important;
          }
          div[data-baseweb="popover"],
          div[data-baseweb="popover"] * {
            background-color: #f8fbff !important;
            color: var(--text-main) !important;
          }
          ul[role="listbox"] {
            background: #f8fbff !important;
            border: 1px solid var(--card-border) !important;
          }
          li[role="option"] {
            background: #f8fbff !important;
            color: var(--text-main) !important;
          }
          li[role="option"][aria-selected="true"] {
            background: #e0f2fe !important;
            color: #0c4a6e !important;
          }
          li[role="option"]:hover {
            background: #dbeafe !important;
          }
          div[data-baseweb="input"] input {
            color: var(--text-main) !important;
            background-color: #ffffff !important;
            border: 1px solid var(--card-border) !important;
          }
          .stTextInput label, .stSelectbox label, .stFileUploader label, .stCheckbox label, .stSlider label {
            color: var(--text-main) !important;
          }
          [data-testid="stCheckbox"] {
            background: #e0f2fe !important;
            border: 1px solid #7dd3fc !important;
            border-radius: 10px !important;
            padding: 0.35rem 0.6rem !important;
          }
          [data-testid="stCheckbox"] * {
            color: var(--text-main) !important;
          }
          [data-testid="stCheckbox"] input[type="checkbox"] {
            accent-color: #0ea5e9 !important;
            background-color: #ffffff !important;
            border: 1px solid #38bdf8 !important;
          }
          [data-testid="stCheckbox"] span {
            color: var(--text-main) !important;
          }
          [data-testid="stToggle"] {
            background: #f8fbff !important;
            border: 1px solid #bfdbfe !important;
            border-radius: 12px !important;
            padding: 0.35rem 0.6rem !important;
          }
          [data-testid="stToggle"] [role="switch"],
          [data-testid="stToggle"] [data-baseweb="switch"] {
            border-color: #94a3b8 !important;
            background-image: none !important;
          }
          [data-testid="stToggle"] [role="switch"][aria-checked="true"],
          [data-testid="stToggle"] [data-baseweb="switch"][aria-checked="true"],
          [data-testid="stToggle"] input:checked + div {
            background-color: #0ea5e9 !important;
            border-color: #0284c7 !important;
            background-image: none !important;
          }
          [data-testid="stToggle"] [role="switch"][aria-checked="false"],
          [data-testid="stToggle"] [data-baseweb="switch"][aria-checked="false"] {
            background-color: #cbd5e1 !important;
            border-color: #94a3b8 !important;
            background-image: none !important;
          }
          [data-testid="stToggle"] [role="switch"] > div,
          [data-testid="stToggle"] [data-baseweb="switch"] > div {
            background-color: #ffffff !important;
          }
          [data-testid="stToggle"] input[type="checkbox"] {
            accent-color: #0ea5e9 !important;
          }
          [data-testid="stToggle"] label,
          [data-testid="stToggle"] * {
            color: var(--text-main) !important;
          }
          .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
          }
          .stTabs [data-baseweb="tab"] {
            color: var(--text-main) !important;
            background: #f1f5f9 !important;
            border-radius: 10px !important;
            padding: 0.3rem 0.9rem !important;
          }
          .stTabs [aria-selected="true"] {
            background: var(--accent-soft) !important;
            border: 1px solid #7dd3fc !important;
          }

          .stMarkdown code, .stMarkdown pre, code {
            background: #eaf4ff !important;
            color: #0c4a6e !important;
            border: 1px solid #bfdbfe !important;
            border-radius: 6px !important;
            padding: 0.05rem 0.3rem !important;
          }

          .stButton button, .stDownloadButton button {
            border-radius: 10px !important;
            border: 1px solid #38bdf8 !important;
            background: linear-gradient(180deg, #dbeafe 0%, #bfdbfe 100%) !important;
            color: #0c4a6e !important;
            font-weight: 600 !important;
          }
          .stButton button[kind="primary"] {
            background: linear-gradient(180deg, #0284c7 0%, #0369a1 100%) !important;
            color: #ffffff !important;
            border: none !important;
            box-shadow: 0 6px 16px rgba(2, 132, 199, 0.28) !important;
          }
          .stButton button:hover, .stDownloadButton button:hover {
            border-color: #0ea5e9 !important;
            filter: brightness(0.98);
          }

          [data-testid="stDataFrame"], [data-testid="stDataEditor"], [data-testid="stTable"] {
            background: #ffffff !important;
            border: 1px solid var(--card-border) !important;
            border-radius: 10px !important;
          }
          [data-testid="stDataFrame"] [role="columnheader"],
          [data-testid="stDataFrame"] [role="gridcell"],
          [data-testid="stDataEditor"] [role="columnheader"],
          [data-testid="stDataEditor"] [role="gridcell"],
          [data-testid="stTable"] th,
          [data-testid="stTable"] td {
            background: #ffffff !important;
            color: var(--text-main) !important;
          }
          [data-testid="stDataEditor"] input,
          [data-testid="stDataEditor"] div[data-baseweb="select"] > div {
            background: #f8fbff !important;
            color: var(--text-main) !important;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_classification(df: pd.DataFrame):
    color_map = {
        "identifier": "#fde2e2",
        "quasi_identifier": "#fff0db",
        "sensitive": "#efe3ff",
        "insensitive": "#e8eef4",
        "unknown_or_free_text": "#eef2f7",
    }

    def highlight(val: str) -> str:
        return f"background-color: {color_map.get(val, '#ffffff')}"

    return df.style.applymap(highlight, subset=["classification"])


def _category_badge(category: str) -> str:
    return CATEGORY_BADGES.get(category, "⚪ unknown")


def _display_to_category(display_value: str) -> str:
    for key, val in CATEGORY_BADGES.items():
        if display_value == val:
            return key
    return display_value


def _is_multi_label_possible(col_name: str, classification: str, series: pd.Series) -> bool:
    """
    Mark columns that plausibly belong to multiple classes (e.g., sensitive + quasi-like).
    """
    if classification == "quasi_identifier":
        return False
    lower = str(col_name).lower()
    non_null = series.dropna()
    n = len(series)
    uniq_ratio = float(non_null.nunique(dropna=True) / n) if n else 0.0
    has_qi_name_hint = any(k in lower for k in ["age", "alter", "zip", "plz", "gender", "birth", "region", "city", "income"])
    return bool(has_qi_name_hint or (0.35 <= uniq_ratio <= 0.98))


def _review_priority_indicator(priority: str, needs_review: bool, confidence: float | int | None = None) -> str:
    p = str(priority or "low").lower()
    conf_txt = f"{float(confidence):.2f}" if confidence is not None else "n/a"
    if p == "high":
        return f"🔴 high - Low semantic confidence / ambiguity (confidence={conf_txt})"
    if p == "medium":
        return f"🟡 medium - Human review recommended (confidence={conf_txt})"
    return f"🟢 low - Review not required by confidence threshold (confidence={conf_txt})"


@st.cache_data(ttl=8)
def _derive_transformation_status(
    column: str,
    classification: str,
    action: str | None,
) -> str:
    """Classify how a variable was transformed in the anonymized preview."""
    action_lower = _normalise_action(action)
    if "remove_column" in action_lower:
        return "removed"
    if classification == "identifier":
        return "removed"
    if "generalize_to: age_group" in action_lower or re.search(r"age_group_\d+", action_lower):
        return "generalized"
    if any(token in action_lower for token in ["3digit_prefix", "2digit_prefix", "digit_prefix", "year_group_"]):
        return "generalized"
    if "generalize_to: month" in action_lower or "generalize_to: year" in action_lower:
        return "generalized"
    if "generalize_or_bucketize" in action_lower:
        return "aggregated"
    if "keep_but_protect_with_l_diversity_in_later_step" in action_lower:
        return "masked"
    if "keep_as_is" in action_lower:
        return "unchanged"
    return "unchanged"


def _derive_default_active_checks(
    rows: list[dict],
    row_count: int,
    small_dataset_limit: int = 3,
) -> tuple[dict[str, bool], dict[str, bool]]:
    """Build default active-for-k/l flags, with a small-dataset cap for k keys."""
    active_for_k: dict[str, bool] = {}
    active_for_l: dict[str, bool] = {}

    for row in rows:
        column_name = str(row.get("column_name", ""))
        current_classification = str(row.get("current_classification", "unknown_or_free_text"))
        transformation_status = str(row.get("transformation_status", "unchanged"))

        if current_classification == "quasi_identifier" and transformation_status == "unchanged":
            active_for_k[column_name] = True
        else:
            active_for_k[column_name] = False

        if current_classification == "sensitive" and transformation_status != "removed":
            active_for_l[column_name] = True
            active_for_k[column_name] = False
        else:
            active_for_l[column_name] = False

    if row_count < 100:
        qi_candidates = [
            r
            for r in rows
            if r.get("current_classification") == "quasi_identifier"
            and r.get("transformation_status") == "unchanged"
        ]
        qi_candidates.sort(
            key=lambda item: (
                -_risk_level_score(item.get("risk_level")),
                str(item.get("column_name", "")),
            )
        )
        keep_target = min(small_dataset_limit, len(qi_candidates))
        for row in qi_candidates[keep_target:]:
                active_for_k[str(row.get("column_name", ""))] = False

    return active_for_k, active_for_l


def _sanitize_kl_controls(
    rows: pd.DataFrame,
    active_for_k: dict[str, bool],
    active_for_l: dict[str, bool],
) -> tuple[dict[str, bool], dict[str, bool]]:
    """Keep active flags internally consistent: sensitive vars are not used for k-check."""
    out_k: dict[str, bool] = {}
    out_l: dict[str, bool] = {}

    for _, row in rows.iterrows():
        col = str(row.get("column_name", ""))
        cls = str(row.get("current_classification", "unknown_or_free_text"))
        requested_k = bool(active_for_k.get(col, False))
        requested_l = bool(active_for_l.get(col, False))

        if cls == "sensitive":
            out_k[col] = False
            out_l[col] = bool(requested_l)
        elif cls == "quasi_identifier":
            out_k[col] = bool(requested_k)
            out_l[col] = False if str(row.get("transformation_status", "")) == "removed" else False
        else:
            out_k[col] = False
            out_l[col] = False

    return out_k, out_l


def _build_kl_metadata_rows(
    columns: list[str],
    original_classifications: dict[str, str],
    current_classifications: dict[str, str],
    risk_levels: dict[str, str],
    suggestions: dict[str, str],
    current_df_columns: set[str],
    active_for_k: dict[str, bool],
    active_for_l: dict[str, bool],
) -> pd.DataFrame:
    """Build metadata rows for K/L refinement controls."""
    rows: list[dict] = []
    for col in columns:
        original_classification = str(original_classifications.get(col, "unknown_or_free_text"))
        current_classification = str(current_classifications.get(col, original_classification))
        suggestion = str(suggestions.get(col, "keep_as_is"))
        transformation_status = _derive_transformation_status(col, current_classification, suggestion)

        rows.append(
            {
                "column_name": col,
                "original_column": col,
                "original_classification": original_classification,
                "current_classification": current_classification,
                "transformation_status": transformation_status,
                "risk_level": risk_levels.get(col, "unknown"),
                "active_for_k": bool(active_for_k.get(col, False)),
                "active_for_l": bool(active_for_l.get(col, False)),
                "suggested_action": suggestion,
                "exists_in_suggested_data": col in current_df_columns,
            }
        )
    return pd.DataFrame(rows)


def _extract_kl_summary_text(
    rows_df: pd.DataFrame,
    qi_cols: list[str],
    k_diag: dict,
    l_diags: dict[str, dict],
) -> str:
    used_k = ", ".join(qi_cols) if qi_cols else "(none)"
    excluded = rows_df.loc[
        (rows_df["current_classification"] == "quasi_identifier")
        & (~rows_df["active_for_k"])
        & (rows_df["transformation_status"] != "removed"),
        "column_name",
    ].tolist()
    sensitive_cols = rows_df.loc[
        (rows_df["current_classification"] == "sensitive") & rows_df["active_for_l"],
        "column_name",
    ].tolist()

    k_groups = int(len(k_diag.get("groups", [])) if isinstance(k_diag.get("groups"), pd.DataFrame) else 0)
    k_failing = int(
        len(k_diag.get("failing_groups", [])) if isinstance(k_diag.get("failing_groups"), pd.DataFrame) else 0
    )
    l_groups = 0
    l_failing = 0
    for s_res in (l_diags or {}).values():
        if isinstance(s_res.get("diversity"), pd.DataFrame):
            l_groups += len(s_res.get("diversity"))
            l_failing += len(s_res.get("failing_groups", []))

    lines = [
        f"- Variables used for k-check: {used_k}",
        "- Original quasi-identifiers excluded from active k-check: "
        + (", ".join(excluded) if excluded else "none"),
        "- Sensitive variables used for l-check: "
        + (", ".join(sensitive_cols) if sensitive_cols else "none"),
        f"- k-groups: {k_groups}, violating groups: {k_failing}",
        f"- l-groups checked: {l_groups}, violating groups: {l_failing}",
    ]
    return "\n".join(lines)


@st.cache_data(ttl=8)
def _cached_ollama_status(base_url: str) -> dict:
    return detect_ollama(base_url=base_url, timeout=1.2)


def _evaluate_l_for_all_sensitive(
    df: pd.DataFrame,
    qi_columns: list[str],
    sensitive_columns: list[str],
    l_value: int,
) -> dict[str, dict]:
    return {col: evaluate_l_diversity(df, qi_columns, col, l_value) for col in sensitive_columns}


def _enforce_k_l_all_sensitive(
    df: pd.DataFrame,
    qi_columns: list[str],
    sensitive_columns: list[str],
    k_value: int,
    l_value: int,
) -> tuple[pd.DataFrame, list[dict]]:
    reports: list[dict] = []
    if not sensitive_columns:
        details = enforce_constraints_with_details(df, qi_columns=qi_columns, sensitive_col=None, k=k_value, l=None)
        reports.append({"sensitive_column": None, **details})
        return details["dataframe"], reports

    first_details = enforce_constraints_with_details(
        df,
        qi_columns=qi_columns,
        sensitive_col=sensitive_columns[0],
        k=k_value,
        l=l_value,
    )
    reports.append({"sensitive_column": sensitive_columns[0], **first_details})
    out = first_details["dataframe"]
    for s_col in sensitive_columns[1:]:
        next_details = enforce_constraints_with_details(
            out,
            qi_columns=qi_columns,
            sensitive_col=s_col,
            k=None,
            l=l_value,
        )
        reports.append({"sensitive_column": s_col, **next_details})
        out = next_details["dataframe"]
    return out, reports


def analyze_df(
    df: pd.DataFrame,
    semantic_enabled: bool = False,
    semantic_model: str = DEFAULT_ML_MODEL,
    genai_enabled: bool = False,
    gemma_model: str | None = None,
    ollama_base_url: str = DEFAULT_OLLAMA_URL,
    metadata_confidence_map: dict[str, float] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> dict:
    def _progress(pct: int, msg: str) -> None:
        if progress_callback:
            progress_callback(pct, msg)

    _progress(5, "Profiling dataset...")
    profiles = profile_dataframe(df)
    profile_map = {p.get("column"): p for p in profiles}
    _progress(18, "Running rule-based classification...")
    classifications, confidences = classify_all_columns(df, profiles)
    classification_reason: dict[str, str] = {col: "rules-based classification" for col in df.columns}
    alternative_class: dict[str, str | None] = {col: None for col in df.columns}
    action_parameters: dict[str, str] = {col: "" for col in df.columns}
    suggestion_source: dict[str, str] = {col: "rules" for col in df.columns}
    global_mode = resolve_assistant_mode(semantic_enabled, genai_enabled)
    assistant_trace: dict[str, str] = {col: "rules" for col in df.columns}
    genai_fallback_reason: dict[str, str] = {}
    needs_human_review_map: dict[str, bool] = {col: False for col in df.columns}
    gemma_results_map: dict[str, dict] = {}

    if semantic_enabled:
        try:
            _progress(28, "Running embeddings assistant...")
            from anonymizer.ml_assist import ml_classify_columns

            ml_labels, ml_scores = ml_classify_columns(df, profiles, model_name=semantic_model)
            total_ml = max(1, len(ml_labels))
            idx_ml = 0
            for col, label in ml_labels.items():
                idx_ml += 1
                heuristic_label = classifications.get(col)
                heuristic_conf = confidences.get(col, 0.5)
                hint_label = name_hint_category(col)
                if heuristic_label == "identifier" and (is_strict_identifier_column_name(col) or heuristic_conf >= 0.75):
                    if label != "identifier":
                        continue
                # Protect clear name-based signals from being downgraded by embeddings.
                if hint_label == "identifier" and label != "identifier":
                    continue
                if hint_label == "sensitive" and label != "sensitive":
                    continue
                if hint_label == "quasi_identifier" and label in {"insensitive", "unknown_or_free_text"}:
                    continue
                if heuristic_label in {"sensitive", "quasi_identifier"} and label == "insensitive" and heuristic_conf >= 0.45:
                    continue
                ml_score = ml_scores.get(col, 0.5)
                if label != heuristic_label and ml_score < 0.6 and heuristic_conf >= 0.6:
                    continue
                classifications[col] = label
                confidences[col] = max(heuristic_conf, ml_score)
                classification_reason[col] = "rules + embeddings semantic refinement"
                assistant_trace[col] = "rules + embeddings"
                _progress(28 + int((idx_ml / total_ml) * 16), f"Embeddings refinement: {idx_ml}/{total_ml}")
        except Exception:
            st.warning("Semantic ML assistant could not be loaded. Falling back to rules-based classification.")

    _progress(48, "Computing risk metrics...")
    risk = compute_risk_metrics(df, classifications)
    # Gemma refinement for low confidence or complex variables.
    if genai_enabled and gemma_model:
        _progress(58, "Running Gemma assistant for complex/low-confidence variables...")
        cols = list(df.columns)
        total_cols = max(1, len(cols))
        for idx_col, col in enumerate(cols, start=1):
            current_label = classifications.get(col, "unknown_or_free_text")
            conf = float(confidences.get(col, 0.5))
            meta_conf = float((metadata_confidence_map or {}).get(col, 1.0))
            profile = profile_map.get(col, {})
            avg_len = profile.get("avg_length", 0) or 0
            trigger_gemma = bool(
                meta_conf < 0.7
                or should_trigger_gemma(confidence=conf, classification=current_label, avg_length=avg_len)
            )
            if not trigger_gemma:
                _progress(58 + int((idx_col / total_cols) * 24), f"Gemma scan: {idx_col}/{total_cols}")
                continue
            gemma_res = classify_and_suggest_with_gemma(
                variable_name=col,
                inferred_dtype=str(profile.get("dtype", df[col].dtype)),
                sample_values=list(df[col].dropna().astype(str).head(8)),
                current_classification=current_label,
                model=gemma_model,
                base_url=ollama_base_url,
                timeout=_ollama_generate_timeout(),
            )
            if not gemma_res.get("ok"):
                genai_fallback_reason[col] = str(gemma_res.get("error", "unknown Gemma error"))
                logging.warning("Gemma fallback for column '%s': %s", col, genai_fallback_reason[col])
                _progress(58 + int((idx_col / total_cols) * 24), f"Gemma scan: {idx_col}/{total_cols}")
                continue
            result = gemma_res.get("result", {})
            gemma_results_map[col] = result
            pred = str(result.get("predicted_class", current_label))
            pred_conf = float(result.get("confidence", conf)) if str(result.get("confidence", "")).strip() else conf
            # Keep strict identifiers stable unless Gemma agrees.
            if current_label == "identifier" and pred != "identifier":
                pred = current_label
            classifications[col] = pred
            confidences[col] = max(conf, min(1.0, pred_conf))
            classification_reason[col] = str(result.get("reason", "Gemma contextual reasoning"))
            alternative_class[col] = result.get("alternative_class")
            needs_human_review_map[col] = bool(result.get("needs_human_review", (conf < 0.7 or meta_conf < 0.7)))
            assistant_trace[col] = "rules + embeddings + gemma" if semantic_enabled else "rules + gemma"
            if result.get("suggested_action"):
                action_parameters[col] = str(result.get("action_parameters", ""))
                suggestion_source[col] = "gemma"
            _progress(58 + int((idx_col / total_cols) * 24), f"Gemma scan: {idx_col}/{total_cols}")

    _progress(84, "Generating suggested actions...")
    suggestions = {
        col: suggest_action_with_context(
            col_name=col,
            classification=label,
            risk=risk.get(col, {}),
            series=df[col],
            profile=profile_map.get(col),
            ml_enabled=semantic_enabled,
            multi_label_possible=_is_multi_label_possible(col, label, df[col]),
        )
        for col, label in classifications.items()
        if col in df.columns
    }
    # If Gemma provided suggested action for a column, use it.
    if genai_enabled and gemma_model:
        for col in df.columns:
            if suggestion_source.get(col) != "gemma":
                continue
            s_action = str(gemma_results_map.get(col, {}).get("suggested_action", "")).strip()
            if s_action:
                suggestions[col] = s_action

    risk_levels = {col: risk_level(m.get("min_count"), m.get("singleton_share")) for col, m in risk.items()}

    _progress(92, "Building metadata table...")
    metadata_df = build_metadata_df(
        profiles=profiles,
        classifications=classifications,
        risk_metrics=risk,
        suggestions=suggestions,
        confidences=confidences,
        risk_levels=risk_levels,
    )
    metadata_df["predicted_class"] = metadata_df["classification"]
    metadata_df["reason"] = metadata_df["column"].map(classification_reason).fillna("")
    metadata_df["alternative_class"] = metadata_df["column"].map(alternative_class)
    metadata_df["action_parameters"] = metadata_df["column"].map(action_parameters).fillna("")
    metadata_df["needs_human_review"] = metadata_df["column"].map(lambda c: bool(needs_human_review_map.get(c, False)))
    metadata_df["assistant_trace"] = metadata_df["column"].map(assistant_trace).fillna("rules")
    metadata_df["suggested_action_source"] = metadata_df["column"].map(suggestion_source).fillna("rules")
    metadata_df["genai_fallback_reason"] = metadata_df["column"].map(genai_fallback_reason).fillna("")
    _progress(97, "Building preview...")
    preview_df = build_preview(df, classifications, profiles, max_rows=20)
    _progress(100, "Analysis completed.")

    return {
        "df": df,
        "profiles": profiles,
        "classifications": classifications,
        "confidences": confidences,
        "risk": risk,
        "suggestions": suggestions,
        "metadata_df": metadata_df,
        "preview_df": preview_df,
        "classification_reason": classification_reason,
        "alternative_class": alternative_class,
        "action_parameters": action_parameters,
        "assistant_trace": assistant_trace,
        "assistant_mode": global_mode,
        "needs_human_review_map": needs_human_review_map,
        "genai_fallback_reason": genai_fallback_reason,
    }


def _apply_metadata_context_overrides(classifications: dict, upload_session_df: pd.DataFrame | None) -> dict:
    """
    Lightweight semantic enrichment: if codebook description/labels contain strong signals,
    update class to sensitive or quasi_identifier when current class is weak/unknown.
    """
    if upload_session_df is None or upload_session_df.empty:
        return classifications
    out = classifications.copy()
    for _, r in upload_session_df.iterrows():
        col = str(r.get("variable_name", ""))
        if col not in out:
            continue
        text = " ".join(
            [
                str(r.get("variable_label", "")),
                str(r.get("description", "")),
                str(r.get("value_labels", "")),
            ]
        ).lower()
        if not text.strip():
            continue
        if any(k in text for k in ["diagnosis", "krank", "health", "income", "religion", "politic"]):
            if out[col] in {"insensitive", "unknown_or_free_text"}:
                out[col] = "sensitive"
        if any(k in text for k in ["age", "alter", "zip", "plz", "gender", "birth", "region", "city"]):
            if out[col] in {"insensitive", "unknown_or_free_text"}:
                out[col] = "quasi_identifier"
    return out


def _render_categories_help() -> None:
    with st.expander("What the categories mean"):
        st.markdown(
            "- **Identifier**: direct identifiers such as name, email, phone, ID."
            "\n- **Quasi-identifier**: fields that can identify people in combination, such as age and ZIP."
            "\n- **Sensitive**: sensitive content such as diagnosis, income, religion, politics."
            "\n- **Insensitive**: non-sensitive and low-identification variables (for example generic survey items)."
            "\n- **Unknown / free text**: open text or unclear fields that need manual review."
            "\n\n**Extended research labels (varclass module):**"
            "\n- **Direct identifier** (`direct_identifier`): equivalent to Identifier."
            "\n- **Quasi identifier** (`quasi_identifier`): equivalent to Quasi-identifier."
            "\n- **Sensitive variable** (`sensitive_variable`): equivalent to Sensitive."
            "\n- **Other** (`other`): equivalent to Insensitive/Other non-risk fields."
            "\n- **Design variable** (`design_variable`): survey design fields like weights, strata, cluster."
            "\n- **Uncertain** (`uncertain`): not enough context for a reliable class."
            "\n- **Multi-label possible** (`multi_label_possible`): variable can plausibly belong to more than one class depending on context."
            "\n\n- **Singleton share**: high values indicate many unique categories and higher re-identification risk."
        )


def _render_kl_help() -> None:
    with st.expander("k-anonymity and l-diversity"):
        st.markdown(
            "- **k-anonymity**: each quasi-identifier group should contain at least `k` records."
            "\n- **l-diversity**: each quasi-identifier group should contain at least `l` sensitive values."
        )


def _is_login_enabled() -> bool:
    return bool(os.getenv("APP_USERNAME")) and bool(os.getenv("APP_PASSWORD"))


def _check_login(username: str, password: str) -> bool:
    expected_user = os.getenv("APP_USERNAME", "")
    expected_pass = os.getenv("APP_PASSWORD", "")
    return hmac.compare_digest(username, expected_user) and hmac.compare_digest(password, expected_pass)


def _require_login() -> None:
    if not _is_login_enabled():
        st.info("Login is disabled. Set `APP_USERNAME` and `APP_PASSWORD` to protect this app.")
        return

    if st.session_state.get("authenticated", False):
        return

    st.markdown("### Login Required")
    st.caption("Please sign in with your project credentials.")
    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit = st.form_submit_button("Sign in", type="primary")
    if submit:
        if _check_login(username.strip(), password):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Invalid username or password.")
    st.stop()


def main() -> None:
    st.set_page_config(page_title="DSEmbedded 2.0 - Anonymization Assistant", layout="wide")
    _render_styles()
    _require_login()
    t_col, right_col = st.columns([0.8, 0.2])
    with t_col:
        st.title("DSEmbedded 2.0 - Anonymization Assistant")
        st.caption(f"Version: {__version__}")
    with right_col:
        manifest_source = os.getenv("UPDATE_MANIFEST_SOURCE", "").strip()
        if manifest_source:
            if st.button("Check updates"):
                manifest = load_update_manifest(manifest_source)
                if not manifest:
                    st.warning("Could not load update manifest.")
                else:
                    latest = str(manifest.get("version", "")).strip()
                    if is_newer_version(__version__, latest):
                        notes = str(manifest.get("notes", "")).strip()
                        download_url = str(manifest.get("download_url", "")).strip()
                        st.warning(f"Update available: {latest}")
                        if notes:
                            st.caption(notes)
                        if download_url:
                            st.markdown(f"[Open download location]({download_url})")
                    else:
                        st.success("You are using the latest version.")
        if _is_login_enabled() and st.button("Logout"):
            st.session_state["authenticated"] = False
            st.rerun()
    st.markdown(
        "This tool helps researchers prepare tabular data for anonymization. "
        "It profiles variables, suggests privacy-relevant classifications, highlights risk signals, "
        "and provides anonymization previews with exportable outputs."
    )

    settings = load_ui_settings(PROJECT_ROOT)

    st.markdown("## Step 1: Upload Sources")
    st.caption(
        "Upload the required dataset. Optional metadata enriches semantic interpretation and explainability."
    )

    ollama_status = _cached_ollama_status(DEFAULT_OLLAMA_URL)
    gemma_detected = bool(ollama_status.get("reachable") and ollama_status.get("gemma_models"))
    default_gemma = ollama_status.get("default_gemma_model") or "gemma3n:e4b"

    as_col_1, as_col_2 = st.columns(2)
    with as_col_1:
        sem_cb_col, sem_info_col = st.columns([0.9, 0.1])
        with sem_cb_col:
            semantic_enabled = st.checkbox(
                "Enable Semantic ML Assistant (Embeddings)",
                value=True,
                help="Model: sentence-transformers/all-MiniLM-L6-v2. Fast semantic similarity and lightweight classification support.",
            )
        with sem_info_col:
            st.markdown(
                '<span class="hover-info" title="Embeddings assistant: fast semantic similarity and lightweight classification support. '
                'Best for speed and stable baseline refinement.">&#9432;</span>',
                unsafe_allow_html=True,
            )
        st.caption(f"Embeddings model: {DEFAULT_ML_MODEL}")
    with as_col_2:
        gen_cb_col, gen_info_col = st.columns([0.9, 0.1])
        with gen_cb_col:
            genai_enabled = st.checkbox(
                "Enable Local GenAI Assistant (Gemma via Ollama)",
                value=False,
                disabled=not gemma_detected,
                help="Deeper contextual reasoning and suggested actions. Requires local Ollama + Gemma model.",
            )
        with gen_info_col:
            st.markdown(
                '<span class="hover-info" title="Local GenAI assistant: deeper contextual reasoning and suggested actions via Gemma on Ollama.">&#9432;</span>',
                unsafe_allow_html=True,
            )
        if gemma_detected:
            st.success(f"Gemma detected ({default_gemma})")
            gemma_model = st.selectbox(
                "Gemma model",
                options=ollama_status.get("gemma_models", [default_gemma]),
                index=(ollama_status.get("gemma_models", [default_gemma]).index(default_gemma) if default_gemma in ollama_status.get("gemma_models", [default_gemma]) else 0),
            )
            st.caption(f"Generation timeout: {_ollama_generate_timeout():.0f}s.")
            if st.button("Test Gemma response", help="Checks whether the local model can actually generate a short JSON answer."):
                with st.spinner("Testing local Gemma response..."):
                    gemma_test = smoke_test_ollama_generation(
                        model=gemma_model,
                        base_url=DEFAULT_OLLAMA_URL,
                        timeout=_ollama_generate_timeout(),
                    )
                if gemma_test.get("ok"):
                    st.success(f"Gemma response OK ({gemma_test.get('elapsed_seconds', 'n/a')}s).")
                else:
                    st.error(f"Gemma response failed: {gemma_test.get('error', 'unknown error')}")
        else:
            gemma_model = None
            st.warning("Gemma not available")
            st.caption("Install Ollama and download a Gemma model to enable this feature.")

    up_col_1, up_col_2, up_col_3 = st.columns(3)
    with up_col_1:
        st.markdown("#### Dataset (required)")
        uploaded_file = st.file_uploader("Upload dataset CSV", type=["csv"], key="dataset_upload")
    with up_col_2:
        st.markdown("#### Codebook (recommended)")
        codebook_file = st.file_uploader(
            "Upload codebook",
            type=["csv", "xlsx", "json", "txt"],
            key="codebook_upload",
            disabled=not (semantic_enabled or genai_enabled),
        )
        st.caption("Improves classification quality." if (semantic_enabled or genai_enabled) else "Available when an assistant is active.")
    with up_col_3:
        st.markdown("#### Additional metadata (optional)")
        extra_files = st.file_uploader(
            "Upload metadata files",
            type=["csv", "xlsx", "json", "txt"],
            accept_multiple_files=True,
            key="extra_metadata_upload",
            disabled=not (semantic_enabled or genai_enabled),
        )
    if not (semantic_enabled or genai_enabled):
        codebook_file = None
        extra_files = []

    if uploaded_file is None:
        st.info("Upload a CSV to start.")

    st.markdown("#### Parsing Settings")
    cfg_col_1, cfg_col_2 = st.columns(2)
    with cfg_col_1:
        sep_options = {
            "Comma (,)" : ",",
            "Semicolon (;)" : ";",
            "Tab (\\t)" : "\t",
        }
        default_sep = settings.get("sep", ",")
        default_sep_label = next((k for k, v in sep_options.items() if v == default_sep), "Comma (,)")
        sep_label = st.selectbox(
            "Separator",
            options=list(sep_options.keys()),
            index=list(sep_options.keys()).index(default_sep_label),
        )
        sep = sep_options[sep_label]
    with cfg_col_2:
        encoding = st.selectbox(
            "Encoding",
            options=["utf-8-sig", "latin1", "utf-16"],
            index=["utf-8-sig", "latin1", "utf-16"].index(settings["encoding"]),
        )

    st.markdown("## Step 2: Analyze Dataset")
    st.caption("Run analysis after upload to build variable context, classifications, and risk outputs.")
    if uploaded_file is not None:
            additional_payloads = [(f.getvalue(), f.name) for f in (extra_files or [])]
            df, upload_session = run_upload_pipeline(
                dataset_bytes=uploaded_file.getvalue(),
                dataset_filename=uploaded_file.name,
                sep=sep,
                encoding=encoding,
                codebook_bytes=codebook_file.getvalue() if codebook_file is not None else None,
                codebook_filename=codebook_file.name if codebook_file is not None else None,
                additional_metadata_files=additional_payloads,
            )
            st.success(f"Loaded {len(df)} rows and {len(df.columns)} columns.")
            st.info(f"Active mode: {upload_session.active_mode}")
            st.caption("Dataset is mandatory. Metadata files enrich interpretation but do not replace dataset values.")
            upload_session_df = session_to_dataframe(upload_session)
            if "review_priority" in upload_session_df.columns:
                upload_session_df["review_indicator"] = upload_session_df.apply(
                    lambda r: _review_priority_indicator(
                        r.get("review_priority"),
                        bool(r.get("needs_human_review", False)),
                        r.get("metadata_confidence"),
                    ),
                    axis=1,
                )
            analyze_btn_col, analyze_progress_col = st.columns([0.25, 0.75])
            with analyze_btn_col:
                run_analysis_now = st.button("Analyze dataset", type="primary")
            with analyze_progress_col:
                progress_slot = st.empty()
                progress_msg_slot = st.empty()
            st.markdown("#### Variable Context Preview")
            st.caption("Merged context per variable from dataset + optional codebook/metadata (used for classification support).")
            st.caption("Review indicator legend: 🔴 high, 🟡 medium, 🟢 low.")
            preview_cols = [
                "variable_name",
                "inferred_dtype",
                "missing_rate",
                "unique_count",
                "variable_label",
                "description",
                "value_labels",
                "metadata_confidence",
                "review_priority",
                "review_indicator",
                "needs_human_review",
                "review_reasons",
                "source_files",
            ]
            available_preview_cols = [c for c in preview_cols if c in upload_session_df.columns]
            st.dataframe(upload_session_df[available_preview_cols], hide_index=True, use_container_width=True)
            with st.expander("Detected files and merge status"):
                files_df = pd.DataFrame(
                    [
                        {
                            "filename": f.filename,
                            "file_type": f.file_type,
                            "format": f.format,
                            "parsed_successfully": f.parsed_successfully,
                            "notes": "; ".join(f.notes) if f.notes else "",
                        }
                        for f in upload_session.detected_files
                    ]
                )
                st.dataframe(files_df, hide_index=True, use_container_width=True)
                if upload_session.inconsistencies:
                    st.warning("Inconsistencies detected: " + " | ".join(upload_session.inconsistencies))
                for msg in upload_session.user_messages:
                    st.caption(msg)
            if run_analysis_now:
                metadata_conf_map = {}
                if "variable_name" in upload_session_df.columns and "metadata_confidence" in upload_session_df.columns:
                    metadata_conf_map = {
                        str(r["variable_name"]): float(r["metadata_confidence"])
                        for _, r in upload_session_df.iterrows()
                        if str(r.get("variable_name", "")).strip()
                    }
                with analyze_progress_col:
                    progress_bar = progress_slot.progress(0)
                    progress_msg = progress_msg_slot
                    analysis_started_at = time.monotonic()
                    estimated_analysis_total_seconds = (
                        len(df.columns) * GEMMA_SECONDS_PER_VARIABLE if genai_enabled and gemma_model else None
                    )
                    if estimated_analysis_total_seconds is not None:
                        progress_msg.info(
                            "0% - Starting analysis... "
                            f"estimated total: {_format_duration(estimated_analysis_total_seconds)} "
                            f"({len(df.columns)} variables x {GEMMA_SECONDS_PER_VARIABLE}s)"
                        )
                    else:
                        progress_msg.info("0% - Starting analysis... estimated remaining: estimating...")

                def _ui_progress(pct: int, msg: str) -> None:
                    pct_norm = max(0, min(100, int(pct)))
                    progress_bar.progress(pct_norm)
                    elapsed = time.monotonic() - analysis_started_at
                    eta_text = _estimate_remaining_analysis_time(
                        msg=msg,
                        elapsed=elapsed,
                        pct_norm=pct_norm,
                        estimated_total_seconds=estimated_analysis_total_seconds,
                    )
                    progress_msg.info(
                        f"{pct_norm}% - {msg} | time passed: {_format_duration(elapsed)} | estimated remaining: {eta_text}"
                    )

                try:
                    analysis = analyze_df(
                        df,
                        semantic_enabled=semantic_enabled,
                        semantic_model=DEFAULT_ML_MODEL,
                        genai_enabled=genai_enabled,
                        gemma_model=gemma_model if gemma_detected else None,
                        ollama_base_url=DEFAULT_OLLAMA_URL,
                        metadata_confidence_map=metadata_conf_map,
                        progress_callback=_ui_progress,
                    )
                except Exception as exc:
                    progress_msg.error(f"Analysis failed: {exc}")
                    st.stop()
                analysis["upload_session"] = upload_session
                analysis["upload_session_df"] = upload_session_df
                analysis["classifications"] = _apply_metadata_context_overrides(analysis["classifications"], upload_session_df)
                st.session_state["analysis"] = analysis
                st.success(f"Classification based on {analysis.get('assistant_mode', 'rules only')}.")
                fallback_count = len([v for v in analysis.get("genai_fallback_reason", {}).values() if str(v).strip()])
                if genai_enabled and fallback_count > 0:
                    st.warning(
                        f"Gemma fallback applied for {fallback_count} variable(s). "
                        "Using embeddings/rules where Gemma response was unavailable."
                    )

    if "analysis" not in st.session_state:
        return

    analysis = st.session_state["analysis"]
    st.caption(f"Active assistant mode: {analysis.get('assistant_mode', 'rules only')}")
    df_original = analysis["df"]
    metadata_df = analysis["metadata_df"].copy()
    original_classifications = analysis["classifications"].copy()
    initial_multi_label_map = {
        col: _is_multi_label_possible(col, cls, df_original[col])
        for col, cls in original_classifications.items()
        if col in df_original.columns
    }
    metadata_df["multi_label_possible"] = metadata_df["column"].map(
        lambda c: "yes" if initial_multi_label_map.get(c, False) else "no"
    )

    signature = tuple(sorted(original_classifications.items()))
    if st.session_state.get("review_signature") != signature:
        st.session_state["review_signature"] = signature
        st.session_state["current_classifications"] = original_classifications.copy()
        st.session_state["classification_history"] = []

    st.subheader("Step 3: Review & Adjust Classifications")
    _render_categories_help()
    st.caption("Assistant contribution is shown per variable in `assistant_trace` (rules, embeddings, Gemma).")
    editable_df = metadata_df.copy()
    editable_df["classification"] = editable_df["column"].map(st.session_state["current_classifications"]).fillna(
        editable_df["classification"]
    )
    editable_df["classification"] = editable_df["classification"].apply(_category_badge)
    ordered_cols = ["column", "classification", "multi_label_possible"] + [
        c for c in editable_df.columns if c not in {"column", "classification", "multi_label_possible"}
    ]
    editable_df = editable_df[ordered_cols]

    edited_df = st.data_editor(
        editable_df,
        use_container_width=True,
        hide_index=True,
        key="review_editor",
        disabled=[c for c in editable_df.columns if c != "classification"],
        column_config={
            "column": st.column_config.TextColumn("Variable"),
            "classification": st.column_config.SelectboxColumn(
                "Classification",
                options=CATEGORY_OPTIONS_DISPLAY,
                required=True,
            ),
        },
    )

    current_map = st.session_state["current_classifications"]
    edited_map = dict(zip(edited_df["column"], edited_df["classification"].map(_display_to_category)))
    diffs = [(col, current_map.get(col), new_val) for col, new_val in edited_map.items() if current_map.get(col) != new_val]
    if diffs:
        for col, old_val, new_val in diffs:
            st.session_state["classification_history"].append({"column": col, "from": old_val, "to": new_val})
            current_map[col] = new_val
        st.session_state["current_classifications"] = current_map

    changed_rows = []
    for col, original in original_classifications.items():
        now = st.session_state["current_classifications"].get(col, original)
        if now != original:
            changed_rows.append({"column": col, "before": original, "now": now})

    btn_undo_col, btn_reset_col, _ = st.columns([0.08, 0.08, 0.84])
    with btn_undo_col:
        if st.button("↩️", help="Undo last classification change"):
            history = st.session_state.get("classification_history", [])
            if history:
                last = history.pop()
                st.session_state["current_classifications"][last["column"]] = last["from"]
                st.session_state["classification_history"] = history
                st.rerun()
    with btn_reset_col:
        if st.button("♻️", help="Reset all classification changes to original automatic labels"):
            st.session_state["current_classifications"] = original_classifications.copy()
            st.session_state["classification_history"] = []
            st.rerun()

    st.markdown("#### Classification Change History")
    st.caption("Review what was changed compared to the original automatic classification.")

    if changed_rows:
        st.info(f"{len(changed_rows)} classification override(s) active.")
        st.dataframe(pd.DataFrame(changed_rows), hide_index=True, use_container_width=True)
    else:
        st.caption("No manual classification changes yet.")
    st.caption("Suggested actions are automatically recalculated whenever you change a classification.")

    overrides = st.session_state["current_classifications"].copy()

    df_work = df_original.copy()
    classifications = {
        col: overrides.get(col, cls)
        for col, cls in analysis["classifications"].items()
        if col in df_work.columns
    }
    profiles = [p for p in analysis["profiles"] if p.get("column") in df_work.columns]
    risk = compute_risk_metrics(df_work, classifications)
    confidences = {c: v for c, v in analysis["confidences"].items() if c in classifications}
    risk_levels = {c: risk_level(m.get("min_count"), m.get("singleton_share")) for c, m in risk.items()}
    profile_map = {p.get("column"): p for p in profiles}
    default_policy = make_generalization_policy("recommended")
    suggestions = {
        col: suggest_action_with_context(
            col_name=col,
            classification=cls,
            risk=risk.get(col, {}),
            series=df_work[col],
            profile=profile_map.get(col),
            ml_enabled=semantic_enabled,
            multi_label_possible=_is_multi_label_possible(col, cls, df_work[col]),
            policy=default_policy,
        )
        for col, cls in classifications.items()
        if col in df_work.columns
    }
    metadata_df = build_metadata_df(profiles, classifications, risk, suggestions, confidences=confidences, risk_levels=risk_levels)
    multi_label_map = {
        col: _is_multi_label_possible(col, cls, df_work[col])
        for col, cls in classifications.items()
        if col in df_work.columns
    }
    metadata_df["multi_label_possible"] = metadata_df["column"].map(lambda c: "yes" if multi_label_map.get(c, False) else "no")
    preview_df = build_preview(df_work, classifications, profiles, max_rows=20)

    st.markdown("### Step 4: Anonymize Dataset Preview")
    st.caption(
        "Suggested actions have now been applied to build an initial anonymized version. "
        "For publication/sharing, you should also generate a k/l-constrained version below."
    )
    policy = make_generalization_policy("recommended")
    st.caption(
        "Generalization policy: recommended defaults are applied automatically "
        "(age groups by 10 years, ZIP to 3-digit prefix, dates to month, numeric quantile buckets, text keep top 5)."
    )

    suggestions = {
        col: suggest_action_with_context(
            col_name=col,
            classification=cls,
            risk=risk.get(col, {}),
            series=df_work[col],
            profile=profile_map.get(col),
            ml_enabled=semantic_enabled,
            multi_label_possible=_is_multi_label_possible(col, cls, df_work[col]),
            policy=policy,
        )
        for col, cls in classifications.items()
        if col in df_work.columns
    }
    metadata_df = build_metadata_df(profiles, classifications, risk, suggestions, confidences=confidences, risk_levels=risk_levels)
    metadata_df["multi_label_possible"] = metadata_df["column"].map(lambda c: "yes" if multi_label_map.get(c, False) else "no")

    st.markdown("#### Preview: Suggested Actions Applied")
    suggested_preview_df = apply_suggested_actions_with_policy(df_work, suggestions, policy=policy)
    st.dataframe(suggested_preview_df.head(50), use_container_width=True)
    st.download_button(
        "Download suggested_actions_preview.csv",
        data=suggested_preview_df.to_csv(index=False).encode("utf-8"),
        file_name="suggested_actions_preview.csv",
    )

    st.markdown("#### Step 4.1: k-Anonymity / l-Diversity Refinement")
    _render_kl_help()
    st.info("Thresholds are advisory and context-dependent. No fixed k/l value guarantees safe publishing by itself.")

    base_for_kl_df = suggested_preview_df.copy()
    kl_rows = _build_kl_metadata_rows(
        columns=list(base_for_kl_df.columns),
        original_classifications=original_classifications,
        current_classifications=classifications,
        risk_levels=risk_levels,
        suggestions=suggestions,
        current_df_columns=set(base_for_kl_df.columns),
        active_for_k={},
        active_for_l={},
    )
    kl_signature = (
        int(len(base_for_kl_df)),
        tuple(
            (
                str(r["column_name"]),
                str(r["original_classification"]),
                str(r["current_classification"]),
                str(r["transformation_status"]),
                str(r["suggested_action"]),
            )
            for r in kl_rows.to_dict("records")
        ),
    )

    stored_signature = st.session_state.get("kl_controls_signature")
    if stored_signature != kl_signature:
        stored_k, stored_l = _derive_default_active_checks(
            kl_rows.to_dict("records"),
            row_count=len(base_for_kl_df),
        )
        st.session_state["kl_controls_signature"] = kl_signature
        st.session_state["kl_active_for_k"] = stored_k
        st.session_state["kl_active_for_l"] = stored_l
    stored_k = st.session_state.get("kl_active_for_k", {})
    stored_l = st.session_state.get("kl_active_for_l", {})
    active_for_k = dict(stored_k)
    active_for_l = dict(stored_l)
    active_for_k, active_for_l = _sanitize_kl_controls(kl_rows, active_for_k, active_for_l)
    kl_rows["active_for_k"] = kl_rows["column_name"].map(lambda c: bool(active_for_k.get(str(c), False)))
    kl_rows["active_for_l"] = kl_rows["column_name"].map(lambda c: bool(active_for_l.get(str(c), False)))

    with st.expander("k/l variable controls", expanded=True):
        st.caption(
            "These flags are used for the refinement step. "
            "Generalized/masked QI are kept in metadata but can be excluded from k-checks."
        )
        control_cols = [
            "column_name",
            "current_classification",
            "transformation_status",
            "risk_level",
            "active_for_k",
            "active_for_l",
            "original_classification",
            "suggested_action",
        ]
        visible_control_cols = [c for c in control_cols if c in kl_rows.columns]
        with st.form("kl_preview_form", clear_on_submit=False):
            st.markdown("##### Controls")
            if len(base_for_kl_df) < 100:
                st.caption(
                    "Small dataset mode: active quasi-identifiers for k are capped to at most 3 by default."
                )
            k_preview = st.slider(
                "k-anonymity",
                min_value=2,
                max_value=20,
                value=int(settings["k"]),
                step=1,
            )
            l_preview = st.slider(
                "l-diversity",
                min_value=1,
                max_value=10,
                value=int(settings["l"]),
                step=1,
            )
            kl_rows_edit = st.data_editor(
                kl_rows[visible_control_cols],
                use_container_width=True,
                hide_index=True,
                key="kl_control_editor",
                disabled=[
                    c
                    for c in visible_control_cols
                    if c
                    not in {"active_for_k", "active_for_l", "risk_level"}
                ],
                column_config={
                    "column_name": st.column_config.TextColumn("Variable"),
                    "current_classification": st.column_config.TextColumn("Current type"),
                    "transformation_status": st.column_config.TextColumn("Current state"),
                    "risk_level": st.column_config.TextColumn("Risk"),
                    "original_classification": st.column_config.TextColumn("Original type"),
                    "active_for_k": st.column_config.CheckboxColumn("Used for k-check"),
                    "active_for_l": st.column_config.CheckboxColumn("Used for l-check"),
                    "suggested_action": st.column_config.TextColumn("Suggested action"),
                },
            )
            btn_col, progress_col = st.columns([0.42, 0.58])
            with btn_col:
                run_anonymize_preview = st.form_submit_button(
                    "Generate anonymized preview",
                    type="primary",
                )
            with progress_col:
                gen_progress_slot = st.empty()
                gen_progress_msg_slot = st.empty()

        if run_anonymize_preview:
            submitted_k = {
                str(row["column_name"]): bool(row.get("active_for_k", False))
                for _, row in kl_rows_edit.iterrows()
            }
            submitted_l = {
                str(row["column_name"]): bool(row.get("active_for_l", False))
                for _, row in kl_rows_edit.iterrows()
            }
            submitted_k, submitted_l = _sanitize_kl_controls(kl_rows_edit, submitted_k, submitted_l)
            st.session_state["kl_active_for_k"] = submitted_k
            st.session_state["kl_active_for_l"] = submitted_l
            kl_rows["active_for_k"] = kl_rows["column_name"].map(lambda c: bool(submitted_k.get(str(c), False)))
            kl_rows["active_for_l"] = kl_rows["column_name"].map(lambda c: bool(submitted_l.get(str(c), False)))

            qi_cols_preview = [c for c, active in submitted_k.items() if active]
            sensitive_cols_preview = [
                c for c, active in submitted_l.items() if active and classifications.get(c) == "sensitive"
            ]

            with st.expander("k/l control snapshot", expanded=False):
                st.caption(_extract_kl_summary_text(kl_rows, qi_cols_preview, {}, {}))

            with progress_col:
                gen_pb = gen_progress_slot.progress(5)
                gen_progress_msg_slot.info("5% - Starting k/l refinement...")
            k_diag = evaluate_k_anonymity(base_for_kl_df, qi_cols_preview, k_preview)
            gen_pb.progress(25)
            gen_progress_msg_slot.info("25% - Evaluating k-anonymity...")
            l_diag_all = _evaluate_l_for_all_sensitive(base_for_kl_df, qi_cols_preview, sensitive_cols_preview, l_preview)
            gen_pb.progress(45)
            gen_progress_msg_slot.info("45% - Evaluating l-diversity...")
            anonymized_preview_df, enforcement_reports = _enforce_k_l_all_sensitive(
                base_for_kl_df,
                qi_columns=qi_cols_preview,
                sensitive_columns=sensitive_cols_preview,
                k_value=k_preview,
                l_value=l_preview,
            )
            gen_pb.progress(70)
            gen_progress_msg_slot.info("70% - Enforcing constraints (generalization first, suppression as last resort)...")
            gen_pb.progress(100)
            gen_progress_msg_slot.success("100% - Anonymized preview generated.")

            removed_preview = len(base_for_kl_df) - len(anonymized_preview_df)
            st.session_state["last_anonymized_preview_df"] = anonymized_preview_df
            st.session_state["last_anonymized_preview_removed"] = removed_preview
            st.session_state["last_k_diag"] = k_diag
            st.session_state["last_l_diag_all"] = l_diag_all
            st.session_state["last_k_preview"] = k_preview
            st.session_state["last_l_preview"] = l_preview
            st.session_state["last_qi_cols_preview"] = qi_cols_preview
            st.session_state["last_sensitive_cols_preview"] = sensitive_cols_preview
            st.session_state["last_enforcement_reports"] = enforcement_reports
            st.session_state["last_kl_rows"] = kl_rows.to_dict("records")
            st.session_state["kl_active_for_k"] = submitted_k
            st.session_state["kl_active_for_l"] = submitted_l

        st.markdown("##### Active variable set used in refinement")
        st.text(
            _extract_kl_summary_text(
                kl_rows,
                st.session_state.get("last_qi_cols_preview", []),
                st.session_state.get("last_k_diag", {"message": "n/a", "failing_groups": []}),
                st.session_state.get("last_l_diag_all", {}),
            )
        )

    # Persisted display so result stays visible across reruns.
    persisted_preview_df = st.session_state.get("last_anonymized_preview_df")
    if persisted_preview_df is not None:
        anonymized_preview_df = persisted_preview_df
        removed_preview = int(st.session_state.get("last_anonymized_preview_removed", 0))
        k_diag = st.session_state.get("last_k_diag", {"message": "n/a", "failing_groups": []})
        l_diag_all = st.session_state.get("last_l_diag_all", {})
        qi_cols_active = st.session_state.get("last_qi_cols_preview", [])
        sensitive_cols_active = st.session_state.get("last_sensitive_cols_preview", [])
        enforcement_reports = st.session_state.get("last_enforcement_reports", [])
        persisted_rows = st.session_state.get("last_kl_rows")
        if persisted_rows:
            rows_df = pd.DataFrame(persisted_rows)
            st.caption(_extract_kl_summary_text(rows_df, qi_cols_active, k_diag, l_diag_all))

        if enforcement_reports:
            rep_df = pd.DataFrame(
                [
                    {
                        "sensitive_column": r.get("sensitive_column") or "(none)",
                        "strategy": r.get("strategy", "n/a"),
                        "satisfied": bool(r.get("satisfied", False)),
                        "kept_rows": int(r.get("kept_rows", 0)),
                        "removed_rows": int(r.get("removed_rows", 0)),
                    }
                    for r in enforcement_reports
                ]
            )
            st.caption("Adaptive enforcement steps used:")
            st.dataframe(rep_df, use_container_width=True, hide_index=True)

        if len(anonymized_preview_df) == 0:
            st.error(
                f"No rows remain after enforcement (kept 0 / removed {removed_preview}). "
                "This usually means k/l constraints are too strict for the current active k/l variable set."
            )
            st.markdown("**Why this happened**")
            st.markdown(
                "- Active QI variables were not sufficient / too granular.\n"
                "- Sensitive attribute constraints were active on small or weak groups.\n"
                "- Row suppression is applied only as a last resort after generalization and rare-value masking."
            )
            l_summary_lines = []
            if l_diag_all:
                for s_col, s_res in l_diag_all.items():
                    l_summary_lines.append(f"- l check ({s_col}): {s_res.get('message', 'n/a')}")
            else:
                l_summary_lines.append("- l check: not applied (no active sensitive column)")
            st.markdown(
                f"- Quasi-identifier columns active for k-check: `{', '.join(qi_cols_active) if qi_cols_active else '(none)'}`\n"
                f"- Sensitive columns active for l-check: `{', '.join(sensitive_cols_active) if sensitive_cols_active else '(none)'}`\n"
                f"- k check: {k_diag.get('message', 'n/a')}\n"
                + "\n".join(l_summary_lines)
            )
            st.markdown("**What to try next**")
            st.markdown(
                "- Lower `k` or `l`.\n"
                "- Exclude a generalised QI from k-check, or include a less specific alternative.\n"
                "- Regenerate to apply alternative thresholds."
            )
        else:
            st.success(
                f"Preview generated: kept {len(anonymized_preview_df)} rows, removed {removed_preview} rows to satisfy constraints."
            )
            st.dataframe(anonymized_preview_df.head(50), use_container_width=True)
            st.download_button(
                "Download anonymized_preview_kl.csv",
                data=anonymized_preview_df.to_csv(index=False).encode("utf-8"),
                file_name="anonymized_preview_kl.csv",
                key="download_anonymized_preview_btn",
            )
    elif st.session_state.get("analysis") is not None:
        st.info("Set k/l and configure active columns, then click 'Generate anonymized preview'.")

    st.subheader("Downloads")
    col_a, col_b = st.columns(2)
    with col_a:
        metadata_csv = metadata_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download columns_metadata.csv", data=metadata_csv, file_name="columns_metadata.csv")
        preview_csv = preview_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download transformed_preview.csv", data=preview_csv, file_name="transformed_preview.csv")
    with col_b:
        anon_df = apply_suggested_actions_with_policy(df_work, suggestions, policy=policy)
        strict_df = apply_strict_actions(df_work, classifications)
        st.download_button(
            "Download anonymized_dataset.csv",
            data=anon_df.to_csv(index=False).encode("utf-8"),
            file_name="anonymized_dataset.csv",
        )
        st.download_button(
            "Download anonymized_dataset_strict.csv",
            data=strict_df.to_csv(index=False).encode("utf-8"),
            file_name="anonymized_dataset_strict.csv",
        )
    st.caption("The strict version uses stronger generalization and masking rules.")

    st.caption(
        "This application is a preprocessing assistant. It does not provide legal anonymization guarantees on its own."
    )


if __name__ == "__main__":
    main()
