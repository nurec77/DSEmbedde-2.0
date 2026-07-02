import logging
import re
import unicodedata
from typing import Dict

import pandas as pd

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_REGEX = re.compile(r"^[\d\+\-\(\)\s]{7,}$")
POSTAL_REGEX = re.compile(r"^\d{4,5}$")
STRICT_IDENTIFIER_NAME_REGEX = re.compile(
    r"(^|[_\-\s])(full_?name|first_?name|last_?name|given_?name|surname|"
    r"email|e-?mail|phone|telephone|mobile|cell|passport|ssn|social_?security|"
    r"patient_?id|person_?id|respondent_?id|student_?id|matrikel_?id|ahv)(_id)?($|[_\-\s])"
)

DIRECT_IDENTIFIER_KEYWORDS = [
    "name",
    "vorname",
    "nachname",
    "surname",
    "adresse",
    "street",
    "strasse",
    "hausnummer",
    "telefon",
    "phone",
    "handy",
    "mobil",
    "email",
    "e-mail",
    "sozialversicherungsnummer",
    "ahv",
    "patienten_id",
    "subject id",
    "subject identifier",
    "participant id",
    "participant identifier",
    "proband id",
    "matrikel",
    "studenten_id",
    "uuid",
    "guid",
    "iban",
]

QI_KEYWORDS = [
    "geburtsdatum",
    "geburt",
    "dob",
    "alter",
    "age",
    "geschlecht",
    "sex",
    "gender",
    "plz",
    "postleitzahl",
    "zip",
    "kanton",
    "region",
    "stadt",
    "ort",
    "wohnort",
    "bildung",
    "bildungsniveau",
    "abschluss",
    "beruf",
    "job",
    "occupation",
    "nationalitaet",
    "staatsangehoerigkeit",
    "nationality",
    "country",
    "city",
    "state",
    "canton",
    "urban",
    "urbanization",
    "marital",
    "marriage",
    "civil_status",
    "household",
    "children",
    "child",
    "education_level",
    "employment",
    "employment_status",
    "sector",
    "industry",
    "wearable",
    "literacy",
    "digital_literacy",
    "brand",
    "mass",
    "weight",
    "body weight",
    "korpergewicht",
]

SENSITIVE_KEYWORDS = [
    "diagnose",
    "krankheit",
    "health",
    "gesundheit",
    "psych",
    "depression",
    "angst",
    "mental",
    "einkommen",
    "lohn",
    "income",
    "gehalt",
    "schulden",
    "kredit",
    "hypothek",
    "religion",
    "glaube",
    "politik",
    "political",
    "password",
    "token",
    "secret",
    "credit",
    "card",
    "doctor",
    "hospital",
    "visit",
    "vaccin",
    "vaccine",
    "medical",
    "clinic",
    "chronic",
    "condition",
    "conditions",
    "bmi",
    "disease",
    "illness",
    "comorbidity",
    "smoking",
    "smoker",
    "tobacco",
    "alcohol",
    "stress",
    "physical_activity",
    "activity_level",
    "exercise",
    "gp",
    "general_practitioner",
    "primary_care",
]


def _ratio(numerator: int, denominator: int) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _normalize_name(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(text))
    ascii_text = normalized.encode("ascii", errors="ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", ascii_text.lower()).strip()


def _name_contains_keyword(col_name: str, keyword: str) -> bool:
    name_norm = _normalize_name(col_name)
    key_norm = _normalize_name(keyword)
    if not key_norm:
        return False
    if " " in key_norm:
        return key_norm in name_norm
    tokens = set(name_norm.split())
    return key_norm in tokens


def _has_identifier_name_hint(col_name: str) -> bool:
    lower = str(col_name).lower()
    hint_tokens = {"name", "email", "phone", "mobile", "telephone", "passport", "ssn", "ahv", "uuid", "guid", "iban"}
    tokens = set(_normalize_name(col_name).split())
    if bool(tokens & hint_tokens):
        return True
    return bool(is_strict_identifier_column_name(lower))


def _series_matches(series: pd.Series, pattern: re.Pattern, threshold: float = 0.6) -> bool:
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return False
    share = non_null.str.fullmatch(pattern).mean()
    return bool(share >= threshold)


def _digit_count(text: str) -> int:
    return sum(ch.isdigit() for ch in text)


def _looks_like_phone_series(series: pd.Series, threshold: float = 0.6) -> bool:
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return False
    if not bool(non_null.str.fullmatch(PHONE_REGEX).mean() >= threshold):
        return False
    digit_counts = non_null.apply(_digit_count)
    return bool((digit_counts >= 7).mean() >= threshold)


def _looks_like_identifier(
    col_name: str,
    series: pd.Series,
    uniqueness_ratio: float,
    avg_length: float | None,
) -> bool:
    if any(_name_contains_keyword(col_name, key) for key in DIRECT_IDENTIFIER_KEYWORDS):
        return True
    if uniqueness_ratio >= 0.98 and (avg_length is None or avg_length < 60) and _has_identifier_name_hint(col_name):
        return True
    if _series_matches(series, EMAIL_REGEX, threshold=0.5):
        return True
    if _looks_like_phone_series(series, threshold=0.5):
        return True
    return False


def is_strict_identifier_column_name(col_name: str) -> bool:
    """Hard guard for obvious direct identifiers by column name."""
    lower = str(col_name).lower().strip()
    if STRICT_IDENTIFIER_NAME_REGEX.search(lower):
        return True
    # extra hard guard for common explicit names
    hard_names = {
        "name",
        "full_name",
        "firstname",
        "first_name",
        "lastname",
        "last_name",
        "email",
        "e-mail",
        "phone",
        "telephone",
    }
    return lower in hard_names


def _looks_sensitive(col_name: str) -> bool:
    return any(_name_contains_keyword(col_name, key) for key in SENSITIVE_KEYWORDS)


def name_hint_category(col_name: str) -> str | None:
    """
    Return strongest keyword-based category hint from the column name only.
    Priority: identifier > sensitive > quasi_identifier.
    """
    if is_strict_identifier_column_name(col_name) or any(
        _name_contains_keyword(col_name, key) for key in DIRECT_IDENTIFIER_KEYWORDS
    ):
        return "identifier"
    if any(_name_contains_keyword(col_name, key) for key in SENSITIVE_KEYWORDS):
        return "sensitive"
    if any(_name_contains_keyword(col_name, key) for key in QI_KEYWORDS):
        return "quasi_identifier"
    return None


def _looks_quasi(col_name: str, uniqueness_ratio: float, avg_length: float | None, dtype: str) -> bool:
    if any(_name_contains_keyword(col_name, key) for key in QI_KEYWORDS):
        return True
    # Socio-demographic and grouped household-like features are often QIs.
    socio_tokens = {
        "status",
        "level",
        "category",
        "group",
    }
    tokens = set(_normalize_name(col_name).split())
    if tokens & socio_tokens:
        return 0.03 <= uniqueness_ratio <= 0.95
    if dtype.startswith("float") or dtype.startswith("int"):
        return 0.05 <= uniqueness_ratio <= 0.95
    if avg_length and avg_length < 40:
        return 0.05 <= uniqueness_ratio <= 0.95
    return False


def classify_column(col_name: str, series: pd.Series, total_rows: int, profile: dict | None = None) -> str:
    """Classify a single column into privacy-related bucket using simple heuristics."""
    profile = profile or {}
    uniqueness_ratio = _ratio(profile.get("n_unique", series.nunique(dropna=True)), total_rows)
    avg_length = profile.get("avg_length")
    dtype = str(profile.get("dtype", series.dtype))
    lower = str(col_name).lower()
    context_name = " ".join(
        str(profile.get(key, ""))
        for key in ["column", "variable_label", "description", "value_labels", "semantic_context"]
        if str(profile.get(key, "")).strip()
    ) or str(col_name)

    if is_strict_identifier_column_name(col_name):
        label = "identifier"
    elif _looks_sensitive(context_name):
        label = "sensitive"
    elif _looks_like_identifier(context_name, series, uniqueness_ratio, avg_length):
        label = "identifier"
    elif _looks_quasi(context_name, uniqueness_ratio, avg_length, dtype):
        label = "quasi_identifier"
    elif uniqueness_ratio < 0.02:
        label = "insensitive"
    else:
        label = "unknown_or_free_text"

    if label not in {"sensitive", "identifier"} and avg_length and avg_length > 50:
        label = "unknown_or_free_text"
    if "comment" in lower or "frei" in lower or "text" in lower or "note" in lower:
        if label != "identifier":
            label = "unknown_or_free_text"
    return label


def _confidence_for_label(label: str, col_name: str, series: pd.Series, total_rows: int, profile: dict) -> float:
    """Heuristic confidence score between 0 and 1."""
    score = 0.35
    context_name = " ".join(
        str(profile.get(key, ""))
        for key in ["column", "variable_label", "description", "value_labels", "semantic_context"]
        if str(profile.get(key, "")).strip()
    ) or str(col_name)

    if any(_name_contains_keyword(context_name, key) for key in DIRECT_IDENTIFIER_KEYWORDS + QI_KEYWORDS + SENSITIVE_KEYWORDS):
        score += 0.35
    if is_strict_identifier_column_name(col_name) and label == "identifier":
        score += 0.25
    if context_name != str(col_name) and label in {"identifier", "quasi_identifier", "sensitive"}:
        score += 0.1
    if _series_matches(series, EMAIL_REGEX, threshold=0.3) or _looks_like_phone_series(series, threshold=0.3):
        score += 0.2

    uniqueness_ratio = _ratio(profile.get("n_unique", series.nunique(dropna=True)), total_rows)
    if label in {"identifier", "quasi_identifier"} and uniqueness_ratio > 0.5:
        score += 0.1
    if label == "unknown_or_free_text":
        score -= 0.15

    return float(max(0.0, min(1.0, score)))


def classify_columns(df: pd.DataFrame, profiles: list[dict]) -> Dict[str, str]:
    """Classify columns into privacy-related buckets using simple heuristics."""
    classifications, _ = classify_all_columns(df, profiles)
    return classifications


def classify_all_columns(df: pd.DataFrame, profiles: list[dict] | None = None) -> tuple[Dict[str, str], Dict[str, float]]:
    profile_map = {p.get("column"): p for p in (profiles or [])}
    classifications: Dict[str, str] = {}
    confidences: Dict[str, float] = {}
    total_rows = len(df)
    for col in df.columns:
        profile = profile_map.get(col, {})
        label = classify_column(col, df[col], total_rows, profile)
        classifications[col] = label
        confidences[col] = _confidence_for_label(label, col, df[col], total_rows, profile)
        logging.debug("Classified column '%s' as %s (confidence=%.2f)", col, label, confidences[col])
    return classifications, confidences
