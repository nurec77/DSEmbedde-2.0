from __future__ import annotations

import re
from typing import Dict, List, Tuple

from .schemas import BASE_CLASS_LABELS, OPTIONAL_CLASS_LABELS, VariableMetadata

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_REGEX = re.compile(r"^[\d\+\-\(\)\s]{7,}$")

DIRECT_IDENTIFIER_KEYWORDS = [
    "id",
    "name",
    "vorname",
    "nachname",
    "surname",
    "email",
    "phone",
    "telefon",
    "address",
    "adresse",
    "ahv",
    "social_security",
    "patient",
    "matrikel",
    "student",
    "passport",
    "iban",
]

QI_KEYWORDS = [
    "age",
    "alter",
    "dob",
    "birth",
    "geburt",
    "zip",
    "plz",
    "gender",
    "geschlecht",
    "city",
    "ort",
    "region",
    "education",
    "bildung",
    "occupation",
    "beruf",
    "nationality",
]

SENSITIVE_KEYWORDS = [
    "diagnosis",
    "diagnose",
    "health",
    "mental",
    "depression",
    "anxiety",
    "religion",
    "politic",
    "income",
    "salary",
    "einkommen",
    "debt",
    "credit",
]

OTHER_HINTS = ["likert", "satisfaction", "attitude", "scale", "item"]
DESIGN_KEYWORDS = ["weight", "survey_weight", "strata", "cluster", "psu", "sampling"]


def _as_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(f"{k} {v}" for k, v in value.items())
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return str(value)


def _combined_text(var: VariableMetadata) -> str:
    return " ".join(
        [
            var.variable_name,
            var.variable_label,
            var.variable_description,
            _as_text(var.value_labels),
            var.dataset_description,
        ]
    ).lower()


def score_variable_heuristics(var: VariableMetadata) -> Tuple[Dict[str, float], List[str]]:
    """
    Rule-based scoring per class.
    Returns class_scores and list of reasons.
    """
    all_labels = BASE_CLASS_LABELS + OPTIONAL_CLASS_LABELS
    scores: Dict[str, float] = {label: 0.0 for label in all_labels}
    reasons: List[str] = []
    text = _combined_text(var)

    for token in DIRECT_IDENTIFIER_KEYWORDS:
        if token in text:
            scores["direct_identifier"] += 1.4
    for token in QI_KEYWORDS:
        if token in text:
            scores["quasi_identifier"] += 1.0
    for token in SENSITIVE_KEYWORDS:
        if token in text:
            scores["sensitive_variable"] += 1.3
    for token in OTHER_HINTS:
        if token in text:
            scores["other"] += 0.7
    for token in DESIGN_KEYWORDS:
        if token in text:
            scores["design_variable"] += 1.1

    # profile-based signals
    n_total = var.n_total or 0
    n_unique = var.n_unique or 0
    uniqueness_ratio = (n_unique / n_total) if n_total else 0.0

    if uniqueness_ratio >= 0.95:
        scores["direct_identifier"] += 0.9
        reasons.append("high uniqueness ratio")
    elif 0.2 <= uniqueness_ratio < 0.95:
        scores["quasi_identifier"] += 0.5

    if var.dtype and ("int" in var.dtype or "float" in var.dtype):
        scores["quasi_identifier"] += 0.2

    val_text = _as_text(var.value_labels).split()
    if val_text:
        email_hits = sum(1 for v in val_text[:30] if EMAIL_REGEX.fullmatch(v))
        phone_hits = sum(1 for v in val_text[:30] if PHONE_REGEX.fullmatch(v))
        if email_hits > 0:
            scores["direct_identifier"] += 1.6
            reasons.append("email-like values")
        if phone_hits > 0:
            scores["direct_identifier"] += 1.0
            reasons.append("phone-like values")

    if all(v == 0.0 for v in scores.values()):
        scores["other"] = 0.5
        reasons.append("no strong identifier/QI/sensitive signals")

    if not reasons:
        reasons.append("keyword and profile heuristics")
    return scores, reasons
