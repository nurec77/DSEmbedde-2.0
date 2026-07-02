from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class RecommendationInput:
    release_mode: str
    dataset_sensitivity: str
    quasi_identifier_count: int
    quasi_identifier_types: List[str]
    has_sensitive_variables: bool
    dataset_size: int
    singleton_share: float
    rare_category_share: float


def infer_qi_types(qi_columns: List[str]) -> List[str]:
    """
    Infer coarse QI type groups from column names.
    """
    types = set()
    for c in qi_columns:
        lc = c.lower()
        if any(k in lc for k in ["age", "alter", "gender", "sex", "birth", "dob"]):
            types.add("demographic")
        if any(k in lc for k in ["zip", "plz", "city", "region", "country", "kanton", "ort"]):
            types.add("geographic")
        if any(k in lc for k in ["date", "jahr", "year", "month", "day", "time"]):
            types.add("temporal")
        if any(k in lc for k in ["income", "einkommen", "job", "occupation", "education", "bildung"]):
            types.add("socioeconomic")
    if not types and qi_columns:
        types.add("mixed")
    return sorted(types)


def _bounded(value: int, lower: int, upper: int) -> int:
    return max(lower, min(upper, value))


def recommend_privacy_thresholds(inp: RecommendationInput) -> Dict[str, object]:
    """
    Advisory k/l recommendation.
    Important: recommendations are context-dependent guidance, not guarantees.
    """
    release = inp.release_mode.lower().strip()
    sensitivity = inp.dataset_sensitivity.lower().strip()

    base_k_map = {
        "internal_research": 3,
        "restricted_share": 5,
        "public_release": 10,
    }
    base_k = base_k_map.get(release, 5)

    if not inp.has_sensitive_variables:
        base_l = 1
    else:
        base_l_map = {"low": 2, "medium": 3, "high": 4}
        base_l = base_l_map.get(sensitivity, 3)

    risk_score = 0
    reasons: List[str] = []

    if inp.quasi_identifier_count >= 6:
        base_k += 2
        risk_score += 2
        reasons.append("many quasi-identifiers increase linkage risk")
    elif inp.quasi_identifier_count >= 3:
        base_k += 1
        risk_score += 1
        reasons.append("multiple quasi-identifiers present")

    if any(t in inp.quasi_identifier_types for t in ["geographic", "temporal"]):
        base_k += 1
        risk_score += 1
        reasons.append("geographic/temporal quasi-identifiers can be highly identifying")

    if inp.singleton_share > 0.2:
        base_k += 2
        base_l += 1
        risk_score += 3
        reasons.append("high singleton share indicates strong uniqueness risk")
    elif inp.singleton_share > 0.1:
        base_k += 1
        risk_score += 1
        reasons.append("moderate singleton share detected")

    if inp.rare_category_share > 0.25:
        base_k += 1
        risk_score += 1
        reasons.append("many rare categories increase re-identification risk")

    if inp.dataset_size < 500:
        risk_score += 1
        reasons.append("small dataset size can make robust anonymity harder")
    elif inp.dataset_size > 10000:
        base_k += 1
        reasons.append("larger dataset can support stricter k")

    if release == "public_release":
        risk_score += 2
        reasons.append("public release mode requires stricter privacy posture")

    if inp.has_sensitive_variables:
        risk_score += 1
        reasons.append("sensitive variables are present")

    if sensitivity == "high":
        base_l += 1
        risk_score += 2
        reasons.append("high dataset sensitivity suggests stronger l-diversity")
    elif sensitivity == "medium":
        risk_score += 1
        reasons.append("medium dataset sensitivity requires context-aware caution")

    suggested_k = _bounded(base_k, 2, 20)
    suggested_l = _bounded(base_l, 1, 10)

    if risk_score >= 7:
        risk_level = "high"
    elif risk_score >= 4:
        risk_level = "medium"
    else:
        risk_level = "low"

    # confidence reflects quality of structured context, not correctness guarantee
    confidence = 0.65
    if inp.quasi_identifier_count > 0:
        confidence += 0.05
    if inp.dataset_size > 0:
        confidence += 0.05
    if inp.singleton_share >= 0:
        confidence += 0.05
    confidence = float(min(0.9, confidence))

    reason = (
        "Advisory recommendation based on release mode, sensitivity, quasi-identifier structure, "
        "dataset size, and uniqueness/rarity signals. "
        + ("; ".join(reasons) if reasons else "limited risk signals detected")
        + ". Human validation required; no fixed k/l guarantees safety in all contexts."
    )

    return {
        "suggested_k": suggested_k,
        "suggested_l": suggested_l,
        "risk_level": risk_level,
        "reason": reason,
        "confidence": round(confidence, 2),
        "human_review_required": True,
    }


def recommend_from_dataset(
    classifications: Dict[str, str],
    risk_metrics: Dict[str, Dict[str, float]],
    dataset_size: int,
    release_mode: str,
    dataset_sensitivity: str,
) -> Dict[str, object]:
    qi_columns = [c for c, cl in classifications.items() if cl == "quasi_identifier"]
    sensitive_columns = [c for c, cl in classifications.items() if cl == "sensitive"]
    qi_types = infer_qi_types(qi_columns)

    singleton_values = [risk_metrics.get(c, {}).get("singleton_share", 0.0) for c in qi_columns]
    singleton_share = float(max(singleton_values)) if singleton_values else 0.0
    rare_flags = [1 for c in qi_columns if (risk_metrics.get(c, {}).get("min_count", 9999) <= 2)]
    rare_category_share = float(len(rare_flags) / len(qi_columns)) if qi_columns else 0.0

    return recommend_privacy_thresholds(
        RecommendationInput(
            release_mode=release_mode,
            dataset_sensitivity=dataset_sensitivity,
            quasi_identifier_count=len(qi_columns),
            quasi_identifier_types=qi_types,
            has_sensitive_variables=len(sensitive_columns) > 0,
            dataset_size=dataset_size,
            singleton_share=singleton_share,
            rare_category_share=rare_category_share,
        )
    )
