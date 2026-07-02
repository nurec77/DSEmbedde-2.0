from __future__ import annotations

import json
from typing import Dict, List

import pandas as pd

from .schemas import CLASS_LABELS


def load_gold_labels(path: str) -> Dict[str, str]:
    """
    Load expert labels as map: variable_name -> class.
    Supports JSON ({var: class}) or CSV (columns: variable_name, gold_label).
    """
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {str(k): str(v) for k, v in data.items()}

    df = pd.read_csv(path)
    if not {"variable_name", "gold_label"}.issubset(df.columns):
        raise ValueError("CSV gold labels must contain columns: variable_name, gold_label")
    return {str(r["variable_name"]): str(r["gold_label"]) for _, r in df.iterrows()}


def align_predictions_with_gold(predictions: List[dict], gold_map: Dict[str, str]) -> pd.DataFrame:
    rows = []
    for pred in predictions:
        name = str(pred["variable_name"])
        if name not in gold_map:
            continue
        rows.append(
            {
                "variable_name": name,
                "predicted": pred["predicted_class"],
                "gold": gold_map[name],
                "needs_human_review": bool(pred.get("needs_human_review", False)),
            }
        )
    return pd.DataFrame(rows)


def compute_metrics(aligned: pd.DataFrame) -> dict:
    if aligned.empty:
        return {"n": 0, "accuracy": None, "macro_f1": None, "per_class": {}}

    correct = (aligned["predicted"] == aligned["gold"]).sum()
    accuracy = float(correct / len(aligned))
    per_class = {}
    f1_values = []

    for c in CLASS_LABELS:
        tp = int(((aligned["predicted"] == c) & (aligned["gold"] == c)).sum())
        fp = int(((aligned["predicted"] == c) & (aligned["gold"] != c)).sum())
        fn = int(((aligned["predicted"] != c) & (aligned["gold"] == c)).sum())

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[c] = {"precision": precision, "recall": recall, "f1": f1}
        f1_values.append(f1)

    review_rate = float(aligned["needs_human_review"].mean()) if "needs_human_review" in aligned.columns else 0.0
    return {
        "n": int(len(aligned)),
        "accuracy": accuracy,
        "macro_f1": float(sum(f1_values) / len(f1_values)),
        "review_rate": review_rate,
        "per_class": per_class,
        "confusion_matrix": compute_confusion_matrix(aligned),
    }


def export_eval_report(path: str, metrics: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


def compute_confusion_matrix(aligned: pd.DataFrame) -> dict:
    if aligned.empty:
        return {}
    mat = pd.crosstab(aligned["gold"], aligned["predicted"], dropna=False)
    return {
        str(i): {str(c): int(mat.loc[i, c]) for c in mat.columns}
        for i in mat.index
    }


def cohen_kappa_hook(rater_a: list[str], rater_b: list[str]) -> float | None:
    try:
        from sklearn.metrics import cohen_kappa_score  # type: ignore
    except Exception:
        return None
    return float(cohen_kappa_score(rater_a, rater_b))


def krippendorff_alpha_hook(ratings_matrix: list[list[str]]) -> float | None:
    """
    Optional hook. Returns None if library not installed.
    """
    try:
        import krippendorff  # type: ignore
    except Exception:
        return None
    return float(krippendorff.alpha(reliability_data=ratings_matrix, level_of_measurement="nominal"))


def compute_run_stability(prediction_runs: list[pd.DataFrame]) -> dict:
    """
    Compare repeated runs by agreement on predicted_class per variable.
    """
    if len(prediction_runs) < 2:
        return {"n_runs": len(prediction_runs), "pairwise_agreement_mean": None}
    agreements: list[float] = []
    for i in range(len(prediction_runs)):
        for j in range(i + 1, len(prediction_runs)):
            a = prediction_runs[i][["variable_name", "predicted_class"]].rename(columns={"predicted_class": "a"})
            b = prediction_runs[j][["variable_name", "predicted_class"]].rename(columns={"predicted_class": "b"})
            merged = a.merge(b, on="variable_name", how="inner")
            if merged.empty:
                continue
            agreements.append(float((merged["a"] == merged["b"]).mean()))
    return {
        "n_runs": len(prediction_runs),
        "pairwise_agreement_mean": float(sum(agreements) / len(agreements)) if agreements else None,
    }


def simple_bias_by_group(aligned: pd.DataFrame, group_series: pd.Series) -> dict:
    """
    Hook for subgroup accuracy checks.
    `group_series` must align with `aligned` rows.
    """
    if aligned.empty or len(group_series) != len(aligned):
        return {}
    tmp = aligned.copy()
    tmp["group"] = group_series.values
    out = {}
    for g, part in tmp.groupby("group"):
        out[str(g)] = float((part["predicted"] == part["gold"]).mean()) if len(part) else None
    return out
