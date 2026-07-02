from anonymizer.varclass.postprocess import choose_prediction, merge_scores
from anonymizer.varclass.schemas import ClassificationConfig


def test_postprocess_single_label():
    cfg = ClassificationConfig(mode="single_label", semantic_enabled=False)
    merged = merge_scores(
        heuristic_scores={"direct_identifier": 1.2, "quasi_identifier": 0.2, "sensitive_variable": 0.1, "other": 0.1},
        semantic_scores={"direct_identifier": 0.0, "quasi_identifier": 0.0, "sensitive_variable": 0.0, "other": 0.0},
        config=cfg,
    )
    label, confidence, _, _ = choose_prediction(merged, cfg)
    assert label == "direct_identifier"
    assert confidence > 0.5


def test_postprocess_flexible_allows_alternative():
    cfg = ClassificationConfig(mode="flexible", ambiguity_margin=0.2)
    merged = {"direct_identifier": 0.42, "quasi_identifier": 0.39, "sensitive_variable": 0.1, "other": 0.09}
    _, _, alternative, needs_review = choose_prediction(merged, cfg)
    assert alternative == "quasi_identifier"
    assert needs_review is True

