from streamlit_app import (
    _classification_confidence_label,
    _context_quality_label,
    _review_priority_indicator,
    _score_100,
)


def test_score_100_converts_fractional_confidence():
    assert _score_100(0.45) == 45
    assert _score_100(0.85) == 85
    assert _score_100(1.2) == 1
    assert _score_100(120) == 100


def test_context_quality_labels_match_current_source_logic():
    assert _context_quality_label(0.45).startswith("Low (45/100)")
    assert _context_quality_label(0.60).startswith("Medium (60/100)")
    assert _context_quality_label(0.80).startswith("Good (80/100)")
    assert _context_quality_label(0.85).startswith("Strong (85/100)")


def test_classification_confidence_label_is_user_friendly():
    assert _classification_confidence_label(0.49).startswith("Low (49/100)")
    assert _classification_confidence_label(0.69).startswith("Medium (69/100)")
    assert _classification_confidence_label(0.70).startswith("High (70/100)")
    assert _classification_confidence_label(0.90).startswith("Very high (90/100)")


def test_review_priority_indicator_uses_plain_text_scale():
    assert "HIGH review need" in _review_priority_indicator("high", True, 0.45)
    assert "45/100" in _review_priority_indicator("high", True, 0.45)
    assert "LOW review need" in _review_priority_indicator("low", False, 0.85)
