from anonymizer.recommendations import RecommendationInput, recommend_privacy_thresholds


def test_recommendation_low_risk_context():
    out = recommend_privacy_thresholds(
        RecommendationInput(
            release_mode="internal_research",
            dataset_sensitivity="low",
            quasi_identifier_count=1,
            quasi_identifier_types=["demographic"],
            has_sensitive_variables=False,
            dataset_size=5000,
            singleton_share=0.01,
            rare_category_share=0.05,
        )
    )
    assert out["risk_level"] in {"low", "medium"}
    assert out["suggested_k"] >= 2
    assert out["suggested_l"] >= 1
    assert out["human_review_required"] is True


def test_recommendation_medium_risk_context():
    out = recommend_privacy_thresholds(
        RecommendationInput(
            release_mode="restricted_share",
            dataset_sensitivity="medium",
            quasi_identifier_count=4,
            quasi_identifier_types=["demographic", "geographic"],
            has_sensitive_variables=True,
            dataset_size=2000,
            singleton_share=0.12,
            rare_category_share=0.2,
        )
    )
    assert out["risk_level"] in {"medium", "high"}
    assert out["suggested_k"] >= 5
    assert out["suggested_l"] >= 3


def test_recommendation_high_risk_context():
    out = recommend_privacy_thresholds(
        RecommendationInput(
            release_mode="public_release",
            dataset_sensitivity="high",
            quasi_identifier_count=8,
            quasi_identifier_types=["geographic", "temporal", "demographic"],
            has_sensitive_variables=True,
            dataset_size=350,
            singleton_share=0.35,
            rare_category_share=0.4,
        )
    )
    assert out["risk_level"] == "high"
    assert out["suggested_k"] >= 10
    assert out["suggested_l"] >= 4
    assert "no fixed k/l guarantees safety" in out["reason"]
