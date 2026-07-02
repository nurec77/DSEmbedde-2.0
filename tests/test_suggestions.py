import pandas as pd

from anonymizer.suggestions import (
    _generalize_age,
    apply_suggested_actions,
    apply_suggested_actions_with_policy,
    make_generalization_policy,
    suggest_action,
    suggest_action_with_context,
)


def test_suggest_action_identifier():
    action = suggest_action("email", "identifier", {"singleton_share": 0.0})
    assert "remove_column" in action


def test_apply_suggested_actions_removes_identifier():
    df = pd.DataFrame({"email": ["a@example.com"], "age": [30]})
    suggestions = {"email": "remove_column", "age": "generalize_to: age_group_10"}
    out = apply_suggested_actions(df, suggestions)
    assert "email" not in out.columns
    assert "age" in out.columns


def test_suggest_action_with_context_ml_zip_values():
    series = pd.Series(["8001", "3007", "4051", "1201"])
    action = suggest_action_with_context(
        col_name="location_code",
        classification="quasi_identifier",
        risk={"singleton_share": 0.0},
        series=series,
        profile={},
        ml_enabled=True,
    )
    assert "generalize_to: 3digit_prefix" in action
    assert "value_evidence: postal_code_pattern" in action


def test_apply_suggested_actions_with_custom_policy_age_step():
    df = pd.DataFrame({"age": [21, 24, 35, 39]})
    policy = make_generalization_policy(mode="custom", age_group_step=5)
    out = apply_suggested_actions_with_policy(df, {"age": "generalize_to: age_group"}, policy=policy)
    assert set(out["age"].tolist()) <= {"20-24", "35-39"}


def test_apply_suggested_actions_with_custom_policy_zip_prefix():
    df = pd.DataFrame({"zip": ["8001", "3011"]})
    policy = make_generalization_policy(mode="custom", zip_prefix_len=2)
    out = apply_suggested_actions_with_policy(df, {"zip": "generalize_to: digit_prefix"}, policy=policy)
    assert out["zip"].tolist() == ["80***", "30***"]


def test_birth_year_not_misdetected_as_zip_prefix():
    series = pd.Series([2001, 1942, 1959, 1987, 1974])
    action = suggest_action_with_context(
        col_name="birth_year",
        classification="quasi_identifier",
        risk={"singleton_share": 0.0},
        series=series,
        profile={},
        ml_enabled=True,
    )
    assert "generalize_to: year_group_10" in action
    assert "digit_prefix" not in action


def test_generalize_to_year_keeps_explicit_year_values():
    df = pd.DataFrame({"birth_year": [1942, 1959, 1970, 2001]})
    out = apply_suggested_actions_with_policy(df, {"birth_year": "generalize_to: year"})
    assert out["birth_year"].tolist() == ["1942", "1959", "1970", "2001"]


def test_generalize_to_year_group_uses_same_range_logic_as_age_group():
    df = pd.DataFrame({"birth_year": [1942, 1959, 1970, 2001]})
    out = apply_suggested_actions_with_policy(df, {"birth_year": "generalize_to: year_group_10"})
    assert out["birth_year"].tolist() == ["1940-1949", "1950-1959", "1970-1979", "2000-2009"]


def test_generalize_age_with_step_15_has_valid_bins_and_labels():
    series = pd.Series([20, 35, 49, 60, 74, 89])
    out = _generalize_age(series, step=15)
    assert len(out) == len(series)
    assert out.notna().all()


def test_numeric_bucketization_handles_decimal_ranges_without_duplicate_labels():
    df = pd.DataFrame({"mass": [60.1, 60.2, 60.3, 60.4, 60.5, 60.6]})
    out = apply_suggested_actions_with_policy(df, {"mass": "generalize_or_bucketize"})

    assert len(out) == len(df)
    assert out["mass"].notna().all()
