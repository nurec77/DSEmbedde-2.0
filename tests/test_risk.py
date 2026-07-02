import pandas as pd

from anonymizer.risk import enforce_constraints_with_details, evaluate_k_anonymity, evaluate_l_diversity


def test_k_anonymity_detects_violation():
    df = pd.DataFrame(
        {
            "age_group": ["20-29", "20-29", "30-39"],
            "zip3": ["800", "800", "801"],
            "diagnosis": ["a", "b", "a"],
        }
    )
    res = evaluate_k_anonymity(df, ["age_group", "zip3"], k=2)
    assert res["satisfied"] is False
    assert len(res["failing_groups"]) >= 1


def test_l_diversity_basic():
    df = pd.DataFrame(
        {
            "age_group": ["20-29", "20-29", "20-29"],
            "zip3": ["800", "800", "800"],
            "diagnosis": ["a", "a", "a"],
        }
    )
    res = evaluate_l_diversity(df, ["age_group", "zip3"], "diagnosis", l=2)
    assert res["satisfied"] is False


def test_adaptive_enforcement_recovers_from_all_unique_text_qi():
    df = pd.DataFrame(
        {
            "occupation": ["A", "B", "C", "D", "E", "F"],
            "diagnosis": ["x", "x", "x", "x", "x", "x"],
        }
    )
    res = enforce_constraints_with_details(
        df=df,
        qi_columns=["occupation"],
        sensitive_col=None,
        k=2,
        l=None,
    )
    assert isinstance(res, dict)
    assert "dataframe" in res
    assert len(res["dataframe"]) > 0
    assert res["satisfied"] is True
