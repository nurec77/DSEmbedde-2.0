import pandas as pd

from anonymizer.classifier import classify_all_columns, is_strict_identifier_column_name, name_hint_category
from anonymizer.profiler import profile_dataframe


def test_classifier_detects_identifier_and_sensitive():
    df = pd.DataFrame(
        {
            "email": ["a@example.com", "b@example.com", "c@example.com"],
            "diagnose": ["x", "y", "z"],
            "age": [22, 23, 24],
        }
    )
    profiles = profile_dataframe(df)
    labels, confidences = classify_all_columns(df, profiles)

    assert labels["email"] == "identifier"
    assert labels["diagnose"] == "sensitive"
    assert labels["age"] in {"quasi_identifier", "identifier"}
    assert 0.0 <= confidences["email"] <= 1.0


def test_full_name_is_identifier():
    df = pd.DataFrame(
        {
            "full_name": ["Max Muster", "Anna Keller", "Luca Frei"],
            "zip": [8001, 8002, 8001],
        }
    )
    profiles = profile_dataframe(df)
    labels, _ = classify_all_columns(df, profiles)
    assert is_strict_identifier_column_name("full_name") is True
    assert labels["full_name"] == "identifier"


def test_codebook_context_can_classify_cryptic_variable_names():
    df = pd.DataFrame(
        {
            "subID": ["S001", "S002", "S003"],
            "mass": [70.0, 82.5, 63.2],
        }
    )
    profiles = profile_dataframe(df)
    for profile in profiles:
        if profile["column"] == "subID":
            profile["description"] = "subject ID for participant"
        if profile["column"] == "mass":
            profile["description"] = "K\u00f6rpergewicht / body weight in kg"

    labels, confidences = classify_all_columns(df, profiles)

    assert labels["subID"] == "identifier"
    assert labels["mass"] == "quasi_identifier"
    assert confidences["subID"] >= 0.7
    assert confidences["mass"] >= 0.7


def test_health_and_location_not_misclassified_as_identifier():
    df = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "doctor_visits_last_12m_cat": ["0", "1-2", "3-5", "0"],
            "hospital_stays_last_12m_cat": ["0", "1", "0", "2"],
            "flu_vaccinated_last_12m": ["yes", "no", "yes", "no"],
            "canton": ["ZH", "BE", "ZH", "GE"],
        }
    )
    profiles = profile_dataframe(df)
    labels, _ = classify_all_columns(df, profiles)

    assert labels["person_id"] == "identifier"
    assert labels["doctor_visits_last_12m_cat"] != "identifier"
    assert labels["hospital_stays_last_12m_cat"] != "identifier"
    assert labels["flu_vaccinated_last_12m"] != "identifier"
    assert labels["canton"] == "quasi_identifier"


def test_demographic_and_health_columns_are_not_default_insensitive():
    df = pd.DataFrame(
        {
            "canton": ["ZG", "SH", "GE", "ZH"],
            "urbanization": ["urban", "rural", "semi-urban", "urban"],
            "marital_status": ["single", "married", "divorced", "single"],
            "household_size": [1, 2, 4, 3],
            "children_category": ["0", "1", "2", "3+"],
            "education_level": ["bachelor", "master", "phd", "bachelor"],
            "employment_status": ["full_time", "part_time", "retired", "full_time"],
            "sector": ["retail", "health", "public", "retail"],
            "chronic_conditions_category": ["none", "1", "2", "1"],
            "bmi_category": ["normal", "overweight", "obese", "normal"],
        }
    )
    profiles = profile_dataframe(df)
    labels, _ = classify_all_columns(df, profiles)

    assert labels["canton"] == "quasi_identifier"
    assert labels["urbanization"] == "quasi_identifier"
    assert labels["marital_status"] == "quasi_identifier"
    assert labels["household_size"] == "quasi_identifier"
    assert labels["children_category"] == "quasi_identifier"
    assert labels["education_level"] == "quasi_identifier"
    assert labels["employment_status"] == "quasi_identifier"
    assert labels["sector"] == "quasi_identifier"
    assert labels["chronic_conditions_category"] == "sensitive"
    assert labels["bmi_category"] == "sensitive"


def test_additional_health_lifestyle_name_hints():
    assert name_hint_category("chronic_conditions_category") == "sensitive"
    assert name_hint_category("bmi_category") == "sensitive"
    assert name_hint_category("smoking_status") == "sensitive"
    assert name_hint_category("alcohol_frequency") == "sensitive"
    assert name_hint_category("physical_activity_level") == "sensitive"
    assert name_hint_category("main_stress_source") == "sensitive"
    assert name_hint_category("has_regular_GP") == "sensitive"
    assert name_hint_category("wearable_brand") == "quasi_identifier"
    assert name_hint_category("digital_literacy_level") == "quasi_identifier"
