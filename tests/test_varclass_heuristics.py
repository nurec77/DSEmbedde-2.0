from anonymizer.varclass.heuristics import score_variable_heuristics
from anonymizer.varclass.schemas import VariableMetadata


def test_heuristics_direct_identifier_signal():
    var = VariableMetadata(
        variable_name="email_address",
        value_labels={"a@test.com": "a@test.com"},
        n_total=10,
        n_unique=10,
    )
    scores, _ = score_variable_heuristics(var)
    assert scores["direct_identifier"] > scores["other"]


def test_heuristics_sensitive_signal():
    var = VariableMetadata(
        variable_name="diagnosis",
        variable_description="Medical diagnosis information",
        n_total=100,
        n_unique=5,
    )
    scores, _ = score_variable_heuristics(var)
    assert scores["sensitive_variable"] >= scores["other"]

