from anonymizer.varclass.schemas import ClassificationConfig, DatasetMetadata, VariableMetadata


def test_schema_defaults():
    cfg = ClassificationConfig()
    assert cfg.mode in {"single_label", "flexible"}
    assert 0.0 <= cfg.review_confidence_threshold <= 1.0


def test_dataset_metadata_container():
    var = VariableMetadata(variable_name="age", n_total=100, n_unique=40)
    ds = DatasetMetadata(dataset_id="d1", variables=[var])
    assert ds.dataset_id == "d1"
    assert ds.variables[0].variable_name == "age"

