from anonymizer.upload.orchestrator import run_upload_pipeline
from anonymizer.upload.codebook_parser import parse_codebook_bytes


def test_txt_codebook_supports_bullets_tabs_and_continuations():
    text = (
        "Variable descriptions\n"
        "- mass = K\u00f6rpergewicht\n"
        "KFmax\tmaximaler Knieflexionswinkel w\u00e4hrend der Wiederholung\n"
        "  Values: high, medium, low\n"
        "subID; subject ID for participant\n"
    )
    entries = parse_codebook_bytes(text.encode("utf-8"), "Readme_Codebook.txt")
    entry_map = {entry.variable_name: entry for entry in entries}

    assert entry_map["mass"].description == "K\u00f6rpergewicht"
    assert "Values: high, medium, low" in entry_map["KFmax"].description
    assert entry_map["subID"].description == "subject ID for participant"


def test_upload_dataset_plus_codebook_mode():
    csv_bytes = b"id,age,diagnosis\n1,30,a\n2,31,b\n3,31,a\n"
    codebook_bytes = (
        b"variable_name,variable_label,description\n"
        b"age,Age in years,Respondent age\n"
        b"diagnosis,Diagnosis,Self-reported diagnosis\n"
    )

    _, session = run_upload_pipeline(
        dataset_bytes=csv_bytes,
        dataset_filename="dataset.csv",
        codebook_bytes=codebook_bytes,
        codebook_filename="codebook.csv",
    )
    assert session.active_mode == "dataset_plus_codebook_mode"
    vc_map = {v.variable_name: v for v in session.variable_contexts}
    assert vc_map["age"].variable_label == "Age in years"
    assert vc_map["diagnosis"].description == "Self-reported diagnosis"
    assert vc_map["age"].metadata_confidence >= 0.8
    assert "dataset.csv" in vc_map["age"].source_files
    assert "codebook.csv" in vc_map["age"].source_files
    assert "metadata_confidence_below_1_manual_validation_still_recommended" in vc_map["age"].review_reasons


def test_additional_metadata_file_is_listed_as_source_file():
    csv_bytes = b"id,age\n1,30\n2,31\n"
    codebook_bytes = b"variable_name,description\nage,Respondent age\n"
    extra_meta = [(b"Study note: restricted health survey.", "study_metadata.txt")]

    _, session = run_upload_pipeline(
        dataset_bytes=csv_bytes,
        dataset_filename="dataset.csv",
        codebook_bytes=codebook_bytes,
        codebook_filename="codebook.csv",
        additional_metadata_files=extra_meta,
    )
    vc_map = {v.variable_name: v for v in session.variable_contexts}

    assert "dataset.csv" in vc_map["age"].source_files
    assert "codebook.csv" in vc_map["age"].source_files
    assert "study_metadata.txt" in vc_map["age"].source_files
    assert "additional_metadata_context_available" not in vc_map["age"].review_reasons


def test_codebook_with_nonstandard_headers_maps_to_dataset_columns():
    csv_bytes = b"subID,mass\nS001,70\nS002,80\n"
    codebook_bytes = (
        b"Field,Question,Values\n"
        b"subID,Subject ID for participant,\n"
        b"mass,Body weight in kg,\n"
    )

    _, session = run_upload_pipeline(
        dataset_bytes=csv_bytes,
        dataset_filename="dataset.csv",
        codebook_bytes=codebook_bytes,
        codebook_filename="codebook.csv",
    )
    vc_map = {v.variable_name: v for v in session.variable_contexts}

    assert session.active_mode == "dataset_plus_codebook_mode"
    assert vc_map["subID"].variable_label == "Subject ID for participant"
    assert vc_map["mass"].variable_label == "Body weight in kg"
    assert vc_map["subID"].metadata_confidence >= 0.8


def test_codebook_without_standard_variable_header_can_infer_variable_column():
    csv_bytes = b"subID,mass\nS001,70\nS002,80\n"
    codebook_bytes = (
        b"Code,Meaning\n"
        b"subID,Subject ID for participant\n"
        b"mass,Body weight in kg\n"
    )

    _, session = run_upload_pipeline(
        dataset_bytes=csv_bytes,
        dataset_filename="dataset.csv",
        codebook_bytes=codebook_bytes,
        codebook_filename="codebook.csv",
    )
    vc_map = {v.variable_name: v for v in session.variable_contexts}

    assert session.active_mode == "dataset_plus_codebook_mode"
    assert vc_map["subID"].description == "Subject ID for participant"
    assert vc_map["mass"].description == "Body weight in kg"


def test_txt_codebook_supports_equals_and_cp1252_text():
    text = (
        "Die Variablen bedeuten folgendes:\n"
        "subID = subject ID\n"
        "mass = Körpergewicht\n"
        "KFmax: maximaler Knieflexionswinkel während der Wiederholung\n"
    )
    entries = parse_codebook_bytes(text.encode("cp1252"), "Readme_Codebook.txt")
    entry_map = {entry.variable_name: entry for entry in entries}

    assert entry_map["subID"].description == "subject ID"
    assert entry_map["mass"].description == "Körpergewicht"
    assert "Knieflexionswinkel" in entry_map["KFmax"].description
