from anonymizer.upload.orchestrator import run_upload_pipeline


def test_upload_inconsistency_flag_for_codebook_only_variable():
    csv_bytes = b"id,age\n1,30\n2,31\n"
    codebook_bytes = (
        b"variable_name,variable_label,description\n"
        b"age,Age in years,Respondent age\n"
        b"income,Income,Monthly income\n"
    )

    _, session = run_upload_pipeline(
        dataset_bytes=csv_bytes,
        dataset_filename="dataset.csv",
        codebook_bytes=codebook_bytes,
        codebook_filename="codebook.csv",
    )
    assert any("codebook variables not found in dataset" in x for x in session.inconsistencies)

