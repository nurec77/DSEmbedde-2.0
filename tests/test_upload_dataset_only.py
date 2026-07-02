from anonymizer.upload.orchestrator import run_upload_pipeline


def test_upload_dataset_only_mode():
    csv_bytes = b"id,age,diagnosis\n1,30,a\n2,31,b\n3,31,a\n"
    df, session = run_upload_pipeline(
        dataset_bytes=csv_bytes,
        dataset_filename="dataset.csv",
        sep=",",
        encoding="utf-8-sig",
    )
    assert len(df) == 3
    assert session.active_mode == "dataset_only_mode"
    assert session.dataset_required_satisfied is True
    assert len(session.variable_contexts) == 3
    # no codebook -> lower metadata confidence
    assert all(v.metadata_confidence <= 0.5 for v in session.variable_contexts)

