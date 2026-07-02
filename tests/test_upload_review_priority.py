from anonymizer.upload.orchestrator import run_upload_pipeline


def _vc_map(session):
    return {v.variable_name: v for v in session.variable_contexts}


def test_low_confidence_triggers_high_priority_review():
    csv_bytes = b"id,age\n1,30\n2,31\n"
    _, session = run_upload_pipeline(
        dataset_bytes=csv_bytes,
        dataset_filename="dataset.csv",
    )
    vmap = _vc_map(session)
    age_ctx = vmap["age"]
    assert age_ctx.metadata_confidence < 0.5
    assert age_ctx.needs_human_review is True
    assert age_ctx.review_priority == "high"


def test_medium_confidence_triggers_medium_priority_review():
    csv_bytes = b"id,age\n1,30\n2,31\n"
    extra_meta = [(b"Study note: demographics survey.", "study_notes.txt")]
    _, session = run_upload_pipeline(
        dataset_bytes=csv_bytes,
        dataset_filename="dataset.csv",
        additional_metadata_files=extra_meta,
    )
    vmap = _vc_map(session)
    age_ctx = vmap["age"]
    assert 0.5 <= age_ctx.metadata_confidence <= 0.7
    assert age_ctx.needs_human_review is True
    assert age_ctx.review_priority == "medium"


def test_high_confidence_sets_low_priority_without_review():
    csv_bytes = b"id,age\n1,30\n2,31\n"
    codebook_bytes = b"variable_name,variable_label,description\nage,Age in years,Respondent age\n"
    _, session = run_upload_pipeline(
        dataset_bytes=csv_bytes,
        dataset_filename="dataset.csv",
        codebook_bytes=codebook_bytes,
        codebook_filename="codebook.csv",
    )
    vmap = _vc_map(session)
    age_ctx = vmap["age"]
    assert age_ctx.metadata_confidence > 0.7
    assert age_ctx.needs_human_review is False
    assert age_ctx.review_priority == "low"
    assert "metadata_confidence_below_1_manual_validation_still_recommended" in age_ctx.review_reasons


def test_ambiguity_always_requires_review():
    csv_bytes = b"income_religion_mix\nhigh christian\nlow none\n"
    codebook_bytes = (
        b"variable_name,variable_label,description\n"
        b"income_religion_mix,Income and religion mix,Contains income and religion context\n"
    )
    _, session = run_upload_pipeline(
        dataset_bytes=csv_bytes,
        dataset_filename="dataset.csv",
        codebook_bytes=codebook_bytes,
        codebook_filename="codebook.csv",
    )
    ctx = _vc_map(session)["income_religion_mix"]
    assert ctx.needs_human_review is True
    assert ctx.review_priority == "high"
    assert "ambiguous_classification_signals" in ctx.review_reasons
