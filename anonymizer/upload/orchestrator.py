from __future__ import annotations

from dataclasses import asdict
from typing import List, Tuple

import pandas as pd

from .codebook_parser import parse_codebook_bytes
from .consistency import evaluate_consistency
from .dataset_parser import parse_dataset_bytes
from .merger import build_variable_contexts
from .metadata_parser import merge_additional_metadata_texts, parse_additional_metadata_bytes
from .mode import determine_mode
from .schemas import UploadAnalysisSession, UploadedFileInfo


def run_upload_pipeline(
    dataset_bytes: bytes,
    dataset_filename: str,
    sep: str = ",",
    encoding: str = "utf-8-sig",
    codebook_bytes: bytes | None = None,
    codebook_filename: str | None = None,
    additional_metadata_files: List[Tuple[bytes, str]] | None = None,
) -> tuple[pd.DataFrame, UploadAnalysisSession]:
    """
    Parse uploads and build unified variable context.
    """
    detected: List[UploadedFileInfo] = []
    additional_metadata_files = additional_metadata_files or []

    df, profiles = parse_dataset_bytes(dataset_bytes, filename=dataset_filename, sep=sep, encoding=encoding)
    detected.append(
        UploadedFileInfo(
            filename=dataset_filename,
            file_type="dataset",
            format=dataset_filename.split(".")[-1].lower(),
            required=True,
            parsed_successfully=True,
            notes=[],
        )
    )

    codebook_entries = []
    if codebook_bytes and codebook_filename:
        codebook_entries = parse_codebook_bytes(
            codebook_bytes,
            codebook_filename,
            dataset_columns=[p.variable_name for p in profiles],
        )
        codebook_notes = [f"entries={len(codebook_entries)}"]
        if not codebook_entries:
            codebook_notes.append("No variable entries could be parsed from this codebook.")
        detected.append(
            UploadedFileInfo(
                filename=codebook_filename,
                file_type="codebook",
                format=codebook_filename.split(".")[-1].lower(),
                required=False,
                parsed_successfully=True,
                notes=codebook_notes,
            )
        )

    metadata_maps = []
    for meta_bytes, meta_name in additional_metadata_files:
        parsed = parse_additional_metadata_bytes(meta_bytes, meta_name)
        metadata_maps.append(parsed)
        detected.append(
            UploadedFileInfo(
                filename=meta_name,
                file_type="metadata",
                format=meta_name.split(".")[-1].lower(),
                required=False,
                parsed_successfully=True,
                notes=[],
            )
        )
    merged_metadata_note = merge_additional_metadata_texts(metadata_maps)

    merge_report = evaluate_consistency([p.variable_name for p in profiles], codebook_entries)
    contexts = build_variable_contexts(
        profiles,
        codebook_entries,
        merge_report,
        dataset_filename=dataset_filename,
        codebook_filename=codebook_filename,
        additional_metadata_note=merged_metadata_note,
        additional_metadata_filenames=[name for _, name in additional_metadata_files],
    )

    active_mode = determine_mode(
        has_dataset=True,
        has_codebook=bool(codebook_entries),
        has_additional_metadata=bool(additional_metadata_files),
    )
    user_messages = [
        "Dataset is mandatory and was used as primary source.",
        "Codebook/metadata are additive context and do not replace dataset data.",
    ]
    if active_mode == "dataset_only_mode":
        user_messages.append("Running in dataset-only mode: semantic confidence may be lower.")
    elif active_mode == "dataset_plus_codebook_mode":
        user_messages.append("Running in dataset + codebook mode: richer context for classification.")
    else:
        user_messages.append("Running in enriched metadata mode: additional context included.")

    session = UploadAnalysisSession(
        detected_files=detected,
        active_mode=active_mode,
        dataset_required_satisfied=True,
        variable_contexts=contexts,
        inconsistencies=merge_report.inconsistencies,
        user_messages=user_messages,
    )
    return df, session


def session_to_dataframe(session: UploadAnalysisSession) -> pd.DataFrame:
    return pd.DataFrame([asdict(v) for v in session.variable_contexts])
