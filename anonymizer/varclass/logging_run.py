from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from .schemas import ClassificationConfig, DatasetMetadata, RunRecord


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]


def ensure_run_dir(base_output_dir: str, run_id: str) -> str:
    run_dir = os.path.join(base_output_dir, "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def build_run_record(
    run_id: str,
    config: ClassificationConfig,
    dataset_meta: DatasetMetadata,
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        config=asdict(config),
        model={
            "semantic_enabled": config.semantic_enabled,
            "semantic_model_name": config.semantic_model_name,
        },
        input_snapshot=asdict(dataset_meta),
        prompt_log=[],
        semantic_raw_outputs=[],
        semantic_parsed_outputs=[],
        final_predictions=[],
    )


def write_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def persist_run_artifacts(run_dir: str, record: RunRecord) -> None:
    write_json(os.path.join(run_dir, "run_record.json"), asdict(record))
    write_json(os.path.join(run_dir, "config.json"), record.config)
    write_json(os.path.join(run_dir, "input_snapshot.json"), record.input_snapshot)
    write_json(os.path.join(run_dir, "prompt_log.json"), record.prompt_log)
    write_json(os.path.join(run_dir, "semantic_raw_outputs.json"), record.semantic_raw_outputs)
    write_json(os.path.join(run_dir, "semantic_parsed_outputs.json"), record.semantic_parsed_outputs)
    write_json(os.path.join(run_dir, "final_predictions.json"), record.final_predictions)
    with open(os.path.join(run_dir, "run.log"), "w", encoding="utf-8") as f:
        f.write(f"run_id={record.run_id}\n")
        f.write(f"timestamp_utc={record.timestamp_utc}\n")
        f.write(f"model={record.model}\n")
        f.write("artifacts=config,input_snapshot,prompt_log,semantic_raw_outputs,semantic_parsed_outputs,final_predictions\n")
