from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from anonymizer.varclass.pipeline import classify_dataset_metadata, classify_from_dataframe
from anonymizer.varclass.schemas import ClassificationConfig, DatasetMetadata, VariableMetadata


def _load_metadata_json(path: str) -> DatasetMetadata:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    variables = [VariableMetadata(**item) for item in payload.get("variables", [])]
    return DatasetMetadata(
        dataset_id=payload.get("dataset_id", "dataset"),
        dataset_description=payload.get("dataset_description", ""),
        variables=variables,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Metadata-first variable classification tool.")
    parser.add_argument("--input-csv", help="Path to input CSV.")
    parser.add_argument("--input-metadata-json", help="Path to dataset metadata JSON.")
    parser.add_argument("--sep", default=",", help="CSV separator.")
    parser.add_argument("--mode", choices=["single_label", "flexible"], default="single_label")
    parser.add_argument("--label-set-mode", choices=["base", "extended"], default="base")
    parser.add_argument("--semantic-enabled", action="store_true", help="Enable semantic model scoring.")
    parser.add_argument(
        "--prompt-variant",
        default="context_rich_prompt",
        choices=[
            "strict_single_label_prompt",
            "multi_label_prompt",
            "context_rich_prompt",
            "minimal_metadata_prompt",
            "expert_like_prompt",
        ],
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=500)
    parser.add_argument("--output-dir", default="outputs", help="Output directory.")
    parser.add_argument("--dataset-id", default="dataset")
    parser.add_argument("--dataset-description", default="")
    args = parser.parse_args()

    if not args.input_csv and not args.input_metadata_json:
        parser.error("Provide either --input-csv or --input-metadata-json")

    cfg = ClassificationConfig(
        mode=args.mode,
        label_set_mode=args.label_set_mode,
        semantic_enabled=args.semantic_enabled,
        prompt_variant=args.prompt_variant,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )
    os.makedirs(args.output_dir, exist_ok=True)

    if args.input_metadata_json:
        dataset_meta = _load_metadata_json(args.input_metadata_json)
        results, run_meta = classify_dataset_metadata(dataset_meta, config=cfg, output_dir=args.output_dir)
        result_df = pd.DataFrame([r.__dict__ for r in results])
    else:
        df = pd.read_csv(args.input_csv, sep=args.sep)
        result_df, run_meta = classify_from_dataframe(
            df=df,
            dataset_id=args.dataset_id,
            dataset_description=args.dataset_description,
            config=cfg,
            output_dir=args.output_dir,
        )

    out_csv = os.path.join(args.output_dir, "varclass_predictions.csv")
    result_df.to_csv(out_csv, index=False)
    print(f"Saved predictions: {out_csv}")
    print(f"Run ID: {run_meta.get('run_id')}")
    print(f"Run artifacts: {run_meta.get('run_dir', 'logging disabled')}")


if __name__ == "__main__":
    main()
