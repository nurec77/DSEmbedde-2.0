#!/usr/bin/env python3
"""
Entry point for the anonymization preprocessing tool.
"""
import argparse
import logging

from anonymizer import run as run_anonymizer


def parse_args():
    parser = argparse.ArgumentParser(description="Anonymization preprocessing tool")
    parser.add_argument("--input", "-i", required=True, help="Input dataset path (CSV)")
    parser.add_argument(
        "--output-dir",
        "-o",
        default="outputs",
        help="Directory where outputs (metadata and preview) are stored",
    )
    parser.add_argument("--sep", default=",", help="CSV delimiter (default: ,)")
    parser.add_argument(
        "--steps",
        "-s",
        nargs="*",
        default=["load", "profile", "classify", "risk", "export", "preview"],
        help="Pipeline steps to run (default: all)",
    )
    parser.add_argument("--encoding", help="File encoding; if omitted, utf-8-sig/utf-16/latin1 are tried")
    parser.add_argument("--ml-enabled", action="store_true", help="Enable local embedding-based classification")
    parser.add_argument(
        "--ml-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Embedding model name/path for optional ML classification",
    )
    parser.add_argument("--no-preview", action="store_true", help="Disable preview file generation")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")
    result = run_anonymizer(
        input_path=args.input,
        output_dir=args.output_dir,
        sep=args.sep,
        encoding=args.encoding,
        generate_preview=not args.no_preview,
        steps=args.steps,
        ml_enabled=args.ml_enabled,
        ml_model=args.ml_model,
    )
    classifications = result.get("classifications", {})
    n_cols = len(classifications)
    n_id = sum(1 for v in classifications.values() if v == "identifier")
    n_qi = sum(1 for v in classifications.values() if v == "quasi_identifier")
    n_sensitive = sum(1 for v in classifications.values() if v == "sensitive")

    print("\n=== Summary ===")
    print(f"columns_metadata.csv: {result.get('metadata_path')}")
    if result.get("preview_path"):
        print(f"transformed_preview.csv: {result.get('preview_path')} (example generalization)")
    print(f"Columns: {n_cols} | identifiers: {n_id} | quasi-identifiers: {n_qi} | sensitive: {n_sensitive}")
    print("Important fields in columns_metadata.csv:")
    print(" - column: column name")
    print(" - dtype: pandas dtype")
    print(" - classification: identifier / quasi_identifier / sensitive / insensitive / unknown_or_free_text")
    print(" - n_unique, n_missing, pct_missing: profiling")
    print(" - min_count, singleton_share: risk indicators (identifier/quasi-identifier)")
    print(" - suggested_action: recommendation (for example remove_column, generalize_to: age_group_10)")
    print("\nRun again, example:")
    print(f"py -3 main.py --input {args.input} --output-dir {args.output_dir} --sep \"{args.sep}\" --verbose")


if __name__ == "__main__":
    main()
