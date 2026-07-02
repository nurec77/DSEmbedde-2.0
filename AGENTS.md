# AGENTS.md

## Purpose

This file defines practical engineering guardrails for contributors working on this repository.

## Scope

- Keep the existing preprocessing app stable (`main.py`, `streamlit_app.py`, `anonymizer/*`).
- Build new variable-classification work in `anonymizer/varclass/` as modular components.

## Core Principles

- Metadata-first classification
- Context-dependent decisions
- Explicit ambiguity handling (`needs_human_review`)
- Reproducibility by default (logged prompts, model metadata, outputs)
- No hidden side effects

## Coding Conventions

- Small functions with docstrings
- Typed interfaces where practical
- Pure functions for scoring/post-processing logic
- Keep I/O and business logic separate

## Logging and Reproducibility

Each run should persist artifacts under `outputs/runs/<run_id>/`:

- `config.json`
- `input_snapshot.json`
- `prompt_log.json`
- `semantic_raw_outputs.json`
- `semantic_parsed_outputs.json`
- `final_predictions.json`

## Testing

- Add/maintain tests in `tests/`.
- For new logic, cover:
  - schema validity
  - deterministic heuristic behavior
  - mode-dependent post-processing
  - pipeline smoke test

## Non-Goals

- This repository does not claim legal anonymization guarantees.
- Full optimization-based anonymization is out of scope here.

