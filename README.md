# DSEmbedded 2.0 - Anonymization Assistant

Research-oriented preprocessing tool for variable classification and anonymization planning.

## Purpose

This repository supports **metadata-first variable classification** for anonymization workflows.  
It helps classify variables into:

- `direct_identifier`
- `quasi_identifier`
- `sensitive_variable`
- `other`

Optional extended labels:

- `design_variable`
- `uncertain`
- `multi_label_possible`

The tool is designed for research datasets and survey data where classification depends on context and ambiguous variables must be flagged for human review.

## Main Features

- Existing CSV preprocessing pipeline (profiling, risk indicators, export previews)
- Advisory threshold recommendation module for context-dependent k/l suggestions
- Multi-stage upload system:
  - required dataset CSV
  - optional codebook/data dictionary (csv/xlsx/json/txt/pdf)
  - optional additional metadata files
- Streamlit interface for non-technical users
- New modular variable-classification package: `anonymizer/varclass`
- Hybrid classification design:
  - rule-based heuristics
  - semantic model layer (local embeddings)
  - optional local GenAI reasoning (Gemma via Ollama)
  - post-processing with ambiguity/review logic
- Two operating modes:
  - `single_label`
  - `flexible` (alternative class and uncertainty handling)
- Reproducibility logging:
  - prompts
  - model name
  - config parameters
  - timestamps
  - raw and parsed semantic outputs
  - final predictions
- Evaluation hooks for expert-label benchmarking

Important:

- Recommended k/l values are advisory only.
- No fixed k or l value guarantees a safe dataset in all contexts.
- Human validation is always required before data release.

Upload modes:

- `dataset_only_mode`
- `dataset_plus_codebook_mode`
- `enriched_metadata_mode`

Assistant modes:

- `rules only`
- `rules + embeddings`
- `rules + gemma`
- `rules + embeddings + gemma`

## Target Users

- Researchers and data stewards preparing data for anonymization
- Teams that need transparent and reproducible variable classification
- Users who want both CLI and web-based workflows

## Project Structure

```text
.
|-- anonymizer/
|   |-- ... existing preprocessing modules ...
|   `-- varclass/
|       |-- schemas.py
|       |-- metadata_builder.py
|       |-- heuristics.py
|       |-- semantic_llm.py
|       |-- postprocess.py
|       |-- pipeline.py
|       |-- logging_run.py
|       |-- evaluation_hooks.py
|       `-- prompts.py
|-- docs/
|   |-- architecture.md
|   |-- methodology.md
|   |-- evaluation.md
|   `-- prompting.md
|-- examples/
|-- tests/
|-- streamlit_app.py
|-- main.py
|-- anonymizer_cli.py
|-- varclass_cli.py
`-- requirements.txt
```

## Installation (Short)

```powershell
py -3 -m pip install -r requirements.txt
```

## Usage

Variable classification from CSV:

```powershell
py -3 varclass_cli.py --input-csv sample.csv --mode flexible --output-dir outputs
```

Variable classification from metadata JSON:

```powershell
py -3 varclass_cli.py --input-metadata-json examples/metadata_input_example.json --mode single_label --output-dir outputs
```

## Documentation

- [Architecture](./docs/architecture.md)
- [A-Z Guide](./docs/a-z-guide.md)
- [User Coaching Guide](./docs/user-coaching-guide.md)
- [Methodology](./docs/methodology.md)
- [Evaluation](./docs/evaluation.md)
- [Prompting](./docs/prompting.md)
- [Setup](./docs/setup.md)
- [Workflow](./docs/workflow.md)
- [Data Model](./docs/data-model.md)
- [Design Decisions](./docs/decisions.md)
- [Development History](./docs/history.md)
