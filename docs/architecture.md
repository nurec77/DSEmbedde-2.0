# Architecture

## System Overview

The repository contains two related systems:

1. Existing anonymization preprocessing app (CLI + Streamlit)
2. New metadata-first variable classification module (`anonymizer/varclass`)

Both run locally and share Python-based data processing patterns.

## Main Components

### Frontend

- `streamlit_app.py`
  - CSV upload
  - profiling/classification display
  - risk checks (k-anonymity, l-diversity)
  - downloads

### Existing Backend

- `anonymizer/loader.py`: CSV load with separator/encoding behavior
- `anonymizer/profiler.py`: profile metrics
- `anonymizer/classifier.py`: heuristic privacy class assignment (legacy labels)
- `anonymizer/risk.py`: risk indicators and k/l checks
- `anonymizer/recommendations.py`: advisory recommendation of context-dependent k/l thresholds
- `anonymizer/suggestions.py`: action suggestions and preview transforms
- `anonymizer/exporter.py`: CSV exports
- `anonymizer/upload/*`: multi-stage upload parsing and merge pipeline
  - required dataset parser
  - optional codebook parser (csv/xlsx/json/txt/pdf)
  - text/PDF codebook parsing for common dictionary styles (`var = text`, `var: text`, bullets, tabs, semicolons, continuation lines)
  - optional additional metadata parser
  - dataset+metadata merge into unified `VariableContext`
  - inconsistency detection and mode selection
- `anonymizer/llm_client_ollama.py`: local GenAI integration via Ollama API
  - detects Ollama/Gemma availability
  - executes local generation requests with timeout/error handling
  - fallback support if unreachable/model missing/request fails
- `anonymizer/assistant_modes.py`: resolves combined assistant modes and Gemma trigger rules

### New Variable-Classification Backend

- `anonymizer/varclass/schemas.py`: typed input/output config and result contracts
- `anonymizer/varclass/metadata_builder.py`: DataFrame -> metadata conversion
- `anonymizer/varclass/heuristics.py`: rule-based class scoring
- `anonymizer/varclass/semantic_llm.py`: semantic classifier adapter (local embedding proxy)
- `anonymizer/varclass/postprocess.py`: score fusion, ambiguity handling, review flags
- `anonymizer/varclass/pipeline.py`: end-to-end orchestration
- `anonymizer/varclass/logging_run.py`: run artifact persistence
- `anonymizer/varclass/evaluation_hooks.py`: expert-label evaluation hooks
- `anonymizer/varclass/prompts.py`: centralized prompt template/version

## Data Flow (VarClass Pipeline)

1. Build metadata context per variable (name, label, description, value labels, dataset description).
2. Compute heuristic class scores.
3. Compute semantic class scores (if enabled and model available).
4. Merge scores using configured weights.
5. Post-process into:
   - predicted class
   - confidence
   - alternative class when ambiguous
   - `needs_human_review`
6. Persist reproducibility logs and final predictions.

## Codebook Context Flow

1. The upload parser extracts dataset profiles and optional codebook entries.
2. The merger creates one `VariableContext` per dataset column.
3. Streamlit converts `VariableContext` into profile fields (`variable_label`, `description`, `value_labels`, `semantic_context`).
4. The classifier uses these fields together with column values.
5. The embeddings assistant embeds the combined column name, samples, and metadata context.
6. The Gemma prompt includes the same codebook/metadata context when local GenAI is enabled.

## Technologies

- Python 3
- pandas, numpy
- streamlit
- optional sentence-transformers for local semantic scoring

## Open Technical Challenges

- Semantic layer currently uses local embedding similarity, not an external LLM API.
- Domain adaptation still depends on rule tuning and future labeled data.
- Integration of the new varclass module into Streamlit UI can be extended further.
