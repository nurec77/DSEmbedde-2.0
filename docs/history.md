# DSEmbedded 2.0 - Development History

This document summarizes the implementation history of the project in chronological milestones.
It is focused on architecture and feature evolution (not every single commit).

---

## v0.1 - Initial preprocessing baseline

Core scope established:
- CSV loading via CLI
- Basic column profiling
- Heuristic classification into:
  - `identifier`
  - `quasi_identifier`
  - `sensitive`
  - `insensitive`
  - `unknown_or_free_text`
- Initial suggested actions
- Metadata export (`columns_metadata.csv`)

Primary modules introduced:
- `anonymizer/loader.py`
- `anonymizer/profiler.py`
- `anonymizer/classifier.py`
- `anonymizer/suggestions.py`
- `anonymizer/exporter.py`

---

## v0.2 - Streamlit frontend introduced

Web UI added for non-technical users:
- CSV upload
- separator/encoding controls
- analysis trigger
- results table
- download actions

Initial structure:
- `streamlit_app.py`

---

## v0.3 - Risk module and k/l checks

Risk workflow expanded:
- risk metrics (`min_count`, `singleton_share`, `distinct_ratio`)
- k-anonymity checks
- l-diversity checks
- suppression-based enforcement baseline

Added:
- `anonymizer/risk.py`

---

## v0.4 - Manual review loop in UI

Review and override workflow added:
- editable classification table
- override history
- undo/reset behavior
- re-evaluation after classification changes

Result:
- stronger human-in-the-loop process before anonymization preview.

---

## v0.5 - Multi-source upload and metadata context

Upload architecture expanded:
- required dataset upload
- optional codebook upload
- optional additional metadata upload
- merged variable context object

Context confidence and review logic added:
- `metadata_confidence`
- `needs_human_review`
- `review_priority` (`low|medium|high`)
- threshold mapping and ambiguity checks

Modules added/refined:
- `anonymizer/upload/orchestrator.py`
- `anonymizer/upload/dataset_parser.py`
- `anonymizer/upload/codebook_parser.py`
- `anonymizer/upload/merger.py`
- `anonymizer/upload/schemas.py`

---

## v0.6 - Assistant mode architecture (rules + ML + GenAI)

Hybrid assistant modes implemented:
- rules only
- rules + embeddings
- rules + Gemma
- rules + embeddings + Gemma

Embeddings layer:
- model: `sentence-transformers/all-MiniLM-L6-v2`
- semantic label similarity refinement

Local GenAI layer (Ollama/Gemma):
- Ollama detection
- Gemma availability checks
- JSON output parsing
- fallback handling and error logging

Modules added:
- `anonymizer/assistant_modes.py`
- `anonymizer/ml_assist.py` (extended usage)
- `anonymizer/llm_client_ollama.py`

---

## v0.7 - UI redesign and step-based flow

UI reorganized into clear process steps:
- Step 1: Upload Sources
- Step 2: Analyze Dataset
- Step 3: Review & Adjust Classifications
- Step 4: Anonymize Dataset Preview
- Step 4.1: k-Anonymity / l-Diversity Refinement

UX improvements:
- cleaner color system
- reduced redundant sections
- single clear k/l flow (duplicate risk tab removed)
- progress bars for long analysis/generation actions

---

## v0.8 - Recommendation and enforcement refinement

Enhancements:
- advisory text and recommendation framing clarified as non-absolute
- adaptive enforcement strategy:
  1. baseline suppression
  2. stronger generalization steps if needed
  3. suppression on remaining violations
- strategy diagnostics surfaced in UI

Refined in:
- `anonymizer/risk.py`

---

## v0.9 - Classification quality hardening

Major classifier fixes:
- reduced false identifier assignments (e.g., avoiding accidental `id` substring effects)
- expanded quasi-identifier coverage for socio-demographic variables
- expanded sensitive coverage for health/lifestyle variables
- stronger guardrails preventing embeddings from unsafe downgrades

Examples addressed:
- `doctor_visits_*`, `hospital_stays_*` no longer forced to `identifier`
- `canton`, `urbanization`, `marital_status`, `education_level` improved
- `chronic_conditions_category`, `bmi_category`, `smoking_status` improved

---

## v1.0-pre - Suggested action and transformation fixes

Generalization logic improved:
- recommended policy fixed as default in UI
- auto-recompute suggestions after manual classification changes
- birth year handling fixed:
  - not interpreted as ZIP
  - explicit years no longer collapsing to `1970`
- aligned age and birth-year grouping:
  - `age_group_10`
  - `year_group_10`

Bug fixes:
- robust age bin generation for steps like 15 (no label/bin mismatch errors)

---

## Documentation growth (parallel track)

Project documentation expanded significantly:
- `README.md`
- `docs/architecture.md`
- `docs/setup.md`
- `docs/workflow.md`
- `docs/data-model.md`
- `docs/decisions.md`
- `docs/methodology.md`
- `docs/evaluation.md`
- `docs/prompting.md`
- `docs/a-z-guide.md`
- this file: `docs/history.md`

---

## Notes on interpretation

- This history reflects implemented behavior in the current repository state.
- It is a milestone summary, not a legal or audit record.
- For exact line-by-line code changes, use Git history (`git log`, `git blame`, pull requests/commits).

