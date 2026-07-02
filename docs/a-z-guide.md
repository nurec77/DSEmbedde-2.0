# DSEmbedded 2.0 - A-Z Documentation (Current Implementation)

This document explains, step by step, what the application currently does after CSV upload, which rules are applied, where ML embeddings are used, and how Gemma can influence results.

Important:
- This is a preprocessing assistant, not a legal anonymization guarantee.
- k/l values are advisory and context-dependent.
- Human review remains required.

---

## 1. End-to-End Overview

UI flow:
1. Step 1: Upload Sources
2. Step 2: Analyze Dataset
3. Step 3: Review & Adjust Classifications
4. Step 4: Anonymize Dataset Preview
4.1 k-Anonymity / l-Diversity Refinement (inside Step 4)

Main orchestration file:
- `streamlit_app.py`

Core backend modules:
- Upload/context: `anonymizer/upload/*`
- Classification: `anonymizer/classifier.py`
- Embeddings assistant: `anonymizer/ml_assist.py`
- GenAI (Gemma via Ollama): `anonymizer/llm_client_ollama.py`
- Suggested actions/generalization: `anonymizer/suggestions.py`
- Risk and k/l enforcement: `anonymizer/risk.py`

---

## 2. Step 1 - Upload Sources

What is uploaded:
- Required: dataset CSV
- Optional: codebook/data dictionary
- Optional: additional metadata files

Pipeline:
- `run_upload_pipeline(...)` in `anonymizer/upload/orchestrator.py`

What is computed:
- Dataset profiles (dtype, missing rate, unique count, sample values)
- Codebook parsing and mapping to dataset columns
- Dataset/codebook consistency report
- Unified variable context objects
- Active mode:
  - `dataset_only_mode`
  - `dataset_plus_codebook_mode`
  - `enriched_metadata_mode`

### Variable Context Object (per column)

Built in `anonymizer/upload/merger.py`, schema in `anonymizer/upload/schemas.py`:
- `variable_name`
- `inferred_dtype`
- `sample_values`
- `missing_rate`
- `unique_count`
- `variable_label` (if available)
- `description` (if available)
- `value_labels` (if available)
- `source_files`
- `metadata_confidence`
- `needs_human_review`
- `review_priority` (`low|medium|high`)
- `review_reasons`

### metadata_confidence and review thresholds

Current threshold logic (`_review_from_confidence`):
- `< 0.5` -> `needs_human_review = true`, `review_priority = high`
- `0.5..0.7` -> `needs_human_review = true`, `review_priority = medium`
- `> 0.7` -> `needs_human_review = false`, `review_priority = low`

UI display scale:
- `context_quality`: readable version of `metadata_confidence` on a 0-100 scale
- `classification_confidence`: readable version of classification `confidence` on a 0-100 scale

Interpretation:
- `context_quality` answers: "How much useful source context did we have?"
- `classification_confidence` answers: "How confident is the assigned class?"
- They are intentionally separate because ML/Gemma can improve classification confidence without changing how much codebook/source context exists.

Additional high-priority review triggers:
- dataset/codebook mismatch
- ambiguous mixed semantics (QI + sensitive hints)

---

## 3. Step 2 - Analyze Dataset

Main function:
- `analyze_df(...)` in `streamlit_app.py`

Sequence:
1. Profile dataframe (`profile_dataframe`)
2. Rule-based classification (`classify_all_columns`)
3. Optional embeddings refinement (`ml_classify_columns`)
4. Risk metrics computation (`compute_risk_metrics`)
5. Optional Gemma refinement (`classify_and_suggest_with_gemma`)
6. Suggested actions (`suggest_action_with_context`)
7. Metadata table build (`build_metadata_df`)

---

## 4. Rule-Based Classification (Base Layer)

Implemented in:
- `anonymizer/classifier.py`

Categories:
- `identifier`
- `quasi_identifier`
- `sensitive`
- `insensitive`
- `unknown_or_free_text`

### Key rule principles

1. Identifier is strict:
- explicit identifier name patterns (e.g., `full_name`, `email`, `person_id`)
- strong value patterns (email/phone)
- high uniqueness only with identifier-like name hints

2. Sensitive by semantic health/finance/politics/religion/etc. keywords.

3. Quasi-identifier by demographic/location/socioeconomic keywords and profile heuristics.

4. Unknown/free text for long comment-like text columns.

### Current keyword coverage (high level)

Identifier hints include:
- name/email/phone/passport/ssn/ahv/patient_id/person_id/uuid/guid/iban

Quasi-identifier hints include:
- age/birth/sex/gender/zip/canton/region/city
- education/employment/occupation/sector/urbanization/marital/household/children
- wearable/digital literacy related tokens

Sensitive hints include:
- diagnosis/health/mental/income/religion/political
- doctor/hospital/vaccine/chronic/condition/bmi
- smoking/alcohol/stress/physical activity
- GP/primary care related tokens

### Confidence (classification confidence)

Heuristic confidence score is produced per column (`_confidence_for_label`), then optionally refined by assistants.

---

## 5. Semantic ML Assistant (Embeddings)

Implemented in:
- `anonymizer/ml_assist.py`

Model:
- `sentence-transformers/all-MiniLM-L6-v2`

Mechanism:
1. Build context text from column name + sample values
2. Build label description texts for all classes
3. Embed both
4. Choose label by highest cosine similarity (`np.dot` on normalized embeddings)

How embeddings affect final label:
- Embedding output can refine the rule label in `analyze_df(...)`
- But protective guards prevent harmful downgrades:
  - strict identifier signals are not downgraded
  - strong name-based sensitive signals are not downgraded
  - strong quasi hints are not downgraded to insensitive

If model loading fails:
- falls back to rules-only automatically

---

## 6. Local GenAI Assistant (Gemma via Ollama)

Implemented in:
- `anonymizer/llm_client_ollama.py`

Detection:
- checks `http://localhost:11434/api/tags`
- collects installed models and Gemma models

Call:
- `POST /api/generate`
- prompt includes variable name, dtype, sample values, current class
- expected JSON keys:
  - `predicted_class`
  - `confidence`
  - `reason`
  - `alternative_class`
  - `suggested_action`
  - `action_parameters`
  - `needs_human_review`

When Gemma is triggered:
- metadata confidence < 0.7 OR
- low classification confidence OR
- complex column (`unknown_or_free_text`, quasi, or long avg length)

Fallback behavior:
- if unreachable / parse error / request failure:
  - keep rules/embeddings result
  - store fallback reason (`genai_fallback_reason`)

---

## 7. Step 3 - Review & Adjust Classifications

UI section:
- `Step 3: Review & Adjust Classifications`

What happens:
- User can change classification per variable in a table
- Change history is tracked (undo + reset)
- Suggested actions are automatically recalculated based on current manual overrides

Important:
- This is now the intended place for manual correction before anonymization preview.

---

## 8. Suggested Actions Logic

Implemented in:
- `anonymizer/suggestions.py`

Current default policy:
- always recommended policy in UI (custom selector removed)
- age grouped by 10 years
- zip to 3-digit prefix
- dates to month (or year where applicable)
- numeric bucketization (quantile)
- text low-frequency grouping to `other`

Action examples:
- identifier -> `remove_column`
- quasi age -> `generalize_to: age_group_10`
- quasi zip -> `generalize_to: 3digit_prefix`
- birth year -> `generalize_to: year_group_10`
- sensitive -> keep + protect in later l-diversity step

Consistency rule:
- `birth_year` now uses year-group bins aligned with age step (`year_group_10`), not zip-like prefixes.

Known transformations:
- text grouping can produce `other`
- missing/unparsable values can produce `nan`

---

## 9. Step 4 - Anonymize Dataset Preview

This section applies current suggested actions and shows:
- preview table
- CSV download for suggested-action version

Then Step 4.1 runs k/l refinement on top.

---

## 10. Step 4.1 - k-Anonymity / l-Diversity Refinement

Core module:
- `anonymizer/risk.py`

Metrics:
- `min_count`
- `singleton_share`
- `distinct_ratio`
- risk level mapping:
  - high: `min_count <= 1` or `singleton_share > 0.2`
  - medium: `min_count <= 2` or `singleton_share > 0.1`
  - low otherwise

k check:
- group by all quasi-identifiers
- groups with count < k are violations

l check:
- within each QI group, count unique values in sensitive column
- groups with unique count < l are violations

Enforcement strategy (`enforce_constraints_with_details`):
1. baseline suppression
2. if needed, adaptive stronger generalization steps
3. suppression on remaining violating groups
4. returns diagnostics:
  - strategy name
  - satisfied
  - kept_rows / removed_rows

Why many `other`/`nan` can appear:
- very strict k/l + many QIs can force aggressive generalization/suppression

---

## 11. Output Files and Tables

Main metadata table includes:
- column
- dtype
- classification
- n_total, n_missing, n_unique
- min_count, singleton_share
- suggested_action
- confidence, risk_level
- assistant trace fields (rules/embeddings/gemma)

Downloads in UI:
- `columns_metadata.csv`
- `transformed_preview.csv`
- `anonymized_dataset.csv`
- `anonymized_dataset_strict.csv`
- `anonymized_preview_kl.csv` (after k/l generation)

---

## 12. What each assistant contributes

Rules:
- deterministic baseline
- hard identifier/sensitive/quasi logic

Embeddings:
- semantic refinement from name + sample values
- improves ambiguous naming cases
- guarded against unsafe downgrades

Gemma:
- contextual reasoning text (`reason`)
- alternative class suggestion
- optional action parameter suggestion
- extra review signal
- only used when enabled and triggered

---

## 13. Known Limits (Current Version)

- No formal legal anonymization guarantee.
- Heavy k/l constraints can still degrade utility strongly.
- Some mixed semantic variables remain context-dependent and need manual review.
- Generalization of already generalized columns can still reduce interpretability in extreme enforcement scenarios.

---

## 14. Recommended practical workflow

1. Upload dataset (+ codebook if available)
2. Run analysis
3. In Step 3, correct misclassifications first
4. Check suggested actions
5. Generate k/l preview with realistic k/l values
6. Inspect `kept_rows/removed_rows` and strategy diagnostics
7. Iterate with domain experts before any release
