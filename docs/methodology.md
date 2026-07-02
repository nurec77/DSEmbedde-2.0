# Methodology

## Objective

Classify variables for anonymization planning into:

- `direct_identifier`
- `quasi_identifier`
- `sensitive_variable`
- `other`

The method is **context-dependent** and designed to flag uncertainty explicitly.

## Metadata-First Design

The classifier uses variable metadata as primary input:

- variable name
- variable label
- variable description
- value labels
- dataset description
- release mode
- legal context
- country context
- reidentification scenario
- optional profile context (`dtype`, `n_unique`, `n_total`, `n_missing`)

## Hybrid Classification

### 1. Heuristic Scoring

`anonymizer/varclass/heuristics.py` calculates class scores from:

- domain keyword hits
- pattern-like signals (email/phone-like values)
- uniqueness/profile indicators

This stage is deterministic and transparent.

### 2. Semantic Scoring

`anonymizer/varclass/semantic_llm.py` provides semantic scoring.  
Current implementation uses local embedding similarity (if model is available).  
If unavailable, the pipeline falls back to heuristics-only behavior.

### 2b. Local GenAI Reasoning (Gemma via Ollama)

The system can optionally call a local Gemma model through Ollama for deeper contextual interpretation and suggested actions.

- endpoint: `http://localhost:11434/api/generate`
- triggered for low-confidence or complex variables
- used as an additional layer, not a replacement for rule-based logic
- fallback to embeddings/rules if Ollama is not reachable or model inference fails

### 3. Post-Processing

`anonymizer/varclass/postprocess.py` merges heuristic and semantic scores, then applies:

- class selection
- confidence threshold
- ambiguity margin
- review decision

## Modes

### Single-Label Mode

- one primary class is returned
- close alternatives can still be exposed
- low-confidence/ambiguous cases set `needs_human_review = true`

### Flexible Mode

- allows explicit `alternative_class` when top classes are close
- review flag is expected for uncertain metadata
- can be used with an extended label set (`design_variable`, `uncertain`, `multi_label_possible`)

## Reproducibility

Each run logs:

- prompt payload
- model details
- parameters and thresholds
- semantic raw and parsed output
- final parsed predictions

Artifacts are written to `outputs/runs/<run_id>/`.

## Advisory Threshold Recommendation (k/l)

The tool includes a recommendation module (`anonymizer/recommendations.py`) that suggests k-anonymity and l-diversity thresholds as informational guidance.

Recommendation inputs include:

- release mode
- dataset sensitivity
- number and type of quasi-identifiers
- presence of sensitive variables
- dataset size
- rarity and uniqueness risk indicators

Recommendation outputs include:

- `suggested_k`
- `suggested_l`
- `risk_level`
- `reason`
- `confidence`
- `human_review_required`

Important limitations:

- Suggested thresholds are context-dependent and advisory.
- They are not universal defaults.
- No fixed k/l value can guarantee safe release in all contexts.
- Human expert validation is required.

## Why Metadata Matters (Codebook as Gamechanger)

The upload system supports a required dataset plus optional metadata files.

- The dataset (CSV) is mandatory and remains the primary evidence source.
- Codebooks and dictionaries add semantic context (labels, descriptions, value labels).
- Additional metadata can provide study-level context and improve explainability.
- TXT/PDF codebooks are parsed with lightweight patterns such as `variable = description`, `variable: description`, bullet lists, tab-separated lines, semicolon-separated lines, and indented continuation lines.
- Parsed codebook context is attached to each variable profile before classification, so rules, embeddings, Gemma prompts, and suggested actions can use the same context.

Without codebook context, variable classification is more uncertain because names alone are often ambiguous.
With codebook context, confidence and interpretability improve, but uncertainty can still remain.
Classification decisions are therefore context-dependent and should be reviewed by humans for ambiguous variables.

Example:

- Dataset column: `subID`
- Codebook text: `subID = subject ID for participant`
- Result: the classifier can treat `subID` as an identifier because the codebook explains the cryptic name.

Example:

- Dataset column: `mass`
- Codebook text: `mass = Körpergewicht / body weight in kg`
- Result: the classifier can treat `mass` as a quasi-identifier candidate rather than an unrelated survey item.

## Human Review Thresholds

The upload/classification context layer uses `metadata_confidence` thresholds to trigger review:

- `< 0.5` -> `needs_human_review = true`, `review_priority = "high"`
- `0.5 - 0.7` -> `needs_human_review = true`, `review_priority = "medium"`
- `> 0.7` -> `needs_human_review = false`, `review_priority = "low"`

The UI also converts this raw 0-1 score into a more readable `context_quality` scale:

- `0-49/100`: Low context quality, mostly CSV-only evidence
- `50-69/100`: Medium context quality, some metadata context
- `70-84/100`: Good context quality, matched codebook context
- `85-94/100`: Strong context quality, codebook plus extra metadata
- `95-100/100`: Very strong context quality, rich metadata context

Classification confidence is shown separately as `classification_confidence`.
It reflects certainty in the assigned category and can be influenced by rules, embeddings, and Gemma.

Additional rule:

- if ambiguity is detected (multiple conflicting semantic signals), `needs_human_review` is always set to `true` with `review_priority = "high"`.

Important:

- `needs_human_review` remains the backward-compatible boolean flag.
- `review_priority` is an extra layer to make uncertainty visible and actionable.
- human validation is still required for release decisions.

## Embeddings vs GenAI: Trade-offs

- Embeddings assistant:
  - faster
  - lightweight semantic similarity
  - lower compute cost
  - less rich reasoning output

- Local GenAI (Gemma):
  - deeper contextual reasoning and richer textual explanations
  - can propose action parameters
  - slower and dependent on local model availability
  - requires robust fallback behavior

Using both together improves robustness:
- rules provide deterministic baseline
- embeddings improve semantic matching
- Gemma handles hard/ambiguous cases
