# Prompting

## Goal

Define stable prompt inputs for semantic classification and log them for reproducibility.

The system now has two assistant layers:

- semantic embeddings assistant (no generative prompt output)
- local GenAI assistant (Gemma via Ollama) for contextual reasoning/action proposals

## Prompt Assets

Prompt constants are stored in:

- `anonymizer/varclass/prompts.py`
  - `PROMPT_VERSION`
  - `SYSTEM_PROMPT`
  - `USER_PROMPT_TEMPLATE`

Prompt variants:

- `strict_single_label_prompt`
- `multi_label_prompt`
- `context_rich_prompt`
- `minimal_metadata_prompt`
- `expert_like_prompt`

## Prompt Inputs

Per variable, the user prompt includes:

- dataset description
- variable name
- variable label
- variable description
- dtype
- n_unique / n_total / n_missing
- value label snapshot

When available through the upload pipeline, prompts can be enriched with:

- codebook-derived variable labels
- codebook descriptions
- value label dictionaries / category options
- additional study documentation context

This enrichment improves semantic grounding but does not replace dataset-derived evidence.

## Local GenAI Prompting (Ollama/Gemma)

For Gemma calls, prompts include:

- variable name
- inferred dtype
- sample values
- current rule/embedding classification

Expected JSON response fields:

- `predicted_class`
- `confidence`
- `reason`
- `alternative_class`
- `suggested_action`
- `action_parameters`
- `needs_human_review`

If JSON parsing fails or Ollama is unavailable, the system falls back to embeddings/rules and logs fallback reasons.

## Output Contract

Semantic layer is expected to map to:

- `predicted_class`
- `confidence`
- `reason`
- `alternative_class`

Even when using embedding similarity (current local mode), the pipeline logs prompt payload and parsed semantic interpretation.

## Versioning

- Keep `PROMPT_VERSION` updated on material template changes.
- Store prompt payload in run artifacts for traceability.

## Guardrails

- Do not rely on prompts as a sole decision layer.
- Keep deterministic heuristic layer active.
- Use post-processing thresholds to force human review on ambiguous cases.
