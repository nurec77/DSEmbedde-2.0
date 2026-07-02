# Design Decisions

## Key Design Decisions

### Local-first processing

The current implementation processes data locally. No external API or hosted inference service is required. Even the optional ML-assisted classification is implemented through local embeddings.

### Heuristic-first classification

The core classification logic is rule-based. It uses:

- keyword lists
- regular expressions
- uniqueness ratios
- simple text-length and dtype checks

This makes the system transparent and usable without model setup.

### Optional ML assistance

Embedding-based classification is additive, not foundational. The heuristic classifier runs first. If ML support is enabled and the local model loads successfully, ML labels can overwrite heuristic labels.

### Streamlit as the primary user interface

The project includes a CLI, but the main non-technical workflow is implemented in Streamlit. This matches the repository goal of making preprocessing accessible to users who do not want to write code.

### Suppression-based k/l enforcement

Constraint enforcement is currently implemented by removing rows from violating groups. This is simple and deterministic, but it is not the same as optimized anonymization.

## Trade-offs

### Transparency vs sophistication

The heuristic classifier is easier to understand and maintain than a fully learned model, but it is less robust for domain-specific datasets.

### Simplicity vs formal anonymization quality

The current transformations demonstrate anonymization strategies, but they do not optimize for utility loss or guarantee minimal suppression.

### Local execution vs richer external services

Local execution improves privacy and deployment simplicity, but it limits the sophistication of language understanding unless additional local models are installed and maintained.

## Alternatives Considered in Code

The codebase currently reflects these alternatives:

- heuristic-only classification
- optional embedding-based classification using `sentence-transformers`
- standard preview transformations
- stronger built-in transformation presets
- suppression-based filtering to satisfy selected k/l settings

The repository does not contain implementations of:

- external LLM APIs
- trained task-specific classifiers
- iterative generalization search
- authentication or multi-user deployment infrastructure

## Future Improvements

- clean up source encoding artifacts in UI and backend strings
- add automated tests for classification, risk calculations, and exports
- introduce configurable generalization hierarchies per domain
- replace or complement suppression-only enforcement with iterative generalization
- persist user overrides for future training or rule refinement
- improve documentation consistency between CLI and Streamlit workflows
