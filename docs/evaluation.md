# Evaluation

## Purpose

Prepare model evaluation against expert labels without coupling to a specific annotation tool.

## Hook Module

`anonymizer/varclass/evaluation_hooks.py` provides:

- `load_gold_labels(path)`
- `align_predictions_with_gold(predictions, gold_map)`
- `compute_metrics(aligned_df)`
- `export_eval_report(path, metrics)`

## Expected Gold Label Format

Supported formats:

- JSON: `{ "variable_name": "class_label" }`
- CSV with columns:
  - `variable_name`
  - `gold_label`

Class labels should use:

- `direct_identifier`
- `quasi_identifier`
- `sensitive_variable`
- `other`

## Baseline Metrics

The module currently computes:

- accuracy
- macro-F1
- per-class precision/recall/F1
- review rate (`needs_human_review` share)
- confusion matrix

Additional hooks are included for:

- Cohen's kappa (if `scikit-learn` is installed)
- Krippendorff's alpha (if `krippendorff` is installed)
- multi-run stability checks
- simple subgroup bias checks

## Suggested Evaluation Protocol

1. Freeze config (weights, thresholds, model name).
2. Run classifier on benchmark metadata.
3. Align with expert labels.
4. Compute metrics and inspect confusion patterns.
5. Track review rate to measure ambiguity handling quality.

## Future Extensions

- confidence calibration curves
- uncertainty-aware scoring
- reviewer agreement analytics
- per-domain benchmark partitions
