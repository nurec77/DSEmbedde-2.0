# Data Model

## Data Structure

The software operates on a pandas `DataFrame` created from a CSV file. Each row represents a record. Each column represents a variable.

## Input Format

Supported input:

- delimited text files read through `pandas.read_csv`

Input options exposed in the current implementation:

- separator
- encoding

The backend loader supports these encoding fallbacks when no explicit encoding is passed:

- `utf-8-sig`
- `utf-16`
- `latin1`

## Output Formats

### `columns_metadata.csv`

Built by [anonymizer/exporter.py](/c:/Users/pime/Documents/GitHub/DSEmbedde-2.0/anonymizer/exporter.py), this file contains one row per column. Depending on the column type and classification, fields may include:

- `column`
- `dtype`
- `n_total`
- `n_unique`
- `n_missing`
- `pct_missing`
- `sample_values`
- `min`
- `max`
- `mean`
- `avg_length`
- `max_length`
- `min_length`
- `most_common`
- `classification`
- `suggested_action`
- `confidence`
- `risk_level`
- `min_count`
- `singleton_share`
- `distinct_ratio`

### `transformed_preview.csv`

A preview dataset that applies lightweight masking and generalization examples:

- identifiers become `[redacted]`
- sensitive values become `[masked]`
- age-like columns become age groups
- ZIP-like columns become prefixes
- numeric quasi-identifiers become buckets
- some text-like quasi-identifiers are grouped into top categories and `other`

### Additional UI Download Outputs

- `anonymized_dataset.csv`
  - applies `suggested_action` values

- `anonymized_dataset_strict.csv`
  - stronger built-in transformations

- `dataset_kl_filtered.csv`
  - removes rows belonging to groups that violate selected k and l thresholds

## Variable Categories

The classifier uses these labels:

- `identifier`
- `quasi_identifier`
- `sensitive`
- `insensitive`
- `unknown_or_free_text`

## Sensitive vs Non-Sensitive Data

Based on the current implementation:

- sensitive columns are detected through column-name heuristics such as health, diagnosis, income, religion, politics, and related terms
- direct identifiers are detected through keywords and pattern matching such as names, IDs, emails, or phone numbers
- quasi-identifiers are inferred from keywords like age, gender, ZIP, city, education, and occupation, or from uniqueness and data type heuristics

This classification is heuristic by default and can optionally be supplemented by local embedding-based classification.

## Review Fields for Variable Context

For upload-merged variable contexts, the model includes:

- `metadata_confidence`
- `needs_human_review` (boolean)
- `review_priority` (`low` | `medium` | `high`)
- `review_reasons`

This makes uncertainty explicit even when final class labels are available.
