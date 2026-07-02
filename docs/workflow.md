# Workflow

## End-to-End Process

The software processes a CSV dataset in several stages and exposes the result through either the CLI or the Streamlit UI.

## Step-by-Step Logic

1. The user provides a CSV file.
2. The software loads the file with the selected separator and encoding.
3. Each column is profiled.
4. Each column is classified into one of the privacy categories.
5. Optional embedding-based ML assistance can overwrite heuristic classifications.
6. Risk metrics are computed for identifiers and quasi-identifiers.
7. A `suggested_action` is created per column.
8. A metadata table is assembled.
9. A transformed preview dataset is generated.
10. In the web UI, the user can:
   - override classifications
   - remove selected columns
   - inspect suggested actions
   - run k-anonymity and l-diversity checks
   - export anonymized or filtered datasets

## Inputs

Primary input:

- CSV file

User-configurable input settings:

- separator
- encoding
- optional ML/embedding classifier toggle
- optional ML model name
- k value
- l value
- optional manual column removals
- optional manual category overrides

## Outputs

Backend and CLI outputs:

- `columns_metadata.csv`
- `transformed_preview.csv`

Streamlit download outputs:

- `columns_metadata.csv`
- `transformed_preview.csv`
- `anonymized_dataset.csv`
- `anonymized_dataset_strict.csv`
- `dataset_kl_filtered.csv`

## User Roles

The current codebase does not implement explicit user roles, authentication, or permissions. The effective user types implied by the implementation are:

- a CLI user running local analysis from the terminal
- a UI user working in Streamlit without direct coding

## UI Workflow

### Analysis and Downloads

The user uploads a CSV file, starts analysis, reviews the metadata table, optionally removes columns, then downloads metadata or transformed datasets.

### Risk / k & l

The user selects:

- minimum group size `k`
- minimum diversity `l`
- one sensitive variable for l-diversity checks

The app then shows:

- whether k-anonymity is satisfied
- whether l-diversity is satisfied
- critical groups violating the selected constraints

The user can also export a filtered dataset produced by suppressing rows in violating groups.
