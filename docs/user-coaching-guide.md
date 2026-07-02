# DSEmbedded 2.0 - User Coaching Guide

This guide is for researchers, data stewards, and reviewers who use the Streamlit app without working directly in the code.

The app helps prepare research datasets for anonymization. It does not guarantee legal anonymization by itself. Final decisions must be reviewed by a responsible data owner, privacy expert, or domain expert.

---

## 1. What the App Does

DSEmbedded 2.0 supports four main tasks:

1. Upload a dataset and optional metadata.
2. Automatically classify variables by privacy relevance.
3. Review and correct the classification.
4. Generate anonymization previews and export documentation.

The app is designed as a preprocessing assistant. It helps answer:

- Which variables are direct identifiers?
- Which variables are quasi-identifiers?
- Which variables are sensitive?
- Which variables need human review?
- Which generalization or suppression actions may be needed?
- Do selected k-anonymity and l-diversity thresholds look feasible?

---

## 2. Before You Start

Use a CSV dataset as the main input.

Recommended preparation:

- Know the separator of the CSV file, for example comma or semicolon.
- Prepare a codebook if available.
- Prepare variable labels or descriptions if available.
- Use test or dummy data first when coaching new users.
- For sensitive datasets, run the app locally or in an approved internal environment.

Optional files:

- Codebook or data dictionary: helps the app understand variable meaning. Supported formats: CSV, XLSX, JSON, TXT, PDF.
- Additional metadata: study description, questionnaire text, mapping files. Supported formats: CSV, XLSX, JSON, TXT, PDF.

For TXT or PDF codebooks, the parser works best when variable explanations are written as `variable_name = description` or `variable_name: description`.

Metadata improves classification but does not replace human review.

---

## 3. Step 1: Upload Sources

Purpose:

Upload the data sources that the app should analyze.

User actions:

1. Upload the dataset CSV.
2. Choose the correct separator.
3. Choose the correct encoding if needed.
4. Decide whether to enable assistants.
5. Optionally upload a codebook or additional metadata.

Required input:

- Dataset CSV

Optional input:

- Codebook: CSV, XLSX, JSON, TXT, PDF
- Additional metadata files: CSV, XLSX, JSON, TXT, PDF

Assistant options:

- Rules only: deterministic keyword and pattern logic.
- Semantic ML Assistant: local embedding-based semantic support.
- Local GenAI Assistant: local Gemma via Ollama, only if available.

Coaching note:

If the dataset is sensitive and the environment must be offline, use rules only or make sure ML/Gemma are available locally.

---

## 4. Step 2: Analyze Dataset

Purpose:

Start the automated analysis.

User action:

- Click `Analyze Dataset`.

What happens internally:

- The CSV is loaded.
- Each column is profiled.
- Each column receives an initial privacy classification.
- Risk metrics are calculated for identifiers and quasi-identifiers.
- Suggested actions are generated.
- A metadata table is prepared.

Column profiling includes:

- Data type
- Number of rows
- Number of unique values
- Number of missing values
- Example values

Possible classifications:

- `identifier`: direct identifiers such as names, email addresses, phone numbers, IDs.
- `quasi_identifier`: variables that can identify people in combination, such as age, sex, region, education, occupation.
- `sensitive`: variables that reveal sensitive content, such as health, income, religion, politics, mental health.
- `insensitive`: variables with low privacy relevance in the current context.
- `unknown_or_free_text`: unclear or open text fields that need review.

---

## 5. How the Classification Works

The app uses a layered approach.

### Rule-Based Layer

This is always active.

It checks:

- Column names
- Keyword lists
- Regex patterns
- Data type
- Number of unique values
- Missing values
- Example values

Examples:

- `email`, `phone`, `full_name`, `person_id` -> likely `identifier`
- `age`, `birth_year`, `sex`, `canton`, `education_level` -> likely `quasi_identifier`
- `diagnosis`, `bmi`, `chronic_condition`, `income`, `religion` -> likely `sensitive`
- `comment`, `notes`, long open text -> likely `unknown_or_free_text`

### Semantic ML Assistant

This is optional.

It uses local embeddings to compare variable context with category descriptions.

It can help with:

- less obvious variable names
- mixed-language variable names
- ambiguous survey variables

It should not blindly override strong rule-based signals. For example, a clear health variable should not be downgraded to insensitive only because embedding similarity is uncertain.

### Local GenAI Assistant

This is optional and only available if Ollama with Gemma is installed locally.

It can provide:

- contextual classification support
- reasons
- alternative class suggestions
- suggested action hints

Gemma is mainly useful for complex or ambiguous columns. It should be treated as a support tool, not an automatic authority.

---

## 6. Confidence, Metadata Confidence, and Risk Level

These values mean different things.

`metadata_confidence`:

- Measures how much context is available for a variable.
- Higher when a variable is matched with codebook or metadata.
- Lower when only the CSV column name and values are available.
- In the UI this is shown as `context_quality` on a 0-100 scale:
  - Low: mostly CSV only
  - Medium: some metadata context
  - Good: matched codebook context
  - Strong: codebook plus extra metadata

`confidence`:

- Measures how confident the app is about the classification.
- Influenced by rules, embeddings, and Gemma if enabled.
- In the UI this is shown as `classification_confidence` on a 0-100 scale:
  - Low
  - Medium
  - High
  - Very high

`risk_level`:

- Measures re-identification risk from the values.
- Based on metrics such as `min_count` and `singleton_share`.

Important distinction:

- High `confidence` does not mean low privacy risk.
- Low `confidence` does not mean high privacy risk.
- `confidence` is about classification certainty.
- `risk_level` is about privacy risk in the data values.

---

## 7. Step 3: Review & Adjust Classifications

Purpose:

Human users verify the automatic classification.

User actions:

1. Review each variable.
2. Check whether the assigned class makes sense.
3. Change the classification if needed.
4. Use undo or reset if a correction was wrong.

What happens after a manual change:

- The app recalculates suggested actions for that variable.
- The metadata table updates.
- The anonymization preview uses the corrected classification.

What users should check carefully:

- All direct identifiers are marked as `identifier`.
- Demographic variables are not accidentally marked as `insensitive`.
- Sensitive health or financial fields are marked as `sensitive`.
- Free-text fields are treated with caution.
- Ambiguous fields are not accepted without review.

Examples of common corrections:

- `canton` should usually be `quasi_identifier`.
- `birth_year` should usually be `quasi_identifier`.
- `email` should be `identifier`.
- `diagnosis` should be `sensitive`.
- `comment_text` should usually be `unknown_or_free_text`.

---

## 8. Suggested Actions

Purpose:

Suggested actions explain what the app proposes to do with each variable.

Common suggested actions:

- `remove_column`: remove direct identifiers.
- `generalize_to: age_group_10`: convert exact ages into age groups.
- `generalize_to: year_group_10`: convert birth years into year ranges.
- `generalize_to: 3digit_prefix`: reduce postal codes to a prefix.
- `generalize_or_bucketize`: group detailed values into broader categories.
- `keep_but_protect_with_l_diversity_in_later_step`: keep sensitive data but check diversity later.

Important:

Suggested actions are not final approval. They are a structured starting point for review.

---

## 9. Step 4: Anonymize Dataset Preview

Purpose:

Show what the dataset looks like after applying the suggested actions.

User actions:

1. Inspect the preview table.
2. Check whether identifiers are removed.
3. Check whether quasi-identifiers are generalized.
4. Check whether the dataset remains useful.
5. Download the suggested-action preview if needed.

What can appear in the preview:

- grouped ages such as `20-29`
- grouped years such as `1980-1989`
- grouped text values such as `other`
- missing or unparseable values shown as `nan`
- removed identifier columns

Coaching note:

`other` means values were grouped to reduce uniqueness. `nan` can mean missing data or values that could not be parsed during a transformation.

---

## 10. Step 4.1: k-Anonymity / l-Diversity Refinement

Purpose:

Test and enforce selected privacy constraints on top of the suggested-action preview.

User actions:

1. Choose `k`.
2. Choose `l`.
3. Click `Generate anonymized preview`.
4. Review kept rows, removed rows, and strategy diagnostics.
5. Download the k/l preview if appropriate.

Meaning of k-anonymity:

Each combination of quasi-identifiers should appear at least `k` times.

Example:

If `k = 5`, then each combination such as `age_group + sex + canton` should contain at least 5 records.

Meaning of l-diversity:

Within each quasi-identifier group, sensitive variables should contain at least `l` different values.

Example:

If `l = 2`, then a group should not have only one identical diagnosis value for everyone in that group.

Important:

Higher k/l values usually increase privacy protection but reduce data utility.

---

## 11. How k/l Enforcement Works

The app tries to satisfy k/l using:

1. Generalization
2. Stronger generalization if needed
3. Suppression of remaining violating rows

Generalization examples:

- exact age -> age group
- exact birth year -> year range
- detailed region -> broader group
- rare text categories -> `other`

Suppression means:

- rows that still violate k/l can be removed from the preview.

If many rows are removed:

- k/l may be too strict for the dataset size.
- too many variables may be classified as quasi-identifiers.
- some variables may need stronger generalization.
- the dataset may not be suitable for release in that form.

---

## 12. Downloads

Main downloadable files:

- `columns_metadata.csv`: documentation of all variables and decisions.
- `transformed_preview.csv`: initial transformed preview.
- `suggested_actions_preview.csv`: dataset after suggested actions.
- `anonymized_preview_kl.csv`: dataset after k/l refinement.
- `anonymized_dataset.csv`: suggested-action anonymized dataset.
- `anonymized_dataset_strict.csv`: stricter anonymization variant.

Recommended for review meetings:

- `columns_metadata.csv`
- `suggested_actions_preview.csv`
- `anonymized_preview_kl.csv` if k/l was generated

---

## 13. Coaching Checklist

Use this checklist when guiding a new user:

1. Explain that the tool is a preprocessing assistant, not final legal anonymization.
2. Upload a small test CSV first.
3. Show how metadata/codebooks improve context.
4. Run analysis.
5. Explain the difference between `metadata_confidence`, `confidence`, and `risk_level`.
6. Review classifications manually.
7. Correct obvious mistakes before anonymization.
8. Inspect suggested actions.
9. Generate the suggested-action preview.
10. Choose realistic k/l values.
11. Generate k/l preview.
12. Discuss whether the result is still analytically useful.
13. Download metadata and preview files.
14. Document remaining human decisions.

---

## 14. Recommended Training Example

Use a small CSV with variables such as:

- `person_id`
- `full_name`
- `email`
- `birth_year`
- `age`
- `sex`
- `canton`
- `education_level`
- `income`
- `diagnosis`
- `comment_text`

Expected teaching points:

- `person_id`, `full_name`, `email` should become identifiers.
- `birth_year`, `age`, `sex`, `canton`, `education_level` should become quasi-identifiers.
- `income`, `diagnosis` should become sensitive.
- `comment_text` should need special review.

---

## 15. User Responsibilities

Users must still decide:

- whether classifications are correct in the study context
- whether sensitive variables are handled appropriately
- whether k/l thresholds are suitable
- whether the utility loss is acceptable
- whether further expert review is needed

The app supports these decisions but does not replace them.
