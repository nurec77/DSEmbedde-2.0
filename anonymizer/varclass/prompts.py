PROMPT_VERSION = "v1.0"

SYSTEM_PROMPT = """You classify dataset variables for anonymization planning.
Use metadata context and output strict JSON only.
Classes: direct_identifier, quasi_identifier, sensitive_variable, other.
Flag ambiguity explicitly.
"""

USER_PROMPT_TEMPLATE = """Dataset description:
{dataset_description}

Variable metadata:
- name: {variable_name}
- label: {variable_label}
- description: {variable_description}
- dtype: {dtype}
- n_unique: {n_unique}
- n_total: {n_total}
- n_missing: {n_missing}
- release_mode: {release_mode}
- legal_context: {legal_context}
- country_context: {country_context}
- reidentification_scenario: {reidentification_scenario}
- value_labels: {value_labels}

Return JSON keys:
predicted_class, confidence, reason, alternative_class
"""

STRICT_SINGLE_LABEL_PROMPT = USER_PROMPT_TEMPLATE + """
Constraint: Return exactly one class as predicted_class.
"""

MULTI_LABEL_PROMPT = USER_PROMPT_TEMPLATE + """
Constraint: If ambiguous, use alternative_class and explain ambiguity.
"""

CONTEXT_RICH_PROMPT = USER_PROMPT_TEMPLATE + """
Use metadata context (release_mode, legal_context, country_context, reidentification_scenario) explicitly.
"""

MINIMAL_METADATA_PROMPT = """Variable metadata:
- name: {variable_name}
- label: {variable_label}
- description: {variable_description}
Return JSON keys: predicted_class, confidence, reason, alternative_class
"""

EXPERT_LIKE_PROMPT = USER_PROMPT_TEMPLATE + """
Classify conservatively for anonymization risk and indicate plausible alternative class when close.
"""

PROMPT_LIBRARY = {
    "strict_single_label_prompt": STRICT_SINGLE_LABEL_PROMPT,
    "multi_label_prompt": MULTI_LABEL_PROMPT,
    "context_rich_prompt": CONTEXT_RICH_PROMPT,
    "minimal_metadata_prompt": MINIMAL_METADATA_PROMPT,
    "expert_like_prompt": EXPERT_LIKE_PROMPT,
}
