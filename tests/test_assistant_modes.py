from anonymizer.assistant_modes import resolve_assistant_mode, should_trigger_gemma


def test_assistant_mode_combinations():
    assert resolve_assistant_mode(False, False) == "rules only"
    assert resolve_assistant_mode(True, False) == "rules + embeddings"
    assert resolve_assistant_mode(False, True) == "rules + gemma"
    assert resolve_assistant_mode(True, True) == "rules + embeddings + gemma"


def test_gemma_trigger_rules():
    assert should_trigger_gemma(0.65, "insensitive", 10) is True
    assert should_trigger_gemma(0.85, "unknown_or_free_text", 10) is True
    assert should_trigger_gemma(0.85, "quasi_identifier", 10) is False
    assert should_trigger_gemma(0.85, "insensitive", 60) is True
    assert should_trigger_gemma(0.85, "insensitive", 10) is False
