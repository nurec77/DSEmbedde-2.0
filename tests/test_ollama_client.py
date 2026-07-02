import json

from anonymizer.llm_client_ollama import classify_and_suggest_with_gemma, detect_ollama, smoke_test_ollama_generation


class _DummyResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_detect_ollama_unreachable(monkeypatch):
    def _raise(*args, **kwargs):
        raise OSError("connection failed")

    monkeypatch.setattr("urllib.request.urlopen", _raise)
    out = detect_ollama()
    assert out["reachable"] is False
    assert out["gemma_models"] == []


def test_detect_ollama_gemma_present(monkeypatch):
    payload = {"models": [{"name": "llama3:8b"}, {"name": "gemma3n:e4b"}]}

    def _fake(*args, **kwargs):
        return _DummyResponse(payload)

    monkeypatch.setattr("urllib.request.urlopen", _fake)
    out = detect_ollama()
    assert out["reachable"] is True
    assert "gemma3n:e4b" in out["gemma_models"]
    assert out["default_gemma_model"] == "gemma3n:e4b"


def test_classify_and_suggest_fallback_on_unreachable(monkeypatch):
    def _raise(*args, **kwargs):
        raise OSError("ollama down")

    monkeypatch.setattr("urllib.request.urlopen", _raise)
    out = classify_and_suggest_with_gemma(
        variable_name="age",
        inferred_dtype="int64",
        sample_values=["32", "33"],
        current_classification="quasi_identifier",
        model="gemma3n:e4b",
    )
    assert out["ok"] is False
    assert "ollama down" in out["error"]


def test_smoke_test_ollama_generation_success(monkeypatch):
    payload = {"response": '{"status":"ok","test":"gemma"}'}

    def _fake(*args, **kwargs):
        return _DummyResponse(payload)

    monkeypatch.setattr("urllib.request.urlopen", _fake)
    out = smoke_test_ollama_generation(model="gemma3n:e4b")
    assert out["ok"] is True
