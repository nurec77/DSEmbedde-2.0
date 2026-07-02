from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request


DEFAULT_GENERATE_TIMEOUT = float(os.getenv("OLLAMA_GENERATE_TIMEOUT", "30"))


def detect_ollama(base_url: str = "http://localhost:11434", timeout: float = 1.2) -> dict:
    """
    Detect Ollama availability and installed models.
    """
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    try:
        req = urllib.request.Request(tags_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        return {
            "reachable": False,
            "models": [],
            "gemma_models": [],
            "default_gemma_model": None,
            "error": str(exc),
        }

    models = []
    for item in payload.get("models", []) if isinstance(payload, dict) else []:
        name = item.get("name") if isinstance(item, dict) else None
        if name:
            models.append(str(name))

    gemma_models = [m for m in models if "gemma" in m.lower()]
    default = "gemma3n:e4b" if "gemma3n:e4b" in gemma_models else (gemma_models[0] if gemma_models else None)
    return {
        "reachable": True,
        "models": models,
        "gemma_models": gemma_models,
        "default_gemma_model": default,
        "error": None,
    }


def _extract_json_object(text: str) -> dict | None:
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def generate_with_ollama(
    prompt: str,
    model: str,
    base_url: str = "http://localhost:11434",
    timeout: float = DEFAULT_GENERATE_TIMEOUT,
    max_retries: int = 1,
) -> dict:
    url = f"{base_url.rstrip('/')}/api/generate"
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "keep_alive": "10m",
            "options": {
                "temperature": 0,
                "num_predict": 220,
                "num_ctx": 1024,
            },
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, method="POST", data=body, headers={"Content-Type": "application/json"})

    last_error = ""
    for attempt in range(max(0, max_retries) + 1):
        started = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            response_text = str(payload.get("response", ""))
            return {
                "ok": True,
                "response_text": response_text,
                "error": None,
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "attempts": attempt + 1,
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt < max_retries and "timed out" in last_error.lower():
                continue
            break

    return {
        "ok": False,
        "response_text": "",
        "error": f"{last_error} (model={model}, timeout={timeout}s, attempts={max_retries + 1})",
    }


def smoke_test_ollama_generation(
    model: str,
    base_url: str = "http://localhost:11434",
    timeout: float = DEFAULT_GENERATE_TIMEOUT,
) -> dict:
    """Run a small local generation test to verify that Ollama can answer, not just that it is installed."""
    prompt = 'Return only this JSON object: {"status":"ok","test":"gemma"}'
    raw = generate_with_ollama(prompt, model=model, base_url=base_url, timeout=timeout, max_retries=0)
    if not raw.get("ok"):
        return raw
    parsed = _extract_json_object(raw.get("response_text", ""))
    return {
        "ok": bool(parsed and parsed.get("status") == "ok"),
        "response_text": raw.get("response_text", ""),
        "error": None if parsed else "Gemma answered, but not with valid JSON.",
        "elapsed_seconds": raw.get("elapsed_seconds"),
    }


def classify_and_suggest_with_gemma(
    variable_name: str,
    inferred_dtype: str,
    sample_values: list[str],
    current_classification: str,
    model: str,
    context_text: str = "",
    base_url: str = "http://localhost:11434",
    timeout: float = DEFAULT_GENERATE_TIMEOUT,
) -> dict:
    prompt = (
        "Classify one variable for anonymization. Return ONLY valid JSON. "
        "Keys: predicted_class, confidence, reason, alternative_class, suggested_action, "
        "action_parameters, needs_human_review.\n"
        f"variable_name: {variable_name}\n"
        f"dtype: {inferred_dtype}\n"
        f"sample_values: {sample_values[:8]}\n"
        f"codebook_or_metadata_context: {context_text or 'not provided'}\n"
        f"current_classification: {current_classification}\n"
        "Allowed classes: identifier, quasi_identifier, sensitive, insensitive, unknown_or_free_text."
    )
    raw = generate_with_ollama(prompt, model=model, base_url=base_url, timeout=timeout, max_retries=1)
    if not raw.get("ok"):
        return {"ok": False, "error": raw.get("error"), "raw_output": raw.get("response_text", "")}
    parsed = _extract_json_object(raw.get("response_text", ""))
    if not parsed:
        return {"ok": False, "error": "Could not parse JSON from Gemma response", "raw_output": raw.get("response_text", "")}
    return {"ok": True, "result": parsed, "raw_output": raw.get("response_text", "")}
