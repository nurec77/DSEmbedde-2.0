from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse
import urllib.request


def _parse_version(v: str) -> tuple[int, ...]:
    clean = str(v).strip().lstrip("vV")
    parts = []
    for part in clean.split("."):
        try:
            parts.append(int(part))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def is_newer_version(current: str, latest: str) -> bool:
    return _parse_version(latest) > _parse_version(current)


def load_update_manifest(source: str, timeout: float = 2.5) -> dict | None:
    """
    Load JSON manifest from:
      - local file path
      - file:// URL
      - http(s) URL
    Expected keys (minimum): version
    Optional keys: download_url, notes
    """
    if not source:
        return None

    src = str(source).strip()
    parsed = urlparse(src)
    try:
        if parsed.scheme in {"http", "https", "file"}:
            req = urllib.request.Request(src, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        else:
            text = Path(src).read_text(encoding="utf-8")
            payload = json.loads(text)
    except Exception:
        return None

    if not isinstance(payload, dict):
        return None
    if not str(payload.get("version", "")).strip():
        return None
    return payload

