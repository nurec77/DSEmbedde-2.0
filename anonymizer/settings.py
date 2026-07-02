import json
from pathlib import Path
from typing import Any, Dict


DEFAULT_UI_SETTINGS: Dict[str, Any] = {
    "sep": ",",
    "encoding": "utf-8-sig",
    "ml_enabled": False,
    "ml_model": "sentence-transformers/all-MiniLM-L6-v2",
    "k": 5,
    "l": 2,
}


def _settings_path(base_dir: str | Path) -> Path:
    return Path(base_dir) / ".app_settings.json"


def load_ui_settings(base_dir: str | Path) -> Dict[str, Any]:
    path = _settings_path(base_dir)
    if not path.exists():
        return dict(DEFAULT_UI_SETTINGS)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return dict(DEFAULT_UI_SETTINGS)
    settings = dict(DEFAULT_UI_SETTINGS)
    settings.update({k: v for k, v in data.items() if k in DEFAULT_UI_SETTINGS})
    return settings


def save_ui_settings(base_dir: str | Path, settings: Dict[str, Any]) -> None:
    path = _settings_path(base_dir)
    to_store = {k: settings.get(k, DEFAULT_UI_SETTINGS[k]) for k in DEFAULT_UI_SETTINGS}
    path.write_text(json.dumps(to_store, indent=2), encoding="utf-8")
