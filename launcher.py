from __future__ import annotations

import sys
import threading
import time
import webbrowser
from pathlib import Path
import tempfile
import inspect
import streamlit_app


def _open_browser_delayed(url: str, delay_seconds: float = 2.5) -> None:
    def _runner() -> None:
        time.sleep(delay_seconds)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_runner, daemon=True).start()


def main() -> int:
    # In PyInstaller onefile mode, the source file path may not physically exist.
    # Write a temporary script from the imported module source and run Streamlit against it.
    src = inspect.getsource(streamlit_app)
    temp_dir = Path(tempfile.mkdtemp(prefix="dsembedded_streamlit_"))
    app_path = temp_dir / "streamlit_app.py"
    app_path.write_text(src, encoding="utf-8")
    url = "http://localhost:8501"
    _open_browser_delayed(url)
    # IMPORTANT:
    # Do not spawn `sys.executable -m streamlit` from a PyInstaller EXE,
    # because `sys.executable` points to this EXE and causes recursive relaunch.
    from streamlit.web import cli as stcli

    old_argv = sys.argv[:]
    try:
        sys.argv = [
            "streamlit",
            "run",
            str(app_path),
            "--server.address=127.0.0.1",
            "--server.port=8501",
        ]
        return stcli.main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    raise SystemExit(main())
