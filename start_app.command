#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "DSEmbedded 2.0 (macOS launcher)"
echo "Working directory: $SCRIPT_DIR"
echo

# Try to remove quarantine flag to reduce Gatekeeper friction after Teams/Browser download.
if command -v xattr >/dev/null 2>&1; then
  xattr -dr com.apple.quarantine "$SCRIPT_DIR" 2>/dev/null || true
fi

PY_CMD=""
if command -v python3 >/dev/null 2>&1; then
  PY_CMD="python3"
elif command -v python >/dev/null 2>&1; then
  PY_CMD="python"
fi

if [ -z "$PY_CMD" ]; then
  echo "Python was not found on this Mac."
  echo "Please install Python 3.11+ and retry."
  read -r -p "Press Enter to close..."
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "Creating local virtual environment..."
  "$PY_CMD" -m venv .venv
  echo "Installing dependencies..."
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi

echo "Starting DSEmbedded 2.0..."
echo "Keep this terminal window open while using the app."
echo

# Open browser shortly after start.
( sleep 2; open "http://localhost:8501" >/dev/null 2>&1 || true ) &

.venv/bin/python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
