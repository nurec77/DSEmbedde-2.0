DSEmbedded 2.0 - Portable Package

How to start on Windows:
1. Extract the ZIP file to a local folder.
2. Double-click start_app.bat.
3. On first run, dependencies are installed automatically into a local .venv.
4. Wait until Streamlit starts.
5. Open http://localhost:8501 in your browser if it does not open automatically.

How to start on macOS:
1. Extract the ZIP file to a local folder.
2. Open Terminal and go to the folder.
3. Run:
   chmod +x start_app.command
   xattr -dr com.apple.quarantine .
   bash start_app.command
4. On first run, dependencies are installed automatically into a local .venv.
5. Open http://localhost:8501 in your browser if it does not open automatically.
6. If macOS still blocks it, go to System Settings -> Privacy & Security and click "Allow Anyway", then run the command again.

Important:
- Keep the terminal window open while using the app.
- Uploaded datasets are processed locally on your computer.
- Python 3.11+ must be installed locally.
- Do not move files out of this folder; the app creates/uses a local .venv.

Optional login:
- Login is only active if APP_USERNAME and APP_PASSWORD environment variables are set.
