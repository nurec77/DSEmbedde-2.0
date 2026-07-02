# Setup

## Prerequisites

- Windows PowerShell or another shell that can run Python commands
- Python 3 with the `py` launcher available
- Access to the project folder

## Step-by-Step Installation

1. Open a terminal in the repository root:

```powershell
cd C:\Users\pime\Documents\GitHub\DSEmbedde-2.0
```

2. Install dependencies:

```powershell
py -3 -m pip install -r requirements.txt
```

3. Optional: if you want to use the embedding-based classifier, make sure `sentence-transformers` installs successfully. It is listed in [requirements.txt](/c:/Users/pime/Documents/GitHub/DSEmbedde-2.0/requirements.txt).

## Environment Variables

Optional (recommended for shared/internal deployment):

- `APP_USERNAME`: login username for Streamlit UI
- `APP_PASSWORD`: login password for Streamlit UI
- `UPDATE_MANIFEST_SOURCE`: optional path/URL to update manifest JSON

Example (PowerShell, current session):

```powershell
$env:APP_USERNAME="review_user"
$env:APP_PASSWORD="StrongPassword123!"
$env:UPDATE_MANIFEST_SOURCE="\\company-share\DSEmbedded\releases\update_manifest.json"
```

When both variables are set, the app shows a login form and only allows access after authentication.
If `UPDATE_MANIFEST_SOURCE` is set, users can click "Check updates" in the app.

## How to Run Locally

### Streamlit UI

```powershell
py -3 -m streamlit run streamlit_app.py
```

With login enabled:

```powershell
$env:APP_USERNAME="review_user"
$env:APP_PASSWORD="StrongPassword123!"
py -3 -m streamlit run streamlit_app.py
```

### CLI

```powershell
py -3 anonymizer_cli.py --input sample.csv --output-dir outputs --sep ","
```

Available CLI options in [main.py](/c:/Users/pime/Documents/GitHub/DSEmbedde-2.0/main.py):

- `--input`
- `--output-dir`
- `--sep`
- `--steps`
- `--encoding`
- `--no-preview`
- `--verbose`

## Common Issues

### CSV encoding errors

If a file cannot be decoded as UTF-8, use the CLI `--encoding` option or choose an encoding in the Streamlit UI. The current loader tries these encodings automatically in the backend:

- `utf-8-sig`
- `utf-16`
- `latin1`

### Streamlit blocks the terminal

When Streamlit is running, the terminal is attached to that process. Stop it with `Ctrl+C` or open a second terminal.

### Optional ML support does not work

If embedding-based classification is enabled but the required model cannot be loaded, the application falls back to heuristic classification. No external API is used.

### Output files

By default, CLI outputs are written to the `outputs` directory. The Streamlit app prepares downloads in memory and does not require a fixed output folder for the main UI workflow.

### Internal Docker deployment with login

Run container with credentials:

```powershell
docker run -d --name dsembedded-anon -p 8501:8501 `
  -e APP_USERNAME=review_user `
  -e APP_PASSWORD=StrongPassword123! `
  dsembedded-anon:internal
```

## Build EXE for Internal Distribution

1. Build:

```powershell
cd C:\Users\pime\Documents\GitHub\DSEmbedde-2.0
.\build_exe.ps1 -Version 1.0.0
```

2. Result:
- `.\dist\DSEmbedded-2.0-1.0.0.exe`

3. Publish to internal share:
- Example: `\\company-share\DSEmbedded\releases\`

4. Add/update manifest (example in `update_manifest.example.json`):
- store as `update_manifest.json` on the same internal share
- set `UPDATE_MANIFEST_SOURCE` in the runtime environment

## Auto-Publish Release + Manifest

Use `publish_release.ps1` to copy a built EXE to your internal folder (including Teams/SharePoint synced folder) and auto-update `update_manifest.json`.

Example:

```powershell
cd C:\Users\pime\Documents\GitHub\DSEmbedde-2.0
.\publish_release.ps1 `
  -Version 1.0.1 `
  -ReleaseDir "C:\Users\YourUser\Company\Team Files\DSEmbedded\releases" `
  -Notes "Classifier and anonymization fixes"
```

This updates:
- `DSEmbedded-2.0-1.0.1.exe`
- `update_manifest.json`

Then set:

```powershell
$env:UPDATE_MANIFEST_SOURCE="C:\Users\YourUser\Company\Team Files\DSEmbedded\releases\update_manifest.json"
```
