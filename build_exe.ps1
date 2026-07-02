Param(
    [string]$Version = "1.0.0"
)

$ErrorActionPreference = "Stop"

Write-Host "Building DSEmbedded EXE version $Version"

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    throw "Python virtual environment not found at .\.venv"
}

$python = ".\.venv\Scripts\python.exe"

& $python -m pip install --upgrade pip
& $python -m pip install -r requirements.txt
& $python -m pip install pyinstaller

if (Test-Path ".\build") { Remove-Item -Recurse -Force ".\build" }
if (Test-Path ".\dist") { Remove-Item -Recurse -Force ".\dist" }

& $python -m PyInstaller `
  --noconfirm `
  --clean `
  --noconsole `
  --hidden-import streamlit_app `
  --copy-metadata streamlit `
  --copy-metadata altair `
  --copy-metadata pydeck `
  --copy-metadata tornado `
  --copy-metadata watchdog `
  --name "DSEmbedded-2.0-$Version" `
  --onefile `
  launcher.py

Write-Host "Build complete: .\dist\DSEmbedded-2.0-$Version.exe"
