@echo off
setlocal
cd /d "%~dp0"

set "PY_CMD="
where py >nul 2>&1
if %errorlevel%==0 set "PY_CMD=py -3"
if not defined PY_CMD (
  where python >nul 2>&1
  if %errorlevel%==0 set "PY_CMD=python"
)

if not defined PY_CMD (
  echo Python was not found on this computer.
  echo Please install Python 3.11+ and retry.
  pause
  exit /b 1
)

set "VENV_OK=0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; print(sys.version)" >nul 2>&1
  if %errorlevel%==0 set "VENV_OK=1"
)

if "%VENV_OK%"=="0" (
  if exist ".venv" (
    echo Existing .venv is invalid for this machine. Recreating...
    rmdir /s /q ".venv"
  )
  echo Creating local virtual environment...
  %PY_CMD% -m venv .venv
  if %errorlevel% neq 0 (
    echo Failed to create virtual environment.
    pause
    exit /b 1
  )
  echo Installing dependencies...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if %errorlevel% neq 0 (
    echo Failed to install dependencies. Check network/proxy and retry.
    pause
    exit /b 1
  )
)

echo Starting DSEmbedded 2.0...
echo Keep this window open while using the app.
echo.

".venv\Scripts\python.exe" -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501

pause
