@echo off
rem Toile launcher, dev checkout (the release zip has its own Toile.bat)
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [!] .venv not found. Create it first:
  echo     py -3.11 -m venv .venv
  echo     .venv\Scripts\python.exe -m pip install maturin numpy fastapi "uvicorn[standard]"
  echo     .venv\Scripts\python.exe -m maturin develop --release -m crates\tailor-py\Cargo.toml
  pause
  exit /b 1
)
set "CONDA_PREFIX="
set "VIRTUAL_ENV=%~dp0.venv"
set "PYTHONPATH=%~dp0python"
if "%PORT%"=="" set PORT=8770
start "" "http://127.0.0.1:%PORT%/"
".venv\Scripts\python.exe" -m toile
pause
