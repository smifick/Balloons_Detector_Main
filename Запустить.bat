@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv. Run setup.ps1 first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" web_app.py
