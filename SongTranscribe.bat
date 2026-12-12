@echo off
setlocal
set "ROOT=%~dp0"
set "PYTHONW=%ROOT%.venv\Scripts\pythonw.exe"

if not exist "%PYTHONW%" (
    echo Virtual environment not found at "%ROOT%.venv".
    echo Run: python -m venv .venv ^&^& .venv\Scripts\pip install -e ".[dev]"
    pause
    exit /b 1
)

start "" "%PYTHONW%" -m transcribe.main %*
