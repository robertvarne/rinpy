@echo off
setlocal
set "SCRIPT_DIR=%~dp0"

if exist "%SCRIPT_DIR%.venv\Scripts\pythonw.exe" (
    start "" "%SCRIPT_DIR%.venv\Scripts\pythonw.exe" -m rinpy gui
    exit /b 0
)

if exist "%SCRIPT_DIR%.venv\Scripts\python.exe" (
    start "" "%SCRIPT_DIR%.venv\Scripts\python.exe" -m rinpy gui
    exit /b 0
)

where pythonw >nul 2>nul
if %ERRORLEVEL%==0 (
    start "" pythonw -m rinpy gui
    exit /b 0
)

python -m rinpy gui
if %ERRORLEVEL% neq 0 (
    echo.
    echo [RinPy GUI] Failed to launch. Ensure Python 3.10-3.13 with rinpy and PySide6 is installed.
    pause
)
