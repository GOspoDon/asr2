@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "VENV_DIR=.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "MARKER=%VENV_DIR%\.web_deps_ok"

if not exist "%VENV_PY%" (
    echo [1/3] Creating virtual environment %VENV_DIR%...
    set "BASE_PY="
    for %%V in (3.13 3.12 3.11) do (
        if not defined BASE_PY (
            py -%%V -c "import sys" >nul 2>&1 && set "BASE_PY=py -%%V"
        )
    )
    if not defined BASE_PY (
        python -c "import sys" >nul 2>&1 && set "BASE_PY=python"
    )
    if not defined BASE_PY (
        echo [ERROR] Python 3.11+ not found. Install Python from https://www.python.org/downloads/
        pause
        exit /b 1
    )

    echo Using: !BASE_PY!
    !BASE_PY! -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment %VENV_DIR%.
        pause
        exit /b 1
    )
)

if not exist "%MARKER%" (
    echo [2/3] Installing web UI and ASR dependencies...
    "%VENV_PY%" -m pip install --upgrade pip >nul 2>&1
    "%VENV_PY%" -m pip install -r requirements-web.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies from requirements-web.txt.
        pause
        exit /b 1
    )
    echo ok>"%MARKER%"
)

echo [3/3] Starting ASR Web UI...
"%VENV_PY%" -m web %*
if errorlevel 1 (
    echo.
    echo Server exited with an error.
    pause
)
