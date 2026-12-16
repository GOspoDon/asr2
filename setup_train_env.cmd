@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "VENV_DIR=.venv-train"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"

if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import sys; raise SystemExit(0 if (3, 13) <= sys.version_info[:2] < (3, 15) else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [WARN] Existing %VENV_DIR% uses unsupported Python version for PyTorch CUDA wheels.
        echo        Remove %VENV_DIR% and re-run setup_train_env.cmd.
        exit /b 1
    )
    echo [1/4] Reusing existing environment %VENV_DIR%...
) else (
    echo [1/4] Creating isolated training virtual environment %VENV_DIR%...
    set "BASE_PY="

    if defined TRAIN_PYTHON (
        "!TRAIN_PYTHON!" -c "import sys; raise SystemExit(0 if (3, 13) <= sys.version_info[:2] < (3, 15) else 1)" >nul 2>&1 && set "BASE_PY=!TRAIN_PYTHON!"
    )

    if not defined BASE_PY (
        py -3.13 -c "import sys; raise SystemExit(0 if (3, 13) <= sys.version_info[:2] < (3, 15) else 1)" >nul 2>&1 && set "BASE_PY=py -3.13"
    )

    if not defined BASE_PY (
        for %%P in ("%LOCALAPPDATA%\Programs\Python\Python313\python.exe" "C:\Python313\python.exe" "%ProgramFiles%\Python313\python.exe") do (
            if not defined BASE_PY if exist %%~P (
                %%~P -c "import sys; raise SystemExit(0 if (3, 13) <= sys.version_info[:2] < (3, 15) else 1)" >nul 2>&1 && set "BASE_PY=%%~P"
            )
        )
    )

    if not defined BASE_PY if exist ".venv\pyvenv.cfg" (
        for /f "usebackq tokens=1,* delims==" %%A in (".venv\pyvenv.cfg") do (
            set "K=%%A"
            set "V=%%B"
            set "K=!K: =!"
            if /i "!K!"=="executable" (
                for /f "tokens=* delims= " %%X in ("!V!") do set "VENV_EXE=%%X"
                if exist "!VENV_EXE!" (
                    "!VENV_EXE!" -c "import sys; raise SystemExit(0 if (3, 13) <= sys.version_info[:2] < (3, 15) else 1)" >nul 2>&1 && set "BASE_PY=!VENV_EXE!"
                )
            )
        )
    )

    if not defined BASE_PY (
        python -c "import sys; raise SystemExit(0 if (3, 13) <= sys.version_info[:2] < (3, 15) else 1)" >nul 2>&1 && set "BASE_PY=python"
    )

    if not defined BASE_PY (
        echo [ERROR] Python 3.13/3.14 not found ^(required by pyproject.toml and PyTorch CUDA wheels^).
        echo         Install Python 3.13 or set TRAIN_PYTHON=path\to\python313.exe
        exit /b 1
    )

    echo Using: !BASE_PY!
    if "!BASE_PY:~0,3!"=="py " (
        !BASE_PY! -m venv "%VENV_DIR%"
    ) else (
        "!BASE_PY!" -m venv "%VENV_DIR%"
    )
    if errorlevel 1 (
        echo [ERROR] Failed to create %VENV_DIR%.
        exit /b 1
    )
)

echo [2/4] Upgrading pip and installing PyTorch with CUDA (%TORCH_INDEX%)...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 exit /b 1

"%VENV_PY%" -m pip install torch --index-url "%TORCH_INDEX%"
if errorlevel 1 (
    echo [ERROR] Failed to install PyTorch CUDA wheel from %TORCH_INDEX%.
    echo Check your NVIDIA driver / CUDA version or adjust TORCH_INDEX in setup_train_env.cmd.
    exit /b 1
)

echo [3/4] Installing training dependencies and ruasr2 in editable mode...
"%VENV_PY%" -m pip install -r training\requirements-train.txt
if errorlevel 1 exit /b 1

"%VENV_PY%" -m pip install -e . --no-deps
if errorlevel 1 exit /b 1

echo [4/4] Verifying environment and CUDA availability...
"%VENV_PY%" -c "import torch, datasets, soundfile, scipy, numba, numpy, ruasr2; print('PyTorch:', torch.__version__, 'CUDA available:', torch.cuda.is_available(), 'Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
if errorlevel 1 exit /b 1

echo.
echo Training environment is ready in %VENV_DIR%.
echo Next step: run parity tests:
echo   .venv-train\Scripts\python.exe -m unittest discover -s tests
exit /b 0
