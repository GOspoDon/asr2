@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "VENV_DIR=.venv-train"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"

if not exist "%VENV_PY%" (
    echo [1/4] Creating isolated training virtual environment %VENV_DIR%...
    set "BASE_PY="
    for %%V in (3.13 3.14) do (
        if not defined BASE_PY (
            py -%%V -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 13) else 1)" >nul 2>&1 && set "BASE_PY=py -%%V"
        )
    )
    if not defined BASE_PY (
        python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 13) else 1)" >nul 2>&1 && set "BASE_PY=python"
    )
    if not defined BASE_PY (
        echo [ERROR] Python 3.13+ not found ^(required by pyproject.toml^). Install Python 3.13 from https://www.python.org/downloads/
        exit /b 1
    )

    echo Using: !BASE_PY!
    !BASE_PY! -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create %VENV_DIR%.
        exit /b 1
    )
) else (
    echo [1/4] Reusing existing environment %VENV_DIR%...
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
