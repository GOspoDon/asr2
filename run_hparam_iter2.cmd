@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-train\Scripts\python.exe" (
  echo [ERROR] Нет .venv-train. Сначала запустите setup_train_env.cmd
  exit /b 1
)
".venv-train\Scripts\python.exe" -m training.hparam_study run --iteration 2 %*
exit /b %ERRORLEVEL%
