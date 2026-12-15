#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

VENV_DIR=".venv"
VENV_PY="$VENV_DIR/bin/python"
MARKER="$VENV_DIR/.web_deps_ok"

if [[ ! -x "$VENV_PY" ]]; then
  echo "[1/3] Создание виртуального окружения $VENV_DIR..."
  BASE_PY=""
  for cand in python3.13 python3.12 python3.11 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      BASE_PY="$cand"
      break
    fi
  done
  if [[ -z "$BASE_PY" ]]; then
    echo "[ОШИБКА] Python 3.11+ не найден."
    exit 1
  fi
  "$BASE_PY" -m venv "$VENV_DIR"
fi

if [[ ! -f "$MARKER" ]]; then
  echo "[2/3] Установка зависимостей веб-интерфейса и ASR..."
  "$VENV_PY" -m pip install -r requirements-web.txt
  echo "ok" > "$MARKER"
fi

echo "[3/3] Запуск веб-интерфейса..."
exec "$VENV_PY" -m web "$@"
