# Веб-интерфейс для живой диктовки (`web/`)

Минималистичный локальный фронтенд (чистый HTML/CSS/JS, без Node.js и сборки) поверх FastAPI + WebSocket.
Поддерживает автоопределение моделей обоих движков репозитория:
- **`ruasr2`** (TDNN-F/HMM, папки с `manifest.json`, `model.json`, `weights.npz`);
- **`ruasr`** (GMM-HMM v1, папки с `acoustic.npz`, `config.json`, `lexicon.txt`, `lm.arpa[.gz]`);
- **`legacy_asr`** (совместимость со старым репозиторием `russian-live-dictation`).

Звук захватывается прямо в браузере через `AudioWorklet` (моно, ресемплинг в 16 кГц PCM16 LE) и передаётся по WebSocket на локальный сервер.

---

## Установка и запуск (в один клик)

На новом ПК достаточно установленного **Python 3.11+**:

```powershell
# Windows — сам создаст .venv, установит зависимости (numpy, fastapi, uvicorn) и откроет браузер
.\run_web.cmd

# Linux / macOS
./run_web.sh
```

При повторных запусках установка пропускается, и сервер стартует сразу.
Модели из любой папки внутри проекта (`models/`, `ruasr2/models/` и др.) находятся автоматически. Также можно выбрать внешнюю папку кнопкой **«Выбрать папку…»** прямо в интерфейсе (выбранные папки запоминаются).

Если нужно установить вручную в уже существующее окружение:

```powershell
pip install -r requirements-web.txt
python -m web
```

Браузер откроется автоматически по адресу `http://127.0.0.1:8000`.

### Полезные флаги CLI

```powershell
python -m web --port 8080 --models-dir D:\models --decoder e06 --no-browser
```

- `--host` / `--port` — адрес и порт сервера (по умолчанию `127.0.0.1:8000`).
- `--models-dir` — дополнительный каталог поиска моделей (можно указать несколько раз; также поддерживается переменная `ASR_MODELS_DIR`).
- `--decoder` — пресет декодера для `ruasr`: `e06` (по умолчанию), `default`, `legacy`.
- `--lm-bin` — путь к внешнему `voxforge_ru.lm.bin` (если запускаете в `russian-live-dictation`).
- `--no-browser` — не открывать вкладку браузера автоматически.

---

## Как подключить этот же фронт к `russian-live-dictation`

Адаптер `LegacyAsrAdapter` уже встроен в `web/adapters.py`:

1. Скопируйте папку `web/`, файлы `requirements-web.txt` и `run_web.cmd` в корень репозитория `russian-live-dictation`.
2. Установите зависимости веб-сервера в окружении того проекта:
   ```powershell
   pip install -r requirements-web.txt
   ```
3. Запустите:
   ```powershell
   python -m web --lm-bin models/voxforge-ru/voxforge_ru.lm.bin
   ```
   (Если у модели есть встроенный `lm.json.gz`, как в `models/ru-gmm`, флаг `--lm-bin` не обязателен.)
