# Распознавание

В Windows используйте `py -3.13 -m venv .venv`, затем `.venv\Scripts\Activate.ps1`.
В Linux используйте `python3.13 -m venv .venv` и `source .venv/bin/activate`.

```bash
python -m pip install ".[web]"
python -m training inspect-model --model models/vosk-model-small-ru-0.22
python -m ruasr2 recognize --model models/vosk-model-small-ru-0.22 speech.wav --partial
python -m ruasr2 live --model models/vosk-model-small-ru-0.22
python -m web --models-dir models --no-browser
```

WAV для CLI должен быть моно 16 кГц. Web UI доступен на http://127.0.0.1:8000/.
Для микрофона нужны PortAudio и доступ к устройству. Блоки Stream.accept содержат
моно PCM16 little-endian 16 кГц. Забирайте готовые фразы из accept и остаток из flush.
