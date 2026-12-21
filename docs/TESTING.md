# Проверка сборки

Из корня репозитория в PowerShell с Python 3.13 выполните следующие команды.
Задайте ASR2_WAV путём к реальной записи, для check_install требуется моно 16 кГц.

```powershell
py -3.13 -m venv experiments/wheelcheck
$py = 'experiments/wheelcheck/Scripts/python.exe'
& $py -m pip wheel --no-deps . -w experiments/wheels
& $py -m pip install 'experiments/wheels/ruasr2-1.0.0-py3-none-any.whl[web]' httpx
& $py -m pip check
$env:ASR2_SMALL = '../vosk-model-small-ru-0.22'
$env:ASR2_WAV = '../vosk-model-ru-0.42/decoder-test.wav'
& $py -m unittest discover -s tests
& $py -I -X utf8 scripts/check_install.py $env:ASR2_SMALL speech16.wav
```

В проверке использовался PCM16 из этапа prepare, записанный в runs/speech2/wav.
Выполнение с -I исключает импорт проекта из рабочего каталога. Проверяются
установленные дистрибутивы, три размера блоков, HTTP и WebSocket через TestClient.
Это не проверка физического микрофона.

Для внешних тензоров в Linux с Kaldi e02e35f выполните
`python -m scripts.parity MODEL speech16.wav fixture.npz --collect`.
Повторите без --collect в среде без Kaldi. Вектор фиксируется одинаковым для
обеих сетей. Проверка охватывает MFCC и центральные кадры узлов без Xent.
Предварительные допуски 1e-3 абсолютный и 1e-4 относительный взяты из потокового
теста float32 и требуют калибровки на Kaldi. Отчёт показывает первую ошибку
в порядке узлов. Внешний сбор пока не проверен, эталонных NPZ нет.
