# Журнал проверки ASR2

0–1 DONE. База 6b5b949, PR 1 (03a12fc) использует PyTorch, не объединён.
Сохранены местные изменения ruasr2, scripts/compatibility.py и tests/test_original.py.
Исходный unittest discover -s tests — 32, пропущено 2, ошибок нет.

2–3 IN PROGRESS. Ориентиры Kaldi e02e35f0254bb033fab73d1df99fc34123e31d56
и Vosk API 62eff59f481bed86f32c16f0b5748902fee6a8f6.
Linux-рецепт запускается отдельно от процесса распознавания. WSL отсутствует.

4–10 IN PROGRESS. Состояние унаследованного движка и ограничения см. [сравнение](../COMPATIBILITY.md).
Повторно проверен decoder-test.wav на small-ru-0.22 и ru-0.42, распознавание работает.
Для ru-0.42 без rescoring WER 2/12, RTF 0,890 во втором запуске.
Новый послойный численный паритет и чистая установка NOT RUN.

11–12 TESTED частично. training/corpus.py, tests/test_recipe.py, FLAC,
ресемплинг, дубликаты и утечки дикторов. HF и импорт Kaldi TODO.

13–17 IMPLEMENTED частично. training/recipe.sh и training/__main__.py,
см. [команды](TRAINING.md). Проверены bash -n, doctor и dry-run.
GMM, Chain, перенос сети и упаковка BLOCKED без Linux/Kaldi.
Обучение i-vector и рабочие профили TODO.

18–21 IN PROGRESS. После b1fd1e6 с ASR2_SMALL прошло 33 из 34,
пропущен Web API. Обучение и замеры качества новой модели NOT RUN.

10 TESTED для small-ru-0.22 после b6dec55. web/adapters.py обнаруживает
оба вида графов. tests/test_web.py передаёт decoder-test.wav через FastAPI
WebSocket блоками 100 мс и проверяет непустой финал. 36/36 с FastAPI,
httpx и переменными ASR2_SMALL (каталог модели), ASR2_WAV (запись).
Браузер и физический микрофон NOT RUN.

4 TESTED частично после ae673a1. ruasr2/kaldi.py, tests/test_compressed.py.
CM, CM2, CM3, усечённый ввод и размеры DP проверены на синтетических
объектах по src/matrix/compressed-matrix.cc. Сравнение с copy-feats NOT RUN.
Итог unittest discover -s tests с обеими переменными — 39/39.
