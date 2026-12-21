# Журнал проверки ASR2

Текущие результаты приведены в разделе «Второй аудит».

## История до 9453721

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

## Второй аудит от 9453721

A TESTED. Windows 11, Python 3.13, 367 ГиБ свободно, GTX 1060 6 ГиБ.
39/39 исходных тестов с ASR2_SMALL, ASR2_WAV, FastAPI. WSL, Docker,
nvcc, Linux-компилятор, Kaldi и KenLM отсутствуют.
Исходный план второго аудита

- B TODO. Зафиксировать сборку CPU/CUDA, проверить бинарники.
- C–D TODO. Сверить четыре xconfig с 1d, связать PCA/UBM/extractor и пакет.
- E–F TODO. Проверить границы этапов, resume и пройти реальную речь до декодирования.
- G–H TODO. Диагностировать источники, проверить изменение весов для fine-tuning и неизменность для LM.
- I–J TODO. Расширить frontend, сравнить тензоры с внешним эталоном.
- K–M TODO. Проверить wheel в новом venv, WebSocket, инструкции и опубликованный SHA.

### Результаты

B IMPLEMENTED. training/setup.sh cpu или gpu, bash -n успешно. Сборка BLOCKED без Linux.

C TESTED генератор training/profiles.py для четырёх профилей, test_profiles.py и dry-run compact. Проверка xconfig_to_configs и обучения NOT RUN.

D IMPLEMENTED. PCA, UBM, extractor, speed perturbation, train/dev/test и упаковка в recipe.sh и __main__.py. 40/40 включая проверку входов на малой модели. Обучение и эталонное декодирование NOT RUN.

E TESTED частично. tests/test_resume.py проверяет изменение входов и результатов, в N.done записываются SHA-256 и секунды. Старые пустые маркеры не поддержаны. Полный рецепт NOT RUN.

F BLOCKED. Реальная речь decoder-test.wav с транскрипцией, обычный режим и --ivector прошли этап 0 (PCM, текст, словарь). Этап 1 требует Linux. Одна запись недостаточна для SAT. Проверки весов, objective и распознавания в training/smoke.py NOT RUN.

G IMPLEMENTED частично. inspect-model на small-ru и e20 подтверждает inference и отсутствие дерева. Перенос без старых ali через convert-ali, допускается новый SAT. Действительная совместимость дерева и изменение весов NOT RUN.

H TESTED для Gr.fst v4. Реальный small-ru, test_lm.py, неизменный SHA-256 final.mdl 36d67b53dc90d96ea48097f9e17e7c5937689ad76cb8bed25091317bbaf25919. ASR2 и Vosk 0.3.45 прочли новый граф и вернули одинаковые 12 слов на обучающей фразе. Статический путь KenLM/G2P/rebuild.py NOT RUN.

I TESTED частично. 23 mel / 13 ceps проверены синтетически, допуск float32 rtol 1e-6 и atol 1e-5. На ru-0.42 проверена загрузка. Альтернативные частоты дискретизации вне 16 кГц не поддержаны.

J IMPLEMENTED частично. scripts/parity.py и tests/test_parity.py. Формулы метрик TESTED. Внешние MFCC и компоненты nnet3 NOT RUN, вектор фиксирован на обеих сторонах. Эталонов для внутренних статистик адаптации и WFST пока нет.

K TESTED. Два новых venv, pip check успешен. Wheel с web, python -I, реальный WAV в трёх разбиениях, HTTP, WebSocket, 44/44 теста без пропусков. Физический микрофон и браузер NOT RUN.

L IMPLEMENTED. Добавлены русские руководства, примеры команд и ограничения. Инструкции Linux требуют независимой проверки.

M TESTED частично. После повторной сборки wheel 44/44 теста, pip check, проверка HTTP и WebSocket прошли. CLI вернул непустые результаты на russian, e20 и ru-0.42 (кириллица в консоли искажена, WER не вычислялся). Исправлены OpenBLAS, проверка артефактов упаковки и передача i-vector в эталонное декодирование. Linux-запуск, fine-tuning, новый HCLG, независимый послойный паритет и микрофон остаются открытыми. Скрытых импортов Kaldi/Vosk в ruasr2 не найдено.
