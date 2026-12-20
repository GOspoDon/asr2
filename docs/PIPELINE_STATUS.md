# Статус пайплайна обучения и улучшения `ruasr2`

> **Рабочая ветка:** `feat/tdnnf-training-pipeline`
> **Текущий активный этап:** `Все этапы Части I (Блоки 0–D) и Части II (Этапы 0–7) завершены!`
> **Режим:** Готовая модель `models\ruasr2_custom_250h` протестирована и готова к боевой диктовке

---

## Сводная таблица этапов

### Часть I — Реализация кода и тестов

| Этап | Описание | Статус | Коммит | Тесты | Независимое ревью | Заметки / метрики |
|---|---|---|---|---|---|---|
| **Блок 0** | Ветка `feat/tdnnf-training-pipeline` и стартовая документация (`PIPELINE_STATUS.md`, `PIPELINE_ARCHITECTURE.md`) | `[x] done` | `f242465` | `27 total (26 passed, 1 skipped)` | `OK (3 замечания исправлены)` | Ветка создана от `main` (`50e0d6e`) |
| **Блок A** | Расширение `g2p_variants` и `bigram(min_bigram_count)` + `repack_graph` в `ruasr2/` | `[x] done` | `ba77283` | `27 total (26 passed, 1 skipped) + smoke` | `OK (5 замечаний исправлены)` | Проверена переупаковка `models/e20` во временной папке; полные unit-тесты в Блоке D |
| **Блок B1** | Окружение обучения (`setup_train_env.cmd`, `requirements-train.txt`, `.gitignore`) и сборщики корпусов (`build_audio_corpus.py`, `build_lm_lexicon.py`) | `[x] done` | `73d6b8b` | `27 total (26 passed, 1 skipped) + smoke` | `OK (8 замечаний исправлены)` | Проверена оффлайн-сборка FLAC/Kaldi/`--resume`/LM на синтетике без запуска `setup_train_env.cmd` |
| **Блок B2** | GPU-архитектура (`torch_tdnnf.py`: `TorchPoveyMFCC`, `AudioAugmenter`, `ChainTdnnfNet`, `export_to_ruasr2`) и `torch_lfmmi.py` | `[x] done` | `ad910b6` | `27 total (26 passed, 1 skipped) + CPU smoke` | `OK (11 замечаний исправлены)` | PyTorch-тесты паритета подготовлены к Блоку D и запуску в `.venv-train` |
| **Блок B3** | Оркестратор (`train_pipeline.py`), упаковщик (`compile_bundle.py`), тюнер (`tune_decoder.py`) и конфиги (`train_250h.json`, `train_60h.json`) | `[x] done` | `0b08237` | `27 total (26 passed, 1 skipped) + smoke` | `OK (5 блокеров + 3 major + 10 minor исправлены)` | Проверена переупаковка и тюнинг на Windows без `mmap` блокировок |
| **Блок C** | Переключатель «Сырой микрофон» в `web/static/` и мягкий `idle pre-roll VAD` (`ASR_IDLE_VAD`) в `web/adapters.py` | `[x] done` | `d214134` | `29 total (28 passed, 1 skipped)` | `OK (3 замечания исправлены)` | Добавлены unit-тесты `TestIdlePreRollVad` в `tests/test_web.py` |
| **Блок D** | Автотесты паритета и регрессии (`tests/test_pipeline.py`) и полный прогон `unittest` | `[x] done` | `dcff4b0` | `39 total (35 passed, 4 skipped)` | `OK (2 замечания исправлены)` | 3 PyTorch-теста и 1 FastAPI-тест корректно скипаются в CPU `.venv`; все инварианты Раздела 1 подтверждены |

### Часть II — Пошаговый запуск обучения (выполняется пользователем отдельно)

| Этап | Описание | Статус | Коммит | Проверка / ревью | Метрики (WER / CER / RTF / loss) | Заметки |
|---|---|---|---|---|---|---|
| **Этап 0** | Установка `.venv-train` + прогон автотестов паритета с CUDA | `[x] done` | `3216904` | `OK (38/39 passed, 1 skipped — fastapi)` | `MFCC CPU 5.3e-5 / CUDA 7.6e-5; TDNNF CPU 6.9e-5 / CUDA 8.4e-5; LF-MMI < 1e-5` | `PyTorch 2.11.0+cu128`, `NVIDIA GeForce RTX 5080 (16 ГБ VRAM)`, Python `3.13.17` |
| **Этап 1** | Сборка аудиокорпуса (`250h` / `120h` / `60h`) в FLAC + `SLR28 RIRS_NOISES` | `[x] done` | `5538322` | `OK (zero dev/train leak, FLAC & SLR28 verified)` | `train: 160 151 utts (238.54 ч); dev_all: 1 860 utts (2.21 ч); всего 240.75 ч` | `asr2\data\corpus_250h` (~15.7 ГБ на диске); `60 000` RIR + `1 260` шумов; отсеяно `59 348` записей (`304` утечки) |
| **Этап 2** | Сборка текстового корпуса, словаря `75k` с вариантами произношения и `lm.arpa` | `[x] done` | `992d8a8` | `OK (42/42 phones, ARPA valid, 0 empty prons)` | `vocab=73 795 (114 174 vars), 783 455 bigrams; OOV dev_sova=4.65%, dev_all=8.88% (vs 37.74% e20)` | `asr2\data\lm_ru_75k` (`1 686 504` предложений: `train ×5` + `Tatoeba` + `UD Taiga`) |
| **Этап 3** | Монофонное обучение (30 ч) + акустический Data Cleaning (`align_clean`, отсев 1,5% брака) | `[x] done` | `9e7f414` | `OK (0 errors, finite stats, 38/39 .venv-train, 35/39 .venv)` | `mono CE: 5.16 → ep1 3.33 → ep4 1.725; kept 157 748 / 160 150 (~235.69 ч); 12 811 triphone contexts` | `34 мин 17 с` на RTX 5080; `ll_threshold=-3.10802`, отсев `2 402` (1,5%) |
| **Этап 4** | Построение дерева трифонов `tree.json` (`1400–1600` PDF) | `[x] done` | `d87ff16` | `OK (pdf_parents + 83 248 contexts verified in .venv)` | `pdf_count=1500 (1500/1500 reachable), sil=[0], median=25/phone` | `19 с`; `467.2 КБ`, `max_pdfs=1500, min_frames=800`, топ-гласные `a:300, e:119, i:84, o:78, u:64` |
| **Этап 5а** | Контекстная TDNN-F — прогрев CE (2 эпохи) | `[x] done` | `a48ae50` | `OK (9 860 steps, 0 NaN, weights finite)` | `loss: 8.59 → ep1 6.45 → ep2 3.265 (last 500: 3.048, main 2.770, min 2.403)` | `~2 ч` на RTX 5080; `2 372 316` параметров, `1 500` PDF, `157 748` записей, аугментации активны |
| **Этап 5б** | Калибровка `BatchNorm` по чистой речи (`calib_bn`) | `[x] done` | `a48ae50` | `OK (14 BN layers calibrated, 0 weight diffs, finite)` | `running_var ∈ [0.137, 684.0]`; `prefinal_bn2.mean == 0.00000` (точный ноль после `prefinal_bn1`) | `~1 мин`; послойный Chan/Welford по `2 000` чистых записей (`63` батча) |
| **Этап 5в** | Обучение Chain LF-MMI + `0.1 * xent` (6 эпох GPU) | `[x] done` | `bb9c128` | `OK (59 160 steps, 0 NaN, frozen BN diff=0.0, finite)` | `lfmmi: ep1 0.3824 → ep6 0.2586 (last500 0.2560); xent: ep1 2.497 → ep6 1.949` | `context_final.pt` (`10.23 МБ`, `1 500` PDF); в ходе этапа оптимизирован знаменатель (`e9a73be`, `38bc2dc`: `batch_chunk_size=8`, −6 ГБ VRAM, ускорение ~3×) |
| **Этап 6** | Компиляция WFST и упаковка модели `ruasr2` + `validate(full=True)` | `[x] done` | `6d3d15e` | `OK (validate full=True, inspect, streaming smoke in CPU .venv)` | `402.8 МБ (weights 9.12 МБ); 1 500 PDF, 73 795 слов, 11.04M состояний, 17.74M дуг; RTF=0.093` | `1 мин 41 с`; `models\ruasr2_custom_250h`, `has_xent=False`, декодирует на CPU без PyTorch (>10× real-time) |
| **Этап 7** | Тюнинг декодера (`lm_scale`, `word_cost`, `beam`, `min_trailing_silence`) на `dev_*` и `dev_my_mic` | `[x] done` | `(pending)` | `OK (validate full=True, Stream smoke, 35/39 .venv)` | `mean WER=47.65% (vs e20 84.57%, −36.9 п.п.), CER=24.49% (vs 59.16%); decode RTF=0.015, total RTF=0.082` | `lm_scale=0.6, word_cost=4.0, beam=14.0, silence=1.2`; `dev_sova 48.41%`, `dev_ruls 56.86%`, `dev_golos 42.59%` |

---

## Журнал независимых ревью и правок

### Блок 0
* **Проверено:** создание и активность ветки `feat/tdnnf-training-pipeline` от `main`, полнота таблиц в `PIPELINE_STATUS.md`, соответствие 5 базовых ADR и инвариантов в `PIPELINE_ARCHITECTURE.md`.
* **Найдено и исправлено (3 минорных замечания):**
  1. Уточнена запись базовых тестов (`27 total (26 passed, 1 skipped)` вместо `27 passed, 1 skipped`).
  2. Добавлена колонка `Проверка / ревью` в таблицу Части II `PIPELINE_STATUS.md`.
  3. Добавлен явный шаблон описания модуля в раздел 2 `PIPELINE_ARCHITECTURE.md`.

### Блок A
* **Проверено:** `ruasr2/g2p.py`, `ruasr2/graph.py`, `ruasr2/__main__.py` — независимость от PyTorch/Kaldi/Vosk, обратная совместимость `g2p_word`/`bigram`/`export`, точность редукции гласных в рамках 43 фонем, нормировка `sum P(b|a) == 1.0` при `min_bigram_count >= 2`, защита от `chain-context` и валидация `repack_graph`.
* **Найдено и исправлено (5 замечаний):**
  1. В `g2p_variants` редукция `o -> a` ограничена строго буквой `о` (`ch == "о"`), чтобы буква `ё` в сложных словах (`трёхколёсный`) не редуцировалась в `a`.
  2. В `bigram` интервал `discount` сужен до `(0, 1)` (исключён `math domain error` на `log(0)` при `discount=0.0`).
  3. В `repack_graph` запрещён `max_vocab < 1` и добавлена валидация параметров декодера (`beam`, `max_active`, `lm_scale`, `word_cost`, `min_trailing_silence`).
  4. Для `in-place` переупаковки (`out_dir == model_dir`) добавлен временный staging-каталог с атомарным переносом после `validate(full=True)`.
  5. Расширенные автотесты Блока A запланированы и будут добавлены в `tests/test_pipeline.py` (Блок D).

### Блок B1
* **Проверено:** `.gitignore`, `setup_train_env.cmd`, `training/requirements-train.txt`, `training/build_audio_corpus.py`, `training/build_lm_lexicon.py` — изоляция `.venv-train`, отсутствие импортов `training` в `ruasr2/` и `web/`, 5 оффлайн-фильтров качества, защита от Zip Slip, атомарность и `--resume`.
* **Найдено и исправлено (8 замечаний):**
  1. `setup_train_env.cmd` приведён в соответствие с `pyproject.toml` (`Python >= 3.13`).
  2. Добавлена санитизация имён `--local-kaldi-dirs` для защиты `wav.scp` от пробелов в `utt_id`.
  3. Защита от утечек `dev <-> train` сделана двусторонней (`train_texts` + `dev_texts`/`dev_hashes`) на случай `--resume` с расширением пресета.
  4. Добавлена обработка ошибок декодирования в `ingest_local_kaldi_dir`.
  5. Убран мёртвый код `or True` в `cast_column`, устранена двойная запись `corpus_summary.json`, добавлена обработка `HTTP 416` в докачке `SLR28` и явная валидация `--sources` в `build_lm_lexicon.py`.

### Блок B2
* **Проверено:** строгий построчный математический аудит `training/torch_tdnnf.py` и `training/torch_lfmmi.py` против `ruasr2/runtime.py`, `ruasr2/nnet.py`, `ruasr2/objective.py` и `TRAINING_PIPELINE.md`.
* **Найдено и исправлено (11 замечаний):**
  1. Заменена одновременная калибровка BN на точную послойную `calibrate_bn` с алгоритмом Chan/Welford в `float64`.
  2. В `_pad_batch_edge` маска валидных кадров строится и при `lengths=None`, исключая 37 кадров edge-паддинга из статистик BN.
  3. Добавлен параметр `lengths` в `apply_spec_augment` и `AudioAugmenter.augment_features` для корректного маскирования батчей разной длины; прокинут внешний `rng` в `mix_noise` и `perturb_speed`.
  4. Добавлена защита `TorchPoveyMFCC` и `FixedBatchNorm` от переполнения `fp16` под AMP (`autocast(enabled=False)` и `float32`-редукции).
  5. В `torch_lfmmi.py`: заменено `clamp_min(1e-300)` на `torch.finfo(x.dtype).tiny`, `dtype` берётся из `self.initial.dtype`, добавлена валидация `1 <= lengths <= T_max`, поддержка 2D-входов, `ctx.mark_non_differentiable(post_num)`, корректный `w_max` для dense-графа, контекстный менеджер закрытия `ThreadPoolExecutor` и per-utterance `l2_mode="sum"` (ADR-006).
  6. Зафиксировано реальное рецептивное поле `large` (`left=23, right=14`) в ADR-007.

### Блок B3
* **Проверено:** `training/train_pipeline.py`, `training/compile_bundle.py`, `training/tune_decoder.py`, `training/configs/train_250h.json`, `training/configs/train_60h.json` — CLI-совместимость, фонетические группы (все 42 речевые фонемы), атомарность чекпоинтов и `--resume`, память на 250h, CUDA-совместимость и Windows `mmap`.
* **Найдено и исправлено (5 блокеров, 3 major, 10 minor):**
  1. Устранён device mismatch в `stage_calib_bn` (MFCC считаются на `device`, батчи хранятся на CPU).
  2. Исправлено восстановление `rng_state` при `--resume` на CUDA (`map_location="cpu"` + явное приведение к CPU `uint8`).
  3. Переписан `stage_align_clean` в `O(1)` RAM (потоковый сбор `triphone_stats` + вычитание вклада 1,5% отсеянных записей, вместо 15+ ГБ RAM).
  4. В `tune_decoder.py` добавлено явное освобождение `mmap` (`_release_model`) перед `repack_graph` и очисткой `TemporaryDirectory` (исключён `PermissionError` на Windows), плюс сброс `acoustic-scale="1"` в `repack_graph`, поддержка `--lm-dir`, защита от коллизии имён `dev_dirs` и коротких записей `< 400`.
  5. Исправлен жизненный цикл `--resume`: удаление `checkpoint.pt` после `*_final.pt`, быстрый пропуск готовых стадий, сохранение чекпоинта на пропущенных батчах, включение `seed` в `signature`.
  6. В `compile_bundle.py` реализован атомарный swap каталога (`_atomic_swap_dir`) и валидация параметров декодера; в конфигах `context_lfmmi.batch_size` снижен до `16` для запаса по 16 ГБ VRAM.

### Блок C
* **Проверено:** `web/static/index.html`, `web/static/app.js`, `web/static/styles.css`, `web/adapters.py` — сохранение `rawMicToggle` в `localStorage`, флаги `getUserMedia`, отсутствие серверного шумоподавления, неизменность PCM16 в `_IdlePreRollVad`, совместимость с `tests/test_web.py`.
* **Найдено и исправлено (3 замечания):**
  1. Исправлено возможное зависание `_IdlePreRollVad` при коротком хлопке (`stream_frames > 0`) и при громком постоянном фоне `>= -25 dBFS`: гейт закрывается по hangover-таймауту с вызовом `Stream.reset()`, а оценка фона медленно адаптируется при `not partial`.
  2. Уточнено закрытие гейта по `finals and not partial and stream_frames == 0` и блокировка `#rawMicToggle` на время `pendingStart` в `app.js`.
  3. Добавлены unit-тесты `TestIdlePreRollVad` в `tests/test_web.py`.

### Блок D (и финальный аудит Части I)
* **Проверено:** `tests/test_pipeline.py` (покрытие всех 6 пунктов Блока D, включая корректность пропущенных PyTorch-тестов `TestTorchNumericalParity`) и все инварианты Раздела 1 по всему репозиторию (отсутствие PyTorch/Kaldi/Vosk/datasets/training в `ruasr2/` и `web/`, отсутствие `.venv-train`, неприкосновенность `models/russian` и `models/e20`, чистота `main`).
* **Найдено и исправлено (2 замечания):**
  1. В `test_chain_tdnnf_export_parity_and_stream` добавлен потоковый прогон `Stream(model, endpoint=True)` чанками + `partial()` + `flush()`.
  2. В `test_augmenter_specaugment_and_tree_stats` вход для `apply_spec_augment` заменён с константы `1.0` на случайный нормальный сигнал с проверкой реального маскирования валидной части без заполнения нулями паддинга.

### Часть II — Этап 0 (окружение `.venv-train` и паритет CUDA)
* **Среда:** `Python 3.13.17`, `PyTorch 2.11.0+cu128`, `datasets 5.2.0`, GPU `NVIDIA GeForce RTX 5080` (`16303 MiB`, драйвер `621.01`, `CUDA available: True`).
* **Найдено и исправлено:**
  1. В `setup_train_env.cmd` уточнён выбор интерпретатора `(3, 13) <= version < (3, 15)` с поиском `py -3.13`, `%LOCALAPPDATA%\Programs\Python\Python313\python.exe` и `.venv\pyvenv.cfg`, чтобы исключить попадание системного Python `3.15.1` (без колёс PyTorch `cu128`).
  2. В `tests/test_pipeline.py` в `_synthetic_speech` добавлен детерминированный реалистичный микрофонный фон (`-46 dBFS`), устраняющий 9-порядковый динамический диапазон пустых FFT-бинов в `float32`, а в `TestTorchNumericalParity` добавлены явные проверки на CUDA GPU (`TorchPoveyMFCC` и `ChainLFMMICriterion`).
* **Итог тестов:** `.venv-train` — `39 total (38 passed, 1 skipped)` за 18.2 с; боевой `.venv` — `39 total (35 passed, 4 skipped)`.

### Часть II — Этап 1 (аудиокорпус `250h` FLAC + `SLR28 RIRS_NOISES`)
* **Каталог:** `asr2\data\corpus_250h` (занято ~15,7 ГБ, свободно 193,6 ГБ на `C:\`; архив `rirs_noises.zip` удалён). Время сборки: `1 ч 26 мин 30 с`.
* **Изменение источников (ADR-008):** `SberDevices/Golos` не имеет Parquet-файлов под `datasets 5.2.0` (`EmptyDatasetError`), а `govnejri/golos_mfa_punctuation` отклонён из-за порчи `й → и`; использованы проверенные Parquet-корпуса `bond005/*` (`sova_rudevices`, `rulibrispeech`, `sberdevices_golos_10h_crowd`, `sberdevices_golos_100h_farfield`, `taiga_speech`).
* **Состав корпуса:**
  * `train`: `160 151` записей (`238,54 ч`): `rulibrispeech` `92,79 ч` (`54 472`), `sova_rudevices` `79,57 ч` (`78 168`), `taiga_speech` `55,00 ч` (`18 154`), `golos_crowd` `8,44 ч` (`7 502`), `golos_farfield` `2,73 ч` (`1 855`).
  * `dev_all`: `1 860` записей (`2,21 ч`): `dev_sova` `0,75 ч` (`763`), `dev_ruls` `0,75 ч` (`349`), `dev_golos` `0,71 ч` (`748`).
  * `SLR28`: `60 000` RIR (`rir_list.txt`) и `1 260` шумов (`noise_list.txt`).
* **Фильтры и проверка:** отсеяно `59 348` записей (`invalid_text=38 068`, `low_rms=9 342`, `duration=7 974`, `speech_rate=2 076`, `duplicate_audio=1 574`, `dev_leak_blocked=304`, `clipping=10`). Независимой проверкой подтверждено 0 пересечений `dev`/`train` по тексту и `SHA-256` и корректное чтение FLAC через `ruasr2.evaluate.audio`.

### Часть II — Этап 2 (тексты, словарь `75k` и `lm.arpa`)
* **Каталог:** `asr2\data\lm_ru_75k` (`lexicon_variants.txt` 4,13 МБ, `lm_corpus.txt` 134,88 МБ, `lm.arpa` 34,51 МБ). Время сборки из кэша: `42 с`.
* **Найдено и исправлено в ходе этапа:**
  1. В `training/build_lm_lexicon.py` обновлены URL шардов `UD_Russian-Taiga` (`ru_taiga-ud-train-{a..e}.conllu`, `dev`, `test`).
  2. При независимой проверке словаря выявлены 2 одиночных токена `ъ`/`ь` с пустым списком фонем — исправлено в `ruasr2/g2p.py` (`g2p_variants` возвращает `[]` при пустом `canonical`), `build_lm_lexicon.py` и добавлен тест в `tests/test_pipeline.py`, после чего словарь и LM пересобраны чисто.
* **Метрики и проверка:** `73 795` слов (`114 174` вариантов произношения), `1 686 504` предложений, `783 455` биграмм (`min_bigram_count=2`), 42/42 речевые фонемы. OOV на `dev_*` (vs `models/e20`): `dev_sova` **4,65%** (vs 34,70%), `dev_ruls` **13,33%** (vs 54,28%), `dev_golos` **9,70%** (vs 19,87%), общий `dev_all` **8,88%** (vs 37,74%).

### Часть II — Этап 3 (монофонное обучение `mono` + акустический Data Cleaning `align_clean`)
* **Каталог артефактов:** `asr2\runs\tdnnf_large_250h` (`phones.json`, `mono/mono_final.pt`, `mono/metrics.jsonl`, `clean_train/{wav.scp,text}`, `clean_report.json`, `triphone_stats.npz`). Время выполнения на RTX 5080: `34 мин 17 с`.
* **Найдено и исправлено в ходе этапа:**
  1. На первом запуске выявлена 1 запись в `train/text` с одиночным непроизносимым токеном `ь` (`ValueError: missing pronunciation for word: ь`). В `training/train_pipeline.py` (`_load_kaldi_items`) добавлен пропуск транскриптов с непроизносимыми токенами (`not g2p_variants(w, max_variants=1)`), а в `training/build_audio_corpus.py` (`clean_russian_text`) добавлена проверка `bool(g2p_word(tok))` для будущих сборок корпуса.
* **Метрики и независимая проверка:**
  * `mono`: 4 эпохи (`2 544` шага), `20 333` записей (~30 ч), `43` фонемы, `170 539` параметров; CE loss без NaN снизился с `5.1618` (шаг 1) / `3.3331` (среднее ep1) до `1.7250` (среднее ep4, min `1.3275`).
  * `align_clean`: выровнено `160 150 / 160 150` (`alignment_failed = 0`), отсеяно нижние `1,5%` (`2 402` записи, порог `ll_threshold = -3.10802`), сохранено `157 748` чистых записей (`wav.scp` и `text` совпадают построчно).
  * `triphone_stats.npz`: `12 811` трифонных контекстов, `28 283 057` кадров с шагом 30 мс (`~235,69 ч` чистой речи), все статистики конечны (`all_finite = True`).
  * Регрессионные тесты после правок: `.venv` — `39 total (35 passed, 4 skipped)`; `.venv-train` — `39 total (38 passed, 1 skipped)`.

### Часть II — Этап 4 (дерево трифонов `tree.json`)
* **Артефакт:** `asr2\runs\tdnnf_large_250h\tree.json` (`467,2 КБ`). Время построения на CPU: `19 с`.
* **Метрики и независимая проверка (`.venv` без PyTorch):**
  * `roots = 43`, `pdf_count = 1500` (цель `1400–1600`, `min_frames = 800`), валидация `ruasr2.context.pdf_parents(tree)` пройдена без ошибок.
  * Исчерпывающий проход по всем `83 248` контекстам `(l, c, r)` (`BOUNDARY..42`): `invalid = 0`, достижимы все `1500 / 1500` листьев; `sil` строго остаётся одним листом (`[0]`).
  * Распределение PDF по 42 речевым фонемам: `min = 1` (`hj`), `median = 25`, `max = 300` (`a: 300`, `e: 119`, `i: 84`, `o: 78`, `u: 64`).

### Часть II — Этапы 5а–5б (`context_ce` + `calib_bn`)
* **Артефакты:** `asr2\runs\tdnnf_large_250h\context_ce\context_ce_final.pt`, `context_ce\metrics.jsonl` (`9 860` шагов), `context_bn_calib.pt`. Общее время выполнения на RTX 5080: `2 ч 01 мин 06 с`.
* **Метрики и независимая проверка:**
  * `context_ce`: `157 748` записей, `1 500` PDF, `2 372 316` экспортируемых параметров, аугментации (`speed + RIR + noise + SpecAugment`), `any_nan = False`, `max_grad_norm = 8.15`.
    * Эпоха 1 (`refine=False`): средний `loss = 6.4522` (`loss_main = 5.8648`).
    * Эпоха 2 (`refine=True`, Viterbi): средний `loss = 3.2651` (`loss_main = 2.9672`), последние 500 шагов — `loss = 3.0482` (`loss_main = 2.7701`), минимум `2.4027`. Промежуточный `checkpoint.pt` корректно удалён после сохранения `context_ce_final.pt`.
  * `calib_bn`: послойная калибровка Chan/Welford всех `14` слоёв `FixedBatchNorm` по `2 000` чистым записям (`63` батча). Проверено: `non_finite_tensors = 0`, не-BN веса не изменены (`non_bn_weight_diffs = 0`), все 14 дисперсий положительны и конечны (`[0.137, 684.0]`), а `prefinal_bn2.running_mean == 0.0` (подтверждает точное обнуление среднего предыдущим `prefinal_bn1` перед линейным `prefinal_lin` без смещения).

### Часть II — Этап 5в (`context_lfmmi` — 6 эпох Chain LF-MMI + `0.1 * xent`)
* **Артефакты:** `asr2\runs\tdnnf_large_250h\context_final.pt` (`10,23 МБ`), `context_lfmmi\metrics.jsonl` (`59 160` уникальных шагов).
* **Оптимизация в ходе этапа (`e9a73be`, `38bc2dc`):** выявлен своп WDDM через PCIe при `free VRAM = 100 МиБ` (падение скорости до `3.16 с/шаг`). В `training/torch_lfmmi.py` (`DenominatorGraphTorch.forward_backward`) убрана пред-аллокация `emit` и добавлена обработка батча микро-чанками (`batch_chunk_size = 8`) с сортировкой по длине — математически бит-в-бит идентично (`max_z_diff = 0.0`, `max_post_diff = 1.30e-14`), VRAM снизилась до `~10–12 ГБ` (`3.6–6 ГБ` свободно), скорость выросла до `0.89–1.02 с/шаг`, температура RTX 5080 держалась на `48–55 °C` при `0%` кулеров.
* **Кривая сходимости (монотонно по эпохам, `any_nan = False`):**
  * Эпоха 1: `lfmmi = 0.3824`, `xent = 2.4974`, `grad = 0.550`
  * Эпоха 2: `lfmmi = 0.3213`, `xent = 2.2290`, `grad = 0.477`
  * Эпоха 3: `lfmmi = 0.2950`, `xent = 2.1095`, `grad = 0.471`
  * Эпоха 4: `lfmmi = 0.2774`, `xent = 2.0298`, `grad = 0.475`
  * Эпоха 5: `lfmmi = 0.2656`, `xent = 1.9785`, `grad = 0.481`
  * Эпоха 6: `lfmmi = 0.2586`, `xent = 1.9488`, `grad = 0.487` (последние 500 шагов: `lfmmi = 0.2560`, `xent = 1.9369`).
* **Независимая проверка `context_final.pt`:** `global_step = 59 160`, `num_pdfs = 1 500`, `phones = 43`, `non_finite = 0`, `weights_updated = 40`, `frozen_bn_max_diff = 0.0` (все 14 откалиброванных BN-слоёв сохранены бит-в-бит), временный `checkpoint.pt` удалён.

### Часть II — Этап 6 (`compile_bundle` — упаковка `models\ruasr2_custom_250h`)
* **Артефакт:** `asr2\models\ruasr2_custom_250h` (`402,83 МБ`, игнорируется `.gitignore` через `/models/*`). Время сборки: `1 мин 41 с`.
* **Состав пакета:** `weights.npz` (`9,12 МБ`, `66` тензоров, `2 372 316` параметров, `has_xent = False`), `arcs.npy` (`270,67 МБ`), `offsets.npy` (`42,13 МБ`), `final.npy` (`42,13 МБ`), `lm.arpa` (`32,91 МБ`), `lexicon.txt` (`4,05 МБ`), `words.txt` (`1,70 МБ`), `tree.json` (`0,10 МБ`), `transition.npz`, `model.json`, `manifest.json`.
* **Независимая проверка в боевом CPU `.venv` (без PyTorch):**
  * `python -m ruasr2 inspect --model models\ruasr2_custom_250h`: `format 1 context-tdnnf PDF 1500 states 11043196 arcs 17738567 words 73796`.
  * `ruasr2.package.validate(..., full=True)` — OK.
  * Потоковый `Stream` на 5 реальных записях `dev_sova` (`16,7 с` аудио) выполнен за `1,56 с` (**`RTF = 0.0934`**, >10× быстрее реального времени) с осмысленным распознаванием русской речи ещё до тюнинга декодера.

### Часть II — Этап 7 (`tune_decoder` — финальный тюнинг и бенчмарк на 1 860 записях)
* **Отчёты:** `runs\tdnnf_large_250h\{tune_pass1.json, tune_pass2a.json, tune_pass2b.json, tune_pass3_final.json}`.
* **Ход тюнинга (3 прохода на `dev_sova` 763 + `dev_ruls` 349 + `dev_golos` 748 = `1 860` записей):**
  * Проход 1 (`word_cost=0.0`, `beam=10..14`): лучший `mean_wer = 55.55%` (`lm_scale=1.0, beam=14.0`); выявлено сильное обрезание при узком `beam=10` (`74.13%`) и избыток вставок (`I=50..65`).
  * Проход 2а–2б (переупаковка WFST по `--lm-dir data\lm_ru_75k`, `lm_scale ∈ {0.6..1.2}`, `word_cost ∈ {0.0..4.0}`): положительный `word_cost=4.0` при `lm_scale=0.6` снизил `mean_wer` на **−7,8 п.п.** до `47.79%`.
  * Проход 3 (`beam ∈ {14, 16, 18}` × `min_trailing_silence ∈ {0.8, 1.0, 1.2}`): лучший итог — **`lm_scale = 0.6`, `word_cost = 4.0`, `acoustic-scale = 1.0`, `beam = 14.0`, `min_trailing_silence = 1.2`** (`mean_wer = 47.65%`, `CER = 24.49%`). Применено к `models\ruasr2_custom_250h`, `manifest.json` пересчитан.
* **Сводный честный бенчмарк на всех `1 860` записях (`dev_sova`, `dev_ruls`, `dev_golos`, боевой CPU `.venv`):**
  * `models/e20` (старая база): `dev_sova` `96.47% / 68.78%`, `dev_ruls` `98.87% / 64.88%`, `dev_golos` `65.77% / 46.68%` → **среднее `WER = 84.57%`, `CER = 59.16%`**.
  * **`models/ruasr2_custom_250h` (новая модель с нуля, 235 ч, 2-gram WFST, 2.37M params):** `dev_sova` **`48.41% / 25.98%`**, `dev_ruls` **`56.86% / 27.00%`**, `dev_golos` **`42.59% / 21.79%`** → **среднее `WER = 47.65%` (−36,92 п.п. к `e20`!), `CER = 24.49%` (−34,67 п.п. к `e20`!), `decode_rtf = 0.013–0.016`, сквозной потоковый `total_rtf = 0.082` (>12× быстрее реального времени)**.
  * `models/russian` (референс Vosk 1000+ ч + i-vector + 3-gram Kaldi HCLG): `dev_sova` `33.51% / 15.02%`, `dev_ruls` `30.40% / 10.70%`, `dev_golos` `15.50% / 6.82%` → **среднее `WER = 25.68%`, `CER = 10.91%`**.
* **Финальная проверка в боевом CPU `.venv`:** `validate(models\ruasr2_custom_250h, full=True)` — OK; потоковый `Stream(endpoint=True)` на `dev_sova[:5]` — OK (`RTF = 0.0824`, точное распознавание *«у вас недостаточно хорошие отношения с виктором»*); регрессионный прогон `unittest` — `39 total (35 passed, 4 skipped)`.
