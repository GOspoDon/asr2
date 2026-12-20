# Архитектура пайплайна обучения и улучшений `ruasr2`

Документ фиксирует принятые архитектурные решения (ADR) и фактическое устройство модулей, добавляемых и изменяемых в ветке `feat/tdnnf-training-pipeline`.
Описание базового CPU-рантайма и математики ядра см. в [ARCHITECTURE.md](../ARCHITECTURE.md).

---

## 1. Журнал архитектурных решений (ADR)

### ADR-001: Выбор архитектуры `TDNN-F + Chain LF-MMI + WFST`
* **Решение:** Обучать собственную акустическую модель на базе 10 полукаузальных факторизованных блоков `TDNN-F` (`width=512`, `rank=96`, `bypass_scale=0.75`, контекст `left=24` / `right=12` кадров, `subsampling=3`, `~1500` трифонных PDF, `~2,4 млн` параметров) с критерием `Chain LF-MMI + 0.1 * xent` и статическим декодированием по плоскому WFST.
* **Обоснование:**
  * Существующий боевой движок `ruasr2/nnet.py` и `ruasr2/runtime.py` уже поддерживает все требуемые дескрипторы (`Append`, `Offset`, `Scale`, `Sum`, `BatchNorm`, `Tdnn`, `NaturalGradientAffine`, `Linear`, `ReLU`) и асимметричный контекст (`left != right`) без модификации рантайма.
  * Полукаузальный контекст (240 мс истории слева, 120 мс заглядывания вперёд) обеспечивает быструю потоковую выдачу `partial` и низкий RTF на CPU.
  * Вспомогательная голова `output_xent` стабилизирует градиенты в LF-MMI и отбрасывается при экспорте в `model.json` / `weights.npz`, не создавая накладных расходов на инференсе.
* **Отклонённые альтернативы:** End-to-end Conformer/Whisper/RNN-T требуют смены боевого CPU-рантайма и несовместимы с форматом комплекта `ruasr2` версии 1 (и его низкой потоковой задержкой на CPU).

### ADR-002: Фиксированный фронтенд `MFCC-40` (`pcm16-16000-mfcc40-25ms-10ms-povey-v1`)
* **Решение:** Сохранить строго 40 high-res MFCC (16 кГц mono, окно Повей 25 мс, шаг 10 мс, DC removal, предыскажение `0.97`, FFT 512, 40 мел-фильтров 20–7600 Гц, DCT-40 + лифтер 22, без дизеринга) с вычислением локальных временных разностей 1-го и 2-го порядка (`120` каналов) и входным `BatchNorm(120)` внутри графа сети.
* **Обоснование:** Сокращение до 13 MFCC стирает спектральные различия русских мягких/твёрдых согласных и шипящих (`ш/щ/с/сь`). Локальные дельты + входной `BatchNorm(120)` компенсируют различия АЧХ и громкости микрофонов без ручного CMN.
* **Отклонённые альтернативы:** 13 MFCC; внешняя нормализация CMVN с утечкой в будущее (ломает потоковость).

### ADR-003: Отказ от серверного шумоподавления в пользу аугментаций и «сырого микрофона»
* **Решение:** Не добавлять в `ruasr2/` или `web/` серверные шумодавы (RNNoise, Wiener, spectral subtraction). Шумоустойчивость обеспечивается на этапе обучения (`SLR28 RIRS_NOISES`, speed perturbation `0.9x/1.0x/1.1x`, шум SNR `10–25 дБ`, изменение громкости, `SpecAugment`), а в браузере добавляется опция отключения WebRTC DSP (`noiseSuppression`, `autoGainControl`, `echoCancellation`) и мягкий `idle pre-roll VAD` без искажения речевого сигнала.
* **Обоснование:** Агрессивные спектральные шумодавы вырезают глухие русские согласные (`ф/х/с/ш/т/п`) и порождают «музыкальный шум», на который акустическая модель реагирует вставками.
* **Отклонённые альтернативы:** Встраивание RNNoise / спектрального вычитания перед `MFCC`.

### ADR-004: Разделение окружений (`.venv` vs `.venv-train`) и независимость боевого рантайма
* **Решение:** Все зависимости обучения (PyTorch CUDA, `datasets`, `soundfile`, `scipy`, `tqdm`, `threadpoolctl`) устанавливаются исключительно в изолированное окружение `asr2/.venv-train`, которое добавляется в `.gitignore`. Пакет `ruasr2/` и `web/` остаются полностью свободными от импортов PyTorch, Kaldi и Vosk.
* **Обоснование:** Боевой веб-сервер и CPU-инференс остаются лёгкими, воспроизводимыми и не тянут гигабайтные CUDA-библиотеки.
* **Отклонённые альтернативы:** Добавление PyTorch в корневой `requirements.txt` или в боевой `.venv`.

### ADR-005: Внешний текстовый корпус и словарь `75 000` слов с отсечением редких биграмм
* **Решение:** Собирать словарь (`до 75 000` слов с вариантами редукции гласных `g2p_variants`) и биграммную LM Кнесера–Нея из отдельного текстового корпуса (`Tatoeba Russian`, `UD Russian-Taiga`, повторённые `×5` транскрипции акустического `train`), поддерживая отсечение редких биграмм (`min_bigram_count >= 2`) с точным перерасчётом backoff-весов (`sum P(b|a) == 1.0`) и переупаковку графа `repack-graph` для любых обученных моделей.
* **Обоснование:** Словарный запас в 9,5 тыс. слов ограничивает живую диктовку высоким OOV, а сохранение всех единичных биграмм на словаре 75k раздувает `arcs.npy`. Отсечение редких биграмм удерживает размер `arcs.npy` в пределах 120–220 МБ без нарушения вероятностной нормировки.
* **Отклонённые альтернативы:** Построение LM только по транскрипциям аудиокорпуса; наивное удаление биграмм без пересчёта `bow`.

### ADR-006: L2-регуляризация выходов в `ChainLFMMICriterion` (`l2_mode="sum"`) и `float64` знаменатель
* **Решение:** Вычислять знаменатель LF-MMI по умолчанию в `float64` и использовать в `ChainLFMMICriterion` per-utterance нормировку всех слагаемых (`lfmmi`, `xent`, `l2`) с `l2_mode="sum"` (`0.5 * sum_p(scores^2) / L_b`, с опцией переключения на `"mean"`).
* **Обоснование:** В `float32` экспонента в log-полукольце уходит в underflow уже при перепаде логитов `> 88`, а деление L2-штрафа на `num_pdfs = 1500` ослабляет регуляризацию в ~1500 раз по сравнению со стандартом Kaldi chain, допуская дрейф логитов. Расчёт в `float64` даёт паритет `< 1e-12` против `ruasr2.objective.lf_mmi`.
* **Отклонённые альтернативы:** `float32`-знаменатель по умолчанию; деление L2 на `num_pdfs` без пересмотра коэффициента `5e-5`.

### ADR-007: Автоматический расчёт рецептивного поля (`left=23, right=14`) и послойная калибровка `BatchNorm`
* **Решение:** Вычислять `left` и `right` автоматически как сумму `2` (от `input_delta` `Offset(±2)`) и сдвигов всех TDNN-F блоков (`left=23, right=14` для `large`, `left=11, right=8` для `mono`); выполнять этап `calib_bn` строго **послойно** от входа к выходу по алгоритму Chan/Welford в `float64`.
* **Обоснование:** Учёт `±2` кадров от `input_delta` гарантирует побитное совпадение потокового `Stream._run` и офлайн `Model.acoustic_scores` (в черновой арифметике мастер-плана `24/12` правый контекст дельт не учитывался). Послойная калибровка BN исключает каскадный дрейф распределений глубоких слоёв от первых батчей, а Chan/Welford предотвращает потерю точности на каналах с большим средним (`c0`).
* **Отклонённые альтернативы:** Жёстко заданный `right=12`; одновременная калибровка всех 14 BN-слоёв за один проход.

### ADR-008: Parquet-источники `Golos` + `taiga_speech` в `build_audio_corpus.py` под `datasets>=5`
* **Решение:** Использовать нативные Parquet-репозитории `bond005/sberdevices_golos_10h_crowd`, `bond005/sberdevices_golos_100h_farfield` и `bond005/taiga_speech` вместе с `bond005/sova_rudevices` и `bond005/rulibrispeech` для набора `250h`.
* **Обоснование:** В `datasets 5.x` удалена поддержка Python-скриптов загрузки (`SberDevices/Golos` не содержит Parquet и возвращает `EmptyDatasetError`), а альтернативное зеркало `govnejri/golos_mfa_punctuation` содержит дефектную транскрипцию с заменой `й → и` («Саратовскии», «Наиди»), непригодную для фонемной модели. Репозитории `bond005/*` проверены напрямую (16 кГц, чистая кириллица с `й`, нативный Parquet streaming).
* **Отклонённые альтернативы:** Даунгрейд `datasets<4` с небезопасным `trust_remote_code=True`; использование `govnejri/golos_mfa_punctuation`.

---

## 2. Устройство и принцип работы модулей

Каждый реализованный модуль описывается по единому шаблону:
* **Назначение:** какую задачу решает модуль в пайплайне.
* **Входы и выходы:** форматы файлов, аргументов и тензоров.
* **Ключевые классы и функции:** публичный API и точки входа.
* **Поток данных / принцип работы:** пошаговая схема преобразований.
* **Ограничения и инварианты:** известные допущения и границы ответственности.

*(Раздел пополняется по факту реализации каждого блока A → B1 → B2 → B3 → C → D.)*

### Блок A — Расширения ядра `asr2/ruasr2/`

#### `ruasr2/g2p.py`
* **Назначение:** Фонематическая транскрипция русских слов и генерация вариантов произношения с учётом редукции гласных.
* **Входы и выходы:** Слово (кириллица, нижний регистр), опциональный индекс ударной гласной `stress_vowel_idx: int | None` и лимит `max_variants: int = 2` → список вариантов произношения `list[list[str]]` строго в алфавите 43 фонем.
* **Ключевые функции:** `g2p_word(word)` (сохранена без изменения поведения), `g2p_variants(word, stress_vowel_idx=None, max_variants=2)`, внутренние `_g2p_items` / `_items_to_phones`.
* **Принцип работы:** При известном ударении (передан валидный `stress_vowel_idx` или в слове присутствует буква `ё`) строится редуцированный вариант: безударная буква `о` → `a` (аканье, буква `ё` не редуцируется), безударная `е` после мягкого согласного (`soft=True`, включая `ч/щ/j` и смягчённые парные, но не после твёрдых `ж/ш/ц` и не для `э`) → `i` (иканье), затем добавляется канонический вариант. При неизвестном ударении для слов с `о` и 2+ гласными добавляется второй вариант с аканьем (если все гласные — `о`, последняя сохраняется ударной).
* **Ограничения и инварианты:** 0 новых фонем; выход `stress_vowel_idx` за диапазон числа гласных безопасно откатывается к эвристике без исключения.

#### `ruasr2/graph.py` и `ruasr2/__main__.py`
* **Назначение:** Построение сглаженной биграммной LM с опциональным отсечением редких биграмм и пересборка плоского WFST-графа для уже обученных моделей `monophone-tdnnf` и `context-tdnnf`.
* **Входы и выходы:** Корпус предложений (или файл `lm_text`), опциональный словарь `lexicon_path`, исходный комплект модели `model_dir` → переупакованный комплект `out_dir` (`arcs.npy`, `offsets.npy`, `final.npy`, `transition.npz`, `words.txt`, `lexicon.txt`, `lm.arpa`, `model.json`, `weights.npz`, `tree.json` для контекстных, `manifest.json`).
* **Ключевые функции:** `bigram(sentences, path, min_bigram_count=1, discount=0.75)`, `compile_word_graph(...)`, `export(...)`, `repack_graph(...)`; CLI-подкоманда `python -m ruasr2 repack-graph`.
* **Принцип работы:** В `bigram` при `min_bigram_count > 1` сохраняются только пары с `n >= min_bigram_count`, а вес возврата пересчитывается точно как `bow = (total - sum_kept(max(n - D, 0))) / total`, что сохраняет строгую нормировку `sum_b P(b|a) = 1.0` и уменьшает размер `arcs.npy`; при `min_bigram_count == 1` формула побитно совпадает с исходной. В `repack_graph` проверяется совместимость семейства (`monophone-tdnnf` / `context-tdnnf`) и числа PDF, переносится `weights.npz`, словарь ограничивается топ-`max_vocab` словами (с фильтрацией OOV-предложений), пересобирается граф (при `in-place` через временный staging-каталог), выполняется `seal` и `validate(full=True)`.
* **Ограничения и инварианты:** `discount` строго в `(0, 1)`, `min_bigram_count >= 1`, `max_vocab >= 1`, параметры декодера валидируются; семейство `chain-context` (`models/russian`) явно отклоняется. Без зависимостей от PyTorch/Kaldi/Vosk.

### Блок B1 — Окружение обучения и сборщики корпусов (`asr2/training/`)

#### `training/requirements-train.txt`, `setup_train_env.cmd` и `.gitignore`
* **Назначение:** Создание изолированного виртуального окружения обучения `asr2/.venv-train` с PyTorch CUDA (`cu128`), `datasets`, `soundfile`, `sounddevice`, `scipy`, `numba`, `numpy`, `tqdm`, `threadpoolctl` и editable-установкой `ruasr2` (`--no-deps`).
* **Входы и выходы:** Запускается пользователем вручную на Этапе 0 (`setup_train_env.cmd`) → каталог `asr2/.venv-train` (исключён из Git через `/.venv-train/` в `.gitignore`).
* **Принцип работы:** Проверяет наличие Python `>= 3.13` (согласно `pyproject.toml`), ставит `torch` из индекса `cu128`, затем зависимости обучения и `ruasr2`, в конце проверяет `torch.cuda.is_available()`.
* **Ограничения и инварианты:** Боевой `.venv`, `ruasr2/` и `web/` остаются без PyTorch и `datasets`.

#### `training/build_audio_corpus.py` (Этап 1)
* **Назначение:** Потоковая сборка и фильтрация русского аудиокорпуса (`sova_rudevices`, `rulibrispeech`, `Golos crowd/farfield` и локальные Kaldi-каталоги) в сжатый без потерь FLAC 16 кГц mono + скачивание и индексация `SLR28 RIRS_NOISES`.
* **Входы и выходы:** Пресет (`smoke` / `60h` / `120h` / `250h`), `--out-dir`, `--local-kaldi-dirs`, `--download-noises`, `--resume` → `audio/<split>/<source>/*.flac`, `manifest.jsonl`, Kaldi-каталоги `train/`, `dev_sova/`, `dev_ruls/`, `dev_golos/`, `dev_all/` (`wav.scp`, `text`), `corpus_summary.json`, `augment_rirs_noises/{rir_list.txt,noise_list.txt}`.
* **Ключевые классы и функции:** `CorpusBuilder`, `to_pcm16_mono_16k`, `clean_russian_text`, `filter_utterance`, `write_flac_atomic`, `export_kaldi_splits`, `download_rirs_noises`, `index_rirs_noises`.
* **Принцип работы:** Декодирует поток HF с `Audio(decode=False)` через `soundfile` и полифазный ресемплинг `resample_poly`; применяет 5 оффлайн-фильтров (длительность `0.6–20.0 с`, темп `3–25 симв/с`, `RMS >= -50 dBFS`, клиппинг `< 5%` при `|x| >= 0.998`, только кириллица без цифр/латиницы, SHA-256 по PCM16); собирает `dev_*` до `train` и поддерживает двустороннюю блокировку пересечений текстов и аудио (`dev_hashes`, `dev_texts`, `train_texts`) даже при `--resume` с расширением пресета. Запись FLAC и `wav.scp`/`text` атомарна, распаковка ZIP защищена от Zip Slip, докачка `SLR28` обрабатывает `HTTP 416`.
* **Ограничения и инварианты:** 6-й фильтр (акустический Data Cleaning) выполняется позже, в `train_pipeline.py` (`align_clean`). Имена локальных каталогов санитизируются для совместимости с `wav.scp`.

#### `training/build_lm_lexicon.py` (Этап 2)
* **Назначение:** Формирование текстового корпуса LM, словаря произношений до `75 000` слов (с вариантами редукции гласных) и референсной биграммной `lm.arpa`.
* **Входы и выходы:** `--train-kaldi-text` (повтор `--acoustic-text-repeat 5`), `--extra-text`, `--stress-dict`, онлайн-источники (`tatoeba`, `taiga`, отключаемые `--no-download`) → `lexicon_variants.txt`, `lm_corpus.txt`, `lm.arpa`, `lm_summary.json`.
* **Ключевые функции:** `clean_sentence`, `parse_stress_dict`, `iter_tatoeba_sentences`, `iter_ud_taiga_sentences`, `build_lm_and_lexicon`.
* **Принцип работы:** Нормализует и фильтрует фразы (кириллица без цифр/латиницы), взвешивает частоты слов, выбирает топ-`max_vocab` слов, генерирует до `max_variants=2` произношений через `ruasr2.g2p.g2p_variants` с учётом словаря ударений (индекс или маркеры `+`, `'`, `\u0301`), отфильтровывает OOV-предложения и атомарно записывает `lexicon_variants.txt`, `lm_corpus.txt` и `lm.arpa` (`ruasr2.graph.bigram` с `min_bigram_count=2`).
* **Ограничения и инварианты:** Все слова в `lexicon_variants.txt` гарантированно присутствуют в `lm_corpus.txt` (без висячих записей); список `--sources` валидируется явно.

### Блок B2 — GPU-архитектура TDNN-F, MFCC, аугментации и Chain LF-MMI

#### `training/torch_tdnnf.py`
* **Назначение:** GPU-извлечение признаков `MFCC-40`, аугментации аудио и признаков на лету, PyTorch-архитектура `ChainTdnnfNet` (`mono` и `large`) и 1-в-1 экспорт графа и весов в формат `ruasr2`.
* **Входы и выходы:** PCM16 `(N,)` / `(B, N)` → `TorchPoveyMFCC` → `(B, T, 40)` → `ChainTdnnfNet(feats, lengths, return_xent)` → логиты `(B, (T+2)//3, num_pdfs)` [+ `xent_scores`]; экспорт `export_to_ruasr2` → атомарные `model.json` и `weights.npz` (строго без `output_xent`).
* **Ключевые классы и функции:** `PROFILES` (`mono`, `large`), `TdnnfProfile`, `AudioAugmenter`, `apply_spec_augment`, `TorchPoveyMFCC`, `FixedBatchNorm`, `TdnnSpliceLinear`, `TdnnfBlock`, `ChainTdnnfNet`, `export_to_ruasr2`.
* **Принцип работы:**
  * `TorchPoveyMFCC` воспроизводит формулы `ruasr2.runtime.MFCC` в `float32` с отключённым `autocast` (защита от переполнения `fp16`).
  * `AudioAugmenter` применяет 3-way speed perturbation (`0.9x/1.0x/1.1x`), свёртку с RIR (`p=0.35`, с компенсацией задержки пика), шум SNR `10–25 дБ` (`p=0.5`), громкость `-12..+6 дБ`, и `apply_spec_augment` с учётом `lengths` (заполнение средним по валидной части `[:L_b]`).
  * `ChainTdnnfNet` выполняет `edge`-паддинг `(left, right)` по реальным длинам записей (исключая паддинг из масок `FixedBatchNorm`), вычисляет 120-мерный вход `INPUT_DELTA_DESC` + `input_bn`, `tdnn1`, стек TDNN-F блоков (`bypass_scale=0.75`), опциональный `prefinal` (`512->192->512->192`), субсэмплинг `3` и две головы `output_aff` / `output_xent`. Поддерживает послойную калибровку `calibrate_bn` (Chan/Welford в `float64`) и `set_freeze_bn(True)`.
* **Ограничения и инварианты:** PyTorch-классы требуют окружения `.venv-train`, при этом `AudioAugmenter`, `apply_spec_augment` и `PROFILES` работают на CPU/NumPy без PyTorch.

#### `training/torch_lfmmi.py`
* **Назначение:** Векторизованный батчевый `Forward–Backward` по знаменателю `context_loop`/`phone_loop` на GPU + многопоточный расчёт числителей `transcript` через `ThreadPoolExecutor` + Numba `@njit(nogil=True)` и полный критерий `ChainLFMMICriterion`.
* **Входы и выходы:** `scores (B, T, num_pdfs)`, `lengths (B,)`, список графов числителя `num_graphs`, `den_graph` (`ruasr2.objective.Graph`), опционально `xent_scores` → скалярный дифференцируемый лосс и словарь метрик (`lfmmi`, `xent`, `l2`, `total`).
* **Ключевые классы и функции:** `_fb_nogil`, `DenominatorGraphTorch`, `_LFMMIFunction`, `torch_lfmmi_loss`, `ChainLFMMICriterion`.
* **Принцип работы:** В `DenominatorGraphTorch` факторизованные бипартитные переходы `g.factors` предвычисляются в плотную матрицу `(G_s, G_t)` в exp-шкале (`float64` по умолчанию), шаг `Forward–Backward` сводится к `scatter_add_` + `matmul` + `logaddexp` с точным маскированием `lengths` (сброс `beta` в `final` на кадре `lengths[b] - 1`). Для экономии VRAM и исключения свопа WDDM батч сортируется по длине и обрабатывается микро-чанками (`batch_chunk_size=8` по умолчанию) без пред-аллокации полного тензора `emit` (`_forward_backward_chunk`), что математически эквивалентно полному батчу (`max_post_diff < 1e-13`). Числители считаются параллельно в `_fb_nogil`, а `ChainLFMMICriterion` добавляет мягкую кросс-энтропию по постериорам числителя `post_num` (вес `0.1`) и L2-штраф выходов (`5e-5`, `l2_mode="sum"` по умолчанию).
* **Ограничения и инварианты:** Валидирует `1 <= lengths <= T_max`, синхронизирует `dtype` с буферами `self.initial.dtype`, поддерживает 2D и 3D входы, корректно освобождает `ThreadPoolExecutor` (`close()` / context manager).

### Блок B3 — Оркестратор, упаковщик, тюнер и конфиги

#### `training/train_pipeline.py` (Этапы 3, 4, 5а, 5б, 5в)
* **Назначение:** Единый возобновляемый GPU-оркестратор обучения: `mono` → `align_clean` → `tree` → `context_ce` → `calib_bn` → `context_lfmmi`.
* **Входы и выходы:** JSON-конфиг (`--config`), `--stage`, `--resume` → `phones.json`, `mono/mono_final.pt`, `clean_train/{wav.scp,text}`, `clean_report.json`, `triphone_stats.npz`, `tree.json`, `context_ce/context_ce_final.pt`, `context_bn_calib.pt`, `context_final.pt` и логи `metrics.jsonl`.
* **Ключевые функции и структуры:** `RUSSIAN_PHONE_GROUPS` (13 фонетических классов в рамках 43 фонем), `stage_mono`, `stage_align_clean`, `stage_tree`, `stage_context_ce`, `stage_calib_bn`, `stage_context_lfmmi`, `save_checkpoint_atomic`, `_subtract_alignment_stats`.
* **Принцип работы:**
  * `mono` и `context_ce`: обучение CE + `0.1 * xent` с `AdamW`, cosine LR, `anchored_labels`/`viterbi`, атомарными чекпоинтами `checkpoint.pt` (веса, оптимизатор, `global_step`, `rng_state` на CPU, `signature` включая `seed`). По завершении `checkpoint.pt` удаляется, а повторный `--resume` пропускает готовые стадии без сканирования корпуса.
  * `align_clean`: потоковое forced alignment на `O(1)` дополнительной RAM (накапливает `triphone_stats` сразу, хранит только метаданные `(avg_ll, idx, uid, ref, wav_path)`, затем для худших `1,5%` записей вычитает их вклад через `_subtract_alignment_stats` и атомарно записывает `clean_train/` и `triphone_stats.npz`).
  * `tree`: вызывает `ruasr2.context.fit_tree` с `RUSSIAN_PHONE_GROUPS` (`max_pdfs=1500, min_frames=800` для `250h`).
  * `calib_bn`: вычисляет чистые `MFCC` на GPU (сохраняя батчи в CPU RAM) и выполняет послойную калибровку всех BN через `model.calibrate_bn`.
  * `context_lfmmi`: замораживает BN (`set_freeze_bn(True)`), строит `context_loop` + `phone_lm` и обучает 6 эпох с `ChainLFMMICriterion`.
* **Ограничения и инварианты:** Чекпоинты загружаются через `map_location="cpu"`, RNG-тензоры приводятся к CPU `uint8`; при `not resume` старые чекпоинты и метрики стадии очищаются.

#### `training/compile_bundle.py` (Этап 6)
* **Назначение:** Атомарная сборка боевого комплекта `ruasr2` версии 1 из `.pt`-чекпоинта, `tree.json` и LM-каталога Этапа 2.
* **Входы и выходы:** `--checkpoint`, `--tree`, `--lm-dir` (`lm_corpus.txt`, `lexicon_variants.txt`), `--out` → валидированная директория модели (`model.json`, `weights.npz`, `arcs.npy`, `offsets.npy`, `final.npy`, `transition.npz`, `words.txt`, `lexicon.txt`, `lm.arpa`, `tree.json`, `manifest.json`).
* **Принцип работы:** Валидирует параметры декодера и соответствие `tree.json` числу PDF, собирает пакет в staging-каталоге рядом с `--out` (`export_to_ruasr2` без `output_xent` + `compile_word_graph` + `seal` + `validate(full=True)`), затем выполняет атомарный swap каталога через backup (`_atomic_swap_dir`), исключая мусорные файлы от предыдущих версий.

#### `training/tune_decoder.py` (Этап 7)
* **Назначение:** Запись локального микрофонного набора `dev_my_mic` (`record-dev-mic`) и подбор гиперпараметров декодера (`tune`) на `dev_*` каталогах.
* **Входы и выходы:** `--model`, `--dev-dirs`, сетки `--lm-scales`, `--word-costs`, `--beams`, `--silences`, опционально `--lm-dir` / `--lm-text` → JSON-отчёт и обновлённая модель (`model.json` / переупакованный WFST + пересчитанный `manifest.json`).
* **Принцип работы:** Один раз предвычисляет `model.acoustic_scores(pcm)` для всех `dev_*`, затем быстро декодирует по сетке (`_decode_precomputed`). При заданном `--lm-dir` / `--lm-text` переупаковывает граф через `repack_graph` (со сбросом `acoustic-scale="1"`), иначе подбирает эквивалентный `acoustic-scale = 1 / lm_scale`. Для совместимости с Windows явно закрывает `mmap` (`_release_model`) перед удалением временных директорий и перезаписью целевой модели.

#### `training/configs/train_250h.json` и `training/configs/train_60h.json`
* **Назначение:** Готовые воспроизводимые конфигурации для полного (`250h`, `max_pdfs=1500`, `min_frames=800`, `mono=30h`) и ускоренного (`60h`, `max_pdfs=1200`, `min_frames=400`, `mono=15h`) циклов обучения на GPU 16 ГБ VRAM (`context_lfmmi.batch_size=16`).

### Блок C — Улучшения системы живой диктовки (`asr2/web/`)

#### `web/static/index.html`, `web/static/app.js`, `web/static/styles.css`
* **Назначение:** Переключатель «Сырой микрофон (без шумодава и АРУ браузера)» в веб-интерфейсе живой диктовки.
* **Входы и выходы:** Состояние чекбокса `#rawMicToggle` (сохраняется в `localStorage["ruasr2_raw_mic"]`) → аудиоограничения `navigator.mediaDevices.getUserMedia`.
* **Принцип работы:** При включённом чекбоксе в `getUserMedia` передаются `noiseSuppression: false`, `autoGainControl: false`, `echoCancellation: false`, что исключает срезание русских глухих согласных и разгон фонового шума в паузах со стороны WebRTC DSP. Во время `pendingStart`, загрузки и записи чекбокс блокируется; обновлены query-версии ассетов (`styles.css?v=4`, `app.js?v=3`).

#### `web/adapters.py`
* **Назначение:** Опциональный мягкий VAD-гейт простоя с кольцевым `pre-roll 300 мс` (`4 800` сэмплов) в `_Ruasr2Session` и исключение `.venv-train` из сканирования `ModelRegistry`.
* **Входы и выходы:** Переменная среды `ASR_IDLE_VAD=1` (или `idle_vad=True` в `create_session`) и входные чанки PCM16 16 кГц → немодифицированные байты PCM16 в `Stream.accept()`.
* **Ключевые классы и функции:** `_env_flag`, `_IdlePreRollVad`, `_Ruasr2Session`.
* **Принцип работы:** В режиме простоя (`not is_open`) входящие чанки не прогоняются через `Stream`, а копятся в кольцевом буфере `pre-roll` (последние `4 800` сэмплов) с EMA-оценкой фона (`noise_alpha=0.05`). При превышении порога `max(noise_db + 10 дБ, -55 dBFS)` гейт открывается и отдаёт `bytes(preroll) + chunk` без каких-либо модификаций сигнала. Обратно гейт закрывается при завершении фразы (`finals and not partial and stream_frames == 0`) или по hangover-таймауту тишины (`1.0 с`) при пустом `partial` со сбросом `Stream.reset()`; при громком стационарном шуме без речи оценка фона медленно адаптируется вверх, предотвращая зависание гейта.
* **Ограничения и инварианты:** По умолчанию `ASR_IDLE_VAD` выключен (полная обратная совместимость с `tests/test_web.py`); никакого шумоподавления или модификации PCM16 не выполняется; без PyTorch/Kaldi/Vosk.

### Блок D — Автотесты верификации (`asr2/tests/`)

#### `tests/test_pipeline.py`
* **Назначение:** Автоматическая оффлайн-верификация всех компонентов Части I (без интернета и тяжёлого обучения, на синтетических 1–2-секундных WAV).
* **Ключевые тестовые классы:**
  * `TestG2PVariants`: сохранность `g2p_word`, строгие 43 фонемы, ударение (`stress_vowel_idx`), «ё» (включая `трёхколёсный`), аканье, иканье, твёрдые согласные, неизвестное ударение, граничные случаи.
  * `TestBigramAndRepackGraph`: точная нормировка `sum P(b|a) == 1.0` при `min_bigram_count=2`, заголовок `ngram 2=`, валидация `discount=0.0`, `repack_graph` + загрузка в `ruasr2.Model` / `Stream`, и `tune_decoder` с переупаковкой на Windows.
  * `TestCorpusLMAndTreeOffline`: 5 оффлайн-фильтров качества `build_audio_corpus`, FLAC + `manifest.jsonl` + `--resume` + двусторонняя защита от утечки `dev <-> train`, `build_lm_lexicon --no-download` со словарём ударений, `AudioAugmenter` + `apply_spec_augment(lengths=...)`, `_subtract_alignment_stats`, `stage_tree`, паритет `_fb_nogil`.
  * `TestTorchNumericalParity` (`@unittest.skipIf(torch is None, ...)`): численный паритет `TorchPoveyMFCC` vs `ruasr2.runtime.MFCC` (`< 1e-4`), экспорт `ChainTdnnfNet` (`mono` и `large_mini` с `prefinal`, без `output_xent`) → `compile_bundle` → `Model.acoustic_scores()` (`< 1e-4`) + потоковый `Stream`, и паритет значения и градиентов `torch_lfmmi` / `ChainLFMMICriterion` vs `ruasr2.objective.lf_mmi` (`< 1e-5`).
* **Ограничения и инварианты:** PyTorch-тесты автоматически активируются при запуске в `.venv-train` (Этап 0) и чисто пропускаются в боевом CPU `.venv`.
