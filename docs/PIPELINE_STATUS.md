# Статус пайплайна обучения и улучшения `ruasr2`

> **Рабочая ветка:** `feat/tdnnf-training-pipeline`
> **Текущий активный этап:** `Блок 0 — завершён (следующий: Блок A)`
> **Режим:** Часть I (реализация кода и тестов без установки CUDA-окружения, скачивания корпусов и запуска реального обучения)

---

## Сводная таблица этапов

### Часть I — Реализация кода и тестов

| Этап | Описание | Статус | Коммит | Тесты | Независимое ревью | Заметки / метрики |
|---|---|---|---|---|---|---|
| **Блок 0** | Ветка `feat/tdnnf-training-pipeline` и стартовая документация (`PIPELINE_STATUS.md`, `PIPELINE_ARCHITECTURE.md`) | `[x] done` | `docs(pipeline): initialize ...` | `27 total (26 passed, 1 skipped)` | `OK (3 замечания исправлены)` | Ветка создана от `main` (`50e0d6e`) |
| **Блок A** | Расширение `g2p_variants` и `bigram(min_bigram_count)` + `repack_graph` в `ruasr2/` | `[ ] pending` | — | — | — | — |
| **Блок B1** | Окружение обучения (`setup_train_env.cmd`, `requirements-train.txt`, `.gitignore`) и сборщики корпусов (`build_audio_corpus.py`, `build_lm_lexicon.py`) | `[ ] pending` | — | — | — | — |
| **Блок B2** | GPU-архитектура (`torch_tdnnf.py`: `TorchPoveyMFCC`, `AudioAugmenter`, `ChainTdnnfNet`, `export_to_ruasr2`) и `torch_lfmmi.py` | `[ ] pending` | — | — | — | — |
| **Блок B3** | Оркестратор (`train_pipeline.py`), упаковщик (`compile_bundle.py`), тюнер (`tune_decoder.py`) и конфиги (`train_250h.json`, `train_60h.json`) | `[ ] pending` | — | — | — | — |
| **Блок C** | Переключатель «Сырой микрофон» в `web/static/` и мягкий `idle pre-roll VAD` (`ASR_IDLE_VAD`) в `web/adapters.py` | `[ ] pending` | — | — | — | — |
| **Блок D** | Автотесты паритета и регрессии (`tests/test_pipeline.py`) и полный прогон `unittest` | `[ ] pending` | — | — | — | — |

### Часть II — Пошаговый запуск обучения (выполняется пользователем отдельно)

| Этап | Описание | Статус | Коммит | Проверка / ревью | Метрики (WER / CER / RTF / loss) | Заметки |
|---|---|---|---|---|---|---|
| **Этап 0** | Установка `.venv-train` + прогон автотестов паритета с CUDA | `[ ] pending` | — | — | — | Запускается вручную (`setup_train_env.cmd`) |
| **Этап 1** | Сборка аудиокорпуса (`250h` / `120h` / `60h`) в FLAC + `SLR28 RIRS_NOISES` | `[ ] pending` | — | — | — | — |
| **Этап 2** | Сборка текстового корпуса, словаря `75k` с вариантами произношения и `lm.arpa` | `[ ] pending` | — | — | — | — |
| **Этап 3** | Монофонное обучение (30 ч) + акустический Data Cleaning (`align_clean`, отсев 1,5% брака) | `[ ] pending` | — | — | — | — |
| **Этап 4** | Построение дерева трифонов `tree.json` (`1400–1600` PDF) | `[ ] pending` | — | — | — | — |
| **Этап 5а** | Контекстная TDNN-F — прогрев CE (2 эпохи) | `[ ] pending` | — | — | — | — |
| **Этап 5б** | Калибровка `BatchNorm` по чистой речи (`calib_bn`) | `[ ] pending` | — | — | — | — |
| **Этап 5в** | Обучение Chain LF-MMI + `0.1 * xent` (6 эпох GPU) | `[ ] pending` | — | — | — | — |
| **Этап 6** | Компиляция WFST и упаковка модели `ruasr2` + `validate(full=True)` | `[ ] pending` | — | — | — | — |
| **Этап 7** | Тюнинг декодера (`lm_scale`, `word_cost`, `beam`, `min_trailing_silence`) на `dev_*` и `dev_my_mic` | `[ ] pending` | — | — | — | — |

---

## Журнал независимых ревью и правок

### Блок 0
* **Проверено:** создание и активность ветки `feat/tdnnf-training-pipeline` от `main`, полнота таблиц в `PIPELINE_STATUS.md`, соответствие 5 базовых ADR и инвариантов в `PIPELINE_ARCHITECTURE.md`.
* **Найдено и исправлено (3 минорных замечания):**
  1. Уточнена запись базовых тестов (`27 total (26 passed, 1 skipped)` вместо `27 passed, 1 skipped`).
  2. Добавлена колонка `Проверка / ревью` в таблицу Части II `PIPELINE_STATUS.md`.
  3. Добавлен явный шаблон описания модуля в раздел 2 `PIPELINE_ARCHITECTURE.md`.
