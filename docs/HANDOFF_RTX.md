# Инструкция коллеге: скрининг TDNN-F на Windows + RTX

Этот файл можно переслать как есть. Задача: на Windows-машине с NVIDIA GPU обучить сетку моделей и вернуть таблицу WER/CER/RTF.

Репозиторий: [https://github.com/Pochepayka/asr2.git](https://github.com/Pochepayka/asr2.git)

Нужная ветка: `feat/tdnnf-training-pipeline`

Ветка `main` для этого запуска не подходит: в ней нет GPU-пайплайна и пакета скрининга.

## Что уже должно быть на машине

- Windows x64
- NVIDIA GPU с актуальным драйвером
- Python 3.13 или 3.14
- Git
- уже собранный корпус `data\corpus_250h`
- уже собранная LM `data\lm_ru_75k`
- каталог аугментаций `data\corpus_250h\augment_rirs_noises` с `rir_list.txt` и `noise_list.txt`

Корпус и LM в git не входят. Их нужно положить внутрь клона репозитория:

```text
asr2\
  data\
    corpus_250h\
      train\
      dev_all\
      augment_rirs_noises\
    lm_ru_75k\
      lexicon_variants.txt
      lm_corpus.txt
```

Если данные лежат в другом месте, сделайте junction из корня репозитория:

```bat
mkdir data
mklink /J data\corpus_250h D:\path\to\corpus_250h
mklink /J data\lm_ru_75k D:\path\to\lm_ru_75k
```

Проверка перед стартом:

```bat
dir data\corpus_250h\train\wav.scp
dir data\corpus_250h\dev_all\wav.scp
dir data\corpus_250h\augment_rirs_noises\rir_list.txt
dir data\lm_ru_75k\lexicon_variants.txt
dir data\lm_ru_75k\lm_corpus.txt
```

Все пять файлов должны открываться.

## 1. Клонировать нужную ветку

```bat
git clone --branch feat/tdnnf-training-pipeline https://github.com/Pochepayka/asr2.git asr2
cd asr2
git status
git log -1 --oneline
```

В `git status` должна быть ветка `feat/tdnnf-training-pipeline`. Если репозиторий уже склонирован:

```bat
git fetch origin
git checkout feat/tdnnf-training-pipeline
git pull
```

## 2. Поставить окружение обучения

Из корня репозитория:

```bat
setup_train_env.cmd
```

Проверка CUDA:

```bat
.venv-train\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Ожидается `True` и имя видеокарты. Если будет `False`, обучение пойдёт на CPU и для этой задачи не подходит.

По желанию можно прогнать тесты:

```bat
.venv-train\Scripts\python.exe -m unittest discover -s tests
```

## 3. Нарезать маленький корпус

Берёт 5 часов train и около 30 минут dev из `corpus_250h`. Аудио не копируется.

```bat
run_hparam_slice.cmd
```

Должны появиться:

- `data\corpus_hparam_5h\train\wav.scp`
- `data\corpus_hparam_5h\dev\wav.scp`
- `data\corpus_hparam_5h\slice_summary.json`

Нарезка один раз читает длительности всего 250h, это может занять несколько минут.

## 4. Итерация 1: 10 архитектурных моделей

Общий mono/tree считается один раз, затем учатся 10 сетей. Вход всегда 40 коэффициентов + Δ + ΔΔ = 120.

```bat
run_hparam_iter1.cmd
```

Если прогон оборвался, продолжить так:

```bat
run_hparam_iter1.cmd --resume
```

Ориентир на RTX 5080: 3–5 часов.

## 5. Итерация 2: четыре входных вектора

У каждого входа свой mono/tree:

- 13/39
- 26/78
- 40/80
- 40/40

База 40/120 повторно не учится: это модель `iter1_base`.

```bat
run_hparam_iter2.cmd
```

Resume:

```bat
run_hparam_iter2.cmd --resume
```

Ориентир: ещё 1.5–3 часа.

## 6. Оценка

Один и тот же декодер для всех моделей: `lm_scale=1.0`, `word_cost=0.0`, `beam=14`. Под модель ничего не подкручивать.

```bat
run_hparam_eval.cmd
```

Главный результат: `runs\hparam\summary.csv`.

В таблице должно быть 14 строк: 10 моделей итерации 1 и 4 модели итерации 2. Если строк меньше, часть моделей не собралась.

## Всё сразу

Если удобнее запустить цепочку целиком:

```bat
run_hparam_all.cmd
```

После обрыва:

```bat
run_hparam_all.cmd --resume
```

Надёжнее идти по шагам 3–6: так проще понять, на каком этапе остановилось.

## Что прислать обратно

Обязательно:

- `runs\hparam\summary.csv`
- `runs\hparam\summary.json`
- `runs\hparam\report.md`
- `data\corpus_hparam_5h\slice_summary.json`
- логи из `runs\hparam\logs\`

По возможности:

- папки `models\hparam\iter1_*` и `models\hparam\iter2_*`, если нужна ручная проверка диктовки

Если что-то упало, пришлите хвост консоли и соответствующий лог из `runs\hparam\logs\`.

## Что учить не нужно

- Не пересобирать `corpus_250h` и `lm_ru_75k`, если они уже есть.
- Не менять конфиги в `training\configs\hparam\`.
- Не тюнить `lm_scale`, `word_cost` и `beam` под отдельную модель.
- Не запускать ветку `main`.

Подробная сетка параметров лежит в [HPARAM_RTX.md](HPARAM_RTX.md).
