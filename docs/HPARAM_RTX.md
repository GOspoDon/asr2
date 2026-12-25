# Скрининг гиперпараметров TDNN-F на Windows + RTX

Передача коллеге: клонировать [форк](https://github.com/Pochepayka/asr2.git), ветка `feat/tdnnf-training-pipeline`. Пошаговый файл для отправки: [HANDOFF_RTX.md](HANDOFF_RTX.md).

Инструкция для запуска двух итераций на машине, где уже есть:

- `data\corpus_250h`
- `data\lm_ru_75k`
- NVIDIA GPU

Обучение само не стартует, пока не выполнены команды ниже. После подготовки репозитория достаточно нескольких запусков.

## 0. Окружение

Откройте PowerShell или cmd в корне репозитория.

Если `.venv-train` ещё нет:

```bat
setup_train_env.cmd
```

Проверка CUDA:

```bat
.venv-train\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Должно быть `True` и имя видеокарты.

## 1. Нарезка маленького корпуса

Берёт 5 часов train и около 30 минут dev из уже собранного `corpus_250h`. Смесь источников сохраняется пропорционально исходному train/dev. Аудио не копируется: в `wav.scp` пишутся абсолютные пути. Dev берётся из существующих `dev_*` и не пересекается с train ни по ID, ни по тексту.

```bat
run_hparam_slice.cmd
```

Результат: `data\corpus_hparam_5h\train`, `data\corpus_hparam_5h\dev`, `slice_summary.json`.

## 2. Итерация 1: 10 архитектурных моделей

Общий mono/tree считается один раз, затем учатся 10 сетей. Меняются только `rank`, временные сдвиги и число блоков. Вход всегда 40/120.

```bat
run_hparam_iter1.cmd
```

Если прогон оборвался:

```bat
run_hparam_iter1.cmd --resume
```

Модели появятся в `models\hparam\iter1_*`, логи и чекпоинты в `runs\hparam\`. Логи стадий пишутся в `runs\hparam\logs\`.

Ориентир на RTX 5080: 3–5 часов.

## 3. Итерация 2: входной вектор

Четыре дополнительных входа, у каждого свой mono/tree:

- 13/39
- 26/78
- 40/80
- 40/40

База 40/120 повторно не учится: это `iter1_base`.

```bat
run_hparam_iter2.cmd
```

Resume:

```bat
run_hparam_iter2.cmd --resume
```

Ориентир: ещё 1.5–3 часа.

## 4. Оценка

Один и тот же декодер для всех моделей: `lm_scale=1.0`, `word_cost=0.0`, `beam=14`.

```bat
run_hparam_eval.cmd
```

Главный файл результата: `runs\hparam\summary.csv`. Рядом пишутся `summary.json` и короткий `report.md`.

## Всё сразу

```bat
run_hparam_all.cmd
```

После обрыва можно продолжить:

```bat
run_hparam_all.cmd --resume
```

## Что прислать обратно

- `runs\hparam\summary.csv`
- `runs\hparam\summary.json`
- `runs\hparam\report.md`
- логи из `runs\hparam\logs\`
- папки `models\hparam\...`, если нужна ручная проверка диктовки

## Сетка

Итерация 1, база `width=256`, `rank=64`, 10 блоков, текущие large-сдвиги:

| id | фактор | значение |
|---|---|---|
| base | база | 256/64, 10 блоков |
| rank32 / rank48 / rank96 | rank | 32 / 48 / 96 |
| stride_narrow / stride_wide / stride_causal | сдвиги | узкие / широкие / каузальный хвост |
| layers6 / layers8 / layers12 | слои | 6 / 8 / 12 |

Итерация 2, та же архитектура, другой вход: `feat_13_39`, `feat_26_78`, `feat_40_80`, `feat_40_40`.
