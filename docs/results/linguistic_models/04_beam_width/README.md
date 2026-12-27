# 04. Ширина луча и предел числа токенов

Как меняются точность, завершённость поиска и вычислительные затраты ASR2 при расширении луча? Основная серия сравнивает четыре сочетания порядка G и веса. Дополнительная проверяет, насколько результат триграммы с весом 0,8 зависит от ограничения активных токенов.

[Результаты и графики](RESULTS.md) · [Методика](METHODOLOGY.md) · [Ограничения](LIMITATIONS.md) · [Индекс](../INDEX.md)

| Уровень | Основная серия | Проверка max_active |
|---|---|---|
| Все записи | [summary.csv](summary.csv) | [summary.csv](max_active/summary.csv) |
| По разделам | [by_corpus.csv](by_corpus.csv) | [by_corpus.csv](max_active/by_corpus.csv) |
| По файлам | [utterance_metrics.csv](utterance_metrics.csv) | [utterance_metrics.csv](max_active/utterance_metrics.csv) |

В столбце limit указан заданный предел, в max_active — наблюдаемый максимум. Ключ uid отсылает к [манифесту](../01_ngram_order/dataset_manifest.csv). [config.json](config.json) содержит параметры, [environment.json](environment.json) — сведения о среде, [validation.json](validation.json) — проверки, сопоставление с 03 и выбранные по критериям точки.

## Воспроизведение

Требуются зависимости requirements.txt, Matplotlib 3.10.1 для графиков и локальные артефакты [исследования 03](../03_lm_scale/README.md). Нужны обе модели, cache/refs.json, матрицы PDF эксперимента 01, файл cache/size/10000000.ids, таблицы G и контрольные точки с отпечатками гипотез из cache/scale. Публичные CSV содержат обезличенные метрики. Внутренние имена ресурсов и их сигнатуры проверяются в [коде запуска](../../../../experiments/linguistic_models/beam_run.py).

Из корня репозитория запустить в одном экземпляре с активными проверками Python.

```bash
python -m experiments.linguistic_models.beam_run
python -m experiments.linguistic_models.beam_report
python -m experiments.linguistic_models.beam_plots
```

Первая команда выполняет обе серии, сохраняя локальные результаты в experiments/linguistic_models/cache/beam. Для возобновления повторить её. Неоконченные пакеты до пяти записей пересчитываются, совместимые сохранённые записи не повторяются. [Сводки](../../../../experiments/linguistic_models/beam_report.py) формируются после проверки всех 59 уникальных конфигураций. [Построение графиков](../../../../experiments/linguistic_models/beam_plots.py) использует только два файла summary.csv и доступно без исходных моделей и кэша.
