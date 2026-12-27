# 03. Вес языковой модели в декодере ASR2

Исследование на 150 фиксированных записях. Биграмма и триграмма из 10 млн слов проверены с одинаковой сеткой из 19 весов. Основную серию и контроль с более широким лучом следует анализировать отдельно.

[Результаты и графики](RESULTS.md) · [Методика](METHODOLOGY.md) · [Ограничения](LIMITATIONS.md) · [Индекс](../INDEX.md)

| Уровень | Основная серия, beam=10 | Контроль, beam=20 |
|---|---|---|
| Конфигурации | [summary.csv](summary.csv) | [summary.csv](beam20/summary.csv) |
| По корпусам | [by_corpus.csv](by_corpus.csv) | [by_corpus.csv](beam20/by_corpus.csv) |
| По записям | [utterance_metrics.csv](utterance_metrics.csv) | [utterance_metrics.csv](beam20/utterance_metrics.csv) |

Параметры записаны в [config.json](config.json), среда — в [environment.json](environment.json), контрольные суммы и результаты проверок — в [validation.json](validation.json). Ключ uid связывает строки с [обезличенным манифестом](../01_ngram_order/dataset_manifest.csv). В таблицах order равен 2 или 3. Изменения WER даны относительно веса 1 того же порядка и луча. В таблицах контроля дополнительно показано изменение относительно луча 10 при том же весе.

## Повторение и продолжение

Из корня репозитория в окружении с зависимостями requirements.txt и Matplotlib 3.10.1 для графиков. Нужны исходные модели, cache/refs.json и ранее рассчитанные матрицы PDF из [пилота](../01_ngram_order/README.md), локальные cache/size/10000000.ids и обе контрольные точки job-10000000-2.json и job-10000000-3.json из [исследования 02](../02_corpus_size/README.md). Публичные CSV не содержат полных гипотез и не заменяют эти локальные контрольные точки.

```bash
python -m experiments.linguistic_models.test_scale
python -m experiments.linguistic_models.scale_run
python -m experiments.linguistic_models.scale_report
python -m experiments.linguistic_models.scale_plots
```

[Стенд](../../../../experiments/linguistic_models/scale_run.py) создаёт локальные копии массивов G и результаты в experiments/linguistic_models/cache/scale. Повторный запуск scale_run проверяет сигнатуру и пропускает готовые конфигурации, заново выполняя незавершённый проход. Запускать один экземпляр с активными проверками Python. После окончания выполнить [агрегирование](../../../../experiments/linguistic_models/scale_report.py) и [построение графиков](../../../../experiments/linguistic_models/scale_plots.py). Графики требуют только основной таблицы summary.csv. Предыдущие отчёты и исходные модели остаются неизменными.
