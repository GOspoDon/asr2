# 02. Объём текстового корпуса и порядок G

Измерения первого прохода ASR2 на общей выборке 150 записей. По шесть объёмов для униграммы, биграммы и триграммы, один общий равномерный контроль. Источники текста смешаны в фиксированных долях по словам.

[Результаты и графики](RESULTS.md) · [Методика](METHODOLOGY.md) · [Ограничения](LIMITATIONS.md) · [Код](../../../../experiments/linguistic_models/) · [Индекс](../INDEX.md)

| Файл | Содержание |
|---|---|
| [summary.csv](summary.csv) | Все 19 конфигураций |
| [by_corpus.csv](by_corpus.csv) | Показатели по трём разделам выборки |
| [utterance_metrics.csv](utterance_metrics.csv) | Обезличенные измерения для каждой записи |
| [training_sets.csv](training_sets.csv) | Точные квоты, число предложений и SHA-256 учебных последовательностей |
| [config.json](config.json) и [environment.json](environment.json) | Параметры и вычислительная среда |
| [validation.json](validation.json) | Контрольные суммы, проверки контроля и независимый пересчёт |
| [Исходный манифест](../01_ngram_order/dataset_manifest.csv) | Связь между uid, разделами, длительностью и SHA-256 аудио и оценок |

## Запуск и продолжение

Из корня репозитория в окружении с зависимостями requirements.txt и Matplotlib 3.10.1 для графиков. Нужны исходные локальные данные [пилота](../01_ngram_order/README.md) и [аудита](../corpus_audit/README.md), включая models/russian, models/vosk-model-small-ru-0.22, индексы текстов, cache/audit.ids, cache/refs.json и 150 файлов NPY. Путь ASR_DATA_ROOT по умолчанию указывает на соседний проект ../asr. Для точного повторения нужны исходные снимки и совпадающие хеши, включая акустические оценки.

```bash
python -m unittest experiments.linguistic_models.test_language tests.test_original.OriginalTests.test_backoff
python -m experiments.linguistic_models.size_run
python -m experiments.linguistic_models.size_report
python -m experiments.linguistic_models.size_check
python -m experiments.linguistic_models.size_plots
```

После прерывания повторить команду size_run без аргументов. Запускать только один экземпляр. Подготовка подвыборок повторится детерминированно. Завершённые конфигурации с подходящей сигнатурой сохраняются в experiments/linguistic_models/cache/size и повторно не измеряются. Результат незаконченной конфигурации не используется. По окончании снова выполнить три последние команды по порядку. Команда size_plots работает и без локальных данных при наличии summary.csv. Не использовать флаг Python -O, отключающий проверки.

Набор команд не перезаписывает результаты пилота или аудита. Каталог cache содержит закрытые локальные материалы, включая обратимые словесные ID. В отчёте публикуются только измерения и агрегаты.
