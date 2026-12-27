# 01. Порядок языковой модели в ASR2

Пилот на 150 русскоязычных записях. Исследуются четыре порядка G при фиксированной акустике russian. Два штатных графа служат контролями.

[Результаты и графики](RESULTS.md) · [Методика](METHODOLOGY.md) · [Реализация](IMPLEMENTATION.md) · [Ограничения](LIMITATIONS.md) · [Журнал](experiment_log.md)

## Данные отчёта

* [Сводка](summary.csv), [по корпусам](by_corpus.csv), [по записям](utterance_metrics.csv), [примеры ошибок](example_errors.csv). Доли в CSV даны от 0 до 1 с возможным превышением 1 для WER и CER. В примерах выбраны максимальные количества ошибок каждого вида внутри каждой пары «модель и корпус». Одна запись может представлять несколько видов ошибок. Тексты и исходные имена исключены.
* [Состав выборки](dataset_manifest.csv), [валидация и контрольные суммы](validation.json), [параметры](config.json), [среда](environment.json). u001…u150 — локальные обезличенные ключи. Для пустых полей см. методику.

## Воспроизведение

Из корня репозитория в окружении с зависимостями requirements.txt и Matplotlib 3.10.1 для графиков. Нужны models/russian, models/vosk-model-small-ru-0.22 и локальный корень данных ASR_DATA_ROOT (по умолчанию соседний каталог ../asr). Структура под ним — experiments/E11/train.txt и sources.json, data/{dev,test,E12/dev,E12/test}/{text,wav.scp}. Пути wav.scp должны разрешаться на машине запуска. Проверяйте хеши, так как произвольная другая разбивка с тем же seed даст другие записи.

```bash
python -m unittest experiments.linguistic_models.test_language tests.test_original.OriginalTests.test_backoff
python -m experiments.linguistic_models.prepare
python -m experiments.linguistic_models.run --smoke
python -m experiments.linguistic_models.run
python -m experiments.linguistic_models.report
python -m experiments.linguistic_models.plots
```

Команды перезаписывают локальные измерения и отчётные таблицы. Для повторного запуска с готовыми оценками пропустите prepare. Параметры run — --beam, --lm-scale, --word-cost и --model (russian, stock, 0, 1, 2, 3). Масштаб и штраф применяются к собственным G. Для нового сравнения задайте одинаковые параметры в предварительном и основном прогонах. Локальный каталог cache исключён из Git. В нём остаются тексты, матрицы и промежуточные измерения. Регенерация отчёта требует их наличия. Рисунки можно обновить только по summary.csv.
