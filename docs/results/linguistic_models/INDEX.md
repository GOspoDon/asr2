# Лингвистическое моделирование в ASR2

| № | Исследование | Статус | Материалы |
|---|---|---|---|
| 01 | Влияние порядка G при фиксированной акустике russian | Пилот завершён на резервной выборке из 150 записей | [Обзор](01_ngram_order/README.md) · [Результаты](01_ngram_order/RESULTS.md) · [Сводка](01_ngram_order/summary.csv) · [Ограничения](01_ngram_order/LIMITATIONS.md) |
| 02 | Влияние объёма текста от 100 тыс. до 10 млн слов при фиксированных долях источников | Завершено 19 конфигураций, 2 850 декодирований | [Обзор](02_corpus_size/README.md) · [Результаты и графики](02_corpus_size/RESULTS.md) · [Сводка](02_corpus_size/summary.csv) · [Методика](02_corpus_size/METHODOLOGY.md) |
| 03 | Влияние веса языка на ошибки и поиск для биграммы и триграммы на 10 млн слов | 38 основных конфигураций и 8 контрольных при beam=20 | [Обзор](03_lm_scale/README.md) · [Результаты и графики](03_lm_scale/RESULTS.md) · [Сводка](03_lm_scale/summary.csv) · [Контроль](03_lm_scale/beam20/summary.csv) |
| 04 | Влияние ширины луча и лимита активных токенов | Завершено 48 основных и 15 дополнительных точек, 8 850 уникальных поисков | [Обзор](04_beam_width/README.md) · [Результаты и графики](04_beam_width/RESULTS.md) · [Сводка](04_beam_width/summary.csv) · [Проверка лимитов](04_beam_width/max_active/summary.csv) |
| 05 | Влияние контекстов, словаря и G на G2P proxy PER с custom250h | Завершено 18 конфигураций, 2 700 декодирований | [Обзор](05_lexicon_constraints/README.md) · [Результаты и графики](05_lexicon_constraints/RESULTS.md) · [Сводка](05_lexicon_constraints/summary.csv) · [Методика](05_lexicon_constraints/METHODOLOGY.md) |
| 06 | Фонетические ограничения на russian с деревом Vosk | 18 конфигураций, 2 700 декодирований, 600 совпадений с 04 | [Обзор](06_russian_tree/README.md) · [Результаты и графики](06_russian_tree/RESULTS.md) · [Сводка](06_russian_tree/summary.csv) · [Методика](06_russian_tree/METHODOLOGY.md) |

[Аудит объёма обучающего корпуса и памяти](corpus_audit/README.md) — завершён без обучения и декодирования. Проверены шесть размеров от 100 тыс. до 10 млн слов.

[Исходная проверка технической осуществимости](../../HCLG_FEASIBILITY.md)
