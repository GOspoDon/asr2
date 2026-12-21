# Журнал проверки ASR2

0–1 DONE. База 6b5b949, PR 1 (03a12fc) использует PyTorch, не объединён.
Сохранены местные изменения ruasr2, scripts/compatibility.py и tests/test_original.py.
Исходный unittest discover -s tests — 32, пропущено 2, ошибок нет.

2–3 IN PROGRESS. Ориентиры Kaldi e02e35f0254bb033fab73d1df99fc34123e31d56
и Vosk API 62eff59f481bed86f32c16f0b5748902fee6a8f6.
Linux-рецепт запускается отдельно от процесса распознавания. WSL отсутствует.

4–10 IN PROGRESS. Состояние унаследованного движка и ограничения см. [сравнение](../COMPATIBILITY.md).
Повторно проверен decoder-test.wav на small-ru-0.22 и ru-0.42, распознавание работает.
Для ru-0.42 без rescoring WER 2/12, RTF 0,890 во втором запуске.
Новый послойный численный паритет и чистая установка NOT RUN.

11–21 TODO. Полный цикл Kaldi BLOCKED без Linux/Kaldi.
