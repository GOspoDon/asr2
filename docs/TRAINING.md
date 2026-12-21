# Экспериментальный рецепт Chain

Запуск из корня проекта в Linux или Ubuntu WSL2. Нужны Python 3.13,
собранный Kaldi с исходниками egs/wsj/s5, OpenFST, KenLM (lmplz в PATH),
bash, perl и стандартные утилиты Kaldi. Для GPU нужна сборка с CUDA.
Пути Linux без пробелов. Не переносите run между Windows и Linux.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install .
export KALDI_ROOT=$HOME/kaldi
python -m training doctor
python -m training train --manifest data/train.jsonl --run runs/base --dry-run
python -m training train --manifest data/train.jsonl --run runs/base --epochs 1 --gpu no
python -m training resume --run runs/base
python -m training package --run runs/base
python -m ruasr2 recognize --model runs/base/model test.wav --partial
```

Каждая строка JSONL имеет вид
`{"audio":"wav/001.flac","speaker":"s1","text":"добрый день","split":"train"}`.
Путь относительно JSONL. Разделы train, dev, test задаются явно, по умолчанию train.
Для проверки данных используйте prepare вместо train с новым каталогом,
затем resume. Отказы в rejected.txt. Длительность 0,25–30 с, русские слова
без цифр. Используйте много дикторов и достаточно реплик для SAT и egs.
Минимальный объём не установлен.

Для изменения текстовой статистики и словаря добавьте к train
`--extra data/domain.txt` (UTF-8, предложение на строку). Это перестройка
триграммы при подготовке нового опыта. Отдельная замена LM не реализована.

```bash
python -m training finetune --source runs/base --manifest data/adapt.jsonl --run runs/adapt
python -m training package --run runs/adapt
```

Требуется исходный опыт этого рецепта с SAT, деревом, выравниваниями
и идентичными телефонами. Извлекается raw-сеть, снижаются скорости обучения.
Розничная модель Vosk недостаточна. Рецепт без i-vector, два слоя TDNN-F
128/32, один job. Это тестовая конфигурация. Выполнение Kaldi не проверено.

Поэтапные журналы N.log. Resume проверяет наличие ключевых артефактов N.done,
повторяет незавершённый этап целиком. Не меняйте входы и скрипты между
запусками. Проверки хешей и восстановления внутри эпохи нет. Выполняйте
resume только для собственных доверенных каталогов, содержащих recipe.sh.
