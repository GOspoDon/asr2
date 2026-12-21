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
триграммы при подготовке нового опыта. Отдельная замена описана в [LANGUAGE_MODEL.md](LANGUAGE_MODEL.md).

```bash
python -m training finetune --source runs/base --manifest data/adapt.jsonl --run runs/adapt
python -m training package --run runs/adapt
```

[Дообучение](FINETUNING.md) требует совместимого дерева. Выбор сети описан
в [CONFIGURATION.md](CONFIGURATION.md). Перед запуском настройте [Kaldi](KALDI_SETUP.md).

Этапы 0–6 последовательно создают корпус, язык, признаки и при необходимости
i-vector, SAT, дерево и решётки, сеть, граф. Для остановки после SAT укажите
--stop-stage 3. Команда `python -m training resume --run runs/base --stage 4 --stop-stage 6`
проверит завершённые этапы, продолжит с первого незавершённого и запишет N.log.
Маркер N.done содержит время и SHA-256 основных файлов. Проверяются входные
аудио, манифест, дополнительные тексты, рецепт и параметры. Содержимое каждого
ark и версия бинарников не отслеживаются. Повреждённые или старые опыты с пустыми
маркерами требуют нового каталога. Продолжайте только доверенные опыты.

```bash
python -m training smoke-test --manifest data/train.jsonl --run runs/smoke --wav data/control.wav
python -m training smoke-test --manifest data/train.jsonl --run runs/smoke_iv --wav data/control.wav --ivector
python -m training train --manifest data/train.jsonl --run runs/full --profile compact --gpu yes
```

Smoke-тест проверяет 0.mdl, final.mdl, objective, размерность акустических оценок
и выполнение декодера. Пример полного запуска предназначен для подготовленного
корпуса. На текущей машине проверка остановилась перед запуском этапа 1.

Если присутствуют dev или test, на этапе 6 steps/nnet3/decode.sh получает
признаки раздела и соответствующие online i-vector при их наличии. Проверяется
выход lat.1.gz. Подсчёт WER средствами LibriSpeech отключён. Перед упаковкой
повторно проверяются маркеры и хеши основных артефактов. Этот код не проходил
испытания с установленным Kaldi.
