# Окружение Kaldi

В Windows выполните `wsl --install -d Ubuntu` от администратора. После перезагрузки
проверьте версию 2 командой `wsl -l -v`. Следующие команды выполняются в Ubuntu,
включая нативную установку. Разместите исходники в домашнем каталоге без пробелов.
Нужны Python 3.13 с venv и подключение к сети.

```bash
sudo apt update
sudo apt install build-essential cmake git automake autoconf libtool subversion wget unzip sox gfortran libopenblas-dev liblapacke-dev libboost-all-dev zlib1g-dev libbz2-dev liblzma-dev python-is-python3
python3.13 -m venv .venv
source .venv/bin/activate
pip install .
JOBS=2 bash training/setup.sh cpu
source ~/asr2-tools/env.sh
python -m training doctor
```

Для GPU используйте отдельный каталог и предварительно проверьте `nvidia-smi`
и `nvcc --version`. Нужны драйвер хоста и совместимый CUDA Toolkit в Linux.
В WSL используется драйвер Windows. Выполните `bash training/setup.sh gpu ~/asr2-gpu`,
затем `source ~/asr2-gpu/env.sh` и `cuda-compiled`. Число задач сборки не задаёт
число GPU. Оригинальный профиль 1d предполагает параллельное обучение.

Скрипт фиксирует Kaldi e02e35f, OpenFST 1.8.4 и KenLM 38cf695.
Системные пакеты определяются Ubuntu. Сборка и запуск на Linux пока не проверены.
