# Акустическое дообучение

```bash
python -m training inspect-model --model runs/base
python -m training finetune --source runs/base --manifest data/new.jsonl --run runs/new --profile compact --epochs 1
python -m training package --run runs/new
```

Проверяйте missing_artifacts, compatibility_errors и inference_error. Статусы готовности
предварительные. Загрузка проверяется отдельно от наличия дерева и артефактов обучения.
Входной набор использует пути exp/net/final.mdl, exp/tree/tree, data/lang/phones.txt,
conf/hi.conf и соответствующий exp/extractor для сети с i-vector.
Нужны совместимые телефоны, выходы, дерево, признаки и параметры адаптации.
Веса извлекаются nnet3-am-copy, затем передаются через trainer.input-model.
Если отсутствует исходная SAT, выполняется GMM на новых данных.
Выравнивания конвертируются в исходное дерево. Уменьшены скорости обучения.

Команда resume продолжает прежний опыт. Fine-tuning создаёт отдельный.
Дистрибутивы Vosk без дерева недостаточны. Восстановление исходного дерева из одного
final.mdl не реализовано. Перенос и фактическое изменение весов пока не проверены.
