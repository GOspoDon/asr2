# Форматы

Собственный экспорт хранит manifest.json, model.json, weights.npz, transition.npz,
arcs.npy, offsets.npy, final.npy и words.txt. Проверка выполняется при загрузке.
Пакет Chain использует am/final.mdl, conf/mfcc.conf, conf/model.conf,
graph/HCLG.fst и graph/words.txt. Другой вариант содержит HCLr.fst, Gr.fst
и disambig_tid.int. При входе ivector необходимы final.ie, final.dubm, final.mat,
global_cmvn.stats, online_cmvn.conf и splice.conf в ivector/.

Для повторного обучения сохраняйте весь каталог опыта. В модель для распознавания
не копируются данные, дерево, выравнивания и примеры Chain.
