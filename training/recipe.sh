#!/usr/bin/env bash
set -eo pipefail
. ./path.sh
train=data/train
lang=data/lang
case "$1" in
1)
  utils/validate_data_dir.sh --no-feats "$train"
  utils/prepare_lang.sh dict '<unk>' data/local/lang "$lang"
  lmplz -o 3 --discount_fallback --memory 256M < lm.txt > lm.arpa
  arpa2fst --disambig-symbol='#0' --read-symbol-table="$lang/words.txt" lm.arpa "$lang/G.fst"
  utils/validate_lang.pl "$lang"
  ;;
2)
  utils/copy_data_dir.sh "$train" data/hi
  for d in train hi; do
    conf=mfcc
    if [ "$d" = hi ]; then conf=hi; fi
    steps/make_mfcc.sh --nj 1 --cmd run.pl --mfcc-config conf/$conf.conf data/$d exp/mfcc_$d mfcc
    steps/compute_cmvn_stats.sh data/$d exp/mfcc_$d mfcc
  done
  ;;
3)
  steps/train_mono.sh --nj 1 --cmd run.pl --totgauss 500 "$train" "$lang" exp/mono
  steps/align_si.sh --nj 1 --cmd run.pl "$train" "$lang" exp/mono exp/mono_ali
  steps/train_deltas.sh --cmd run.pl 200 1000 "$train" "$lang" exp/mono_ali exp/tri
  steps/align_si.sh --nj 1 --cmd run.pl "$train" "$lang" exp/tri exp/tri_ali
  steps/train_lda_mllt.sh --cmd run.pl 300 1500 "$train" "$lang" exp/tri_ali exp/lda
  steps/align_si.sh --nj 1 --cmd run.pl "$train" "$lang" exp/lda exp/lda_ali
  steps/train_sat.sh --cmd run.pl 400 2000 "$train" "$lang" exp/lda_ali exp/sat
  ;;
4)
  sat=exp/sat
  if [ -n "$SOURCE" ]; then
    cmp "$lang/phones.txt" "$SOURCE/data/lang/phones.txt"
    cmp conf/hi.conf "$SOURCE/conf/hi.conf"
    sat="$SOURCE/exp/sat"
  fi
  steps/align_fmllr.sh --nj 1 --cmd run.pl "$train" "$lang" "$sat" exp/sat_ali
  steps/align_fmllr_lats.sh --nj 1 --cmd run.pl "$train" "$lang" "$sat" exp/lats
  mkdir -p data/chain
  cp -r data/lang/. data/chain/
  steps/nnet3/chain/gen_topo.py "$(cat "$lang/phones/nonsilence.csl")" "$(cat "$lang/phones/silence.csl")" > data/chain/topo
  if [ -z "$SOURCE" ]; then
    steps/nnet3/chain/build_tree.sh --cmd run.pl --frame-subsampling-factor 3 \
      --context-opts '--context-width=2 --central-position=1' "$LEAVES" "$train" data/chain exp/sat_ali exp/tree
  else
    cp -r "$SOURCE/exp/tree" exp/
    nnet3-am-copy --raw=true "$SOURCE/exp/net/final.mdl" init.raw
  fi
  ;;
5)
  mkdir -p exp/net/configs
  opts=()
  if [ -z "$SOURCE" ]; then
    steps/nnet3/xconfig_to_configs.py --xconfig-file exp/net/configs/network.xconfig --config-dir exp/net/configs
  else
    opts=(--trainer.input-model init.raw)
    LR=0.0001
    END_LR=0.00001
  fi
  egs="--frames-overlap-per-eg 0 --constrained false"
  if [[ $WIDTH == 90 ]]; then egs="$egs --num-utts-subset 2"; fi
  if (( IVECTOR )); then opts+=(--feat.online-ivector-dir exp/ivectors_train); fi
  steps/nnet3/chain/train.py --cmd run.pl --use-gpu "$GPU" \
    --feat.cmvn-opts '--norm-means=false --norm-vars=false' \
    --chain.xent-regularize 0.1 --egs.chunk-width "$WIDTH" --egs.opts "$egs" \
    --chain.leaky-hmm-coefficient 0.1 --chain.l2-regularize 0.0 --chain.apply-deriv-weights false \
    --chain.lm-opts=--num-extra-lm-states=2000 --trainer.dropout-schedule "$DROPOUT" \
    --trainer.add-option=--optimization.memory-compression-level=2 --trainer.max-param-change 2.0 \
    --trainer.optimization.initial-effective-lrate "$LR" --trainer.optimization.final-effective-lrate "$END_LR" \
    --trainer.num-epochs "$EPOCHS" --trainer.frames-per-iter "$FRAMES" \
    --trainer.optimization.num-jobs-initial "$INITIAL" --trainer.optimization.num-jobs-final "$FINAL" \
    --trainer.num-chunk-per-minibatch "$BATCH" --cleanup.remove-egs false \
    "${opts[@]}" --feat-dir data/hi --tree-dir exp/tree --lat-dir exp/lats --dir exp/net
  ;;
6)
  utils/mkgraph.sh --self-loop-scale 1.0 data/chain exp/net exp/graph
  fstconvert --fst_type=const exp/graph/HCLG.fst exp/graph/static.fst
  ;;
*) exit 2 ;;
esac
