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
  if (( IVECTOR )); then
    utils/data/perturb_data_dir_speed_3way.sh "$train" data/train_sp
    train=data/train_sp
  fi
  utils/copy_data_dir.sh "$train" data/hi
  for d in "$(basename "$train")" hi; do
    conf=mfcc
    if [ "$d" = hi ]; then conf=hi; fi
    steps/make_mfcc.sh --nj 1 --cmd run.pl --mfcc-config conf/$conf.conf data/$d exp/mfcc_$d mfcc
    steps/compute_cmvn_stats.sh data/$d exp/mfcc_$d mfcc
  done
  if (( IVECTOR )); then
    echo '--cmn-window=600' > conf/online_cmvn.conf
    online=steps/online/nnet2
    if [[ -z "$SOURCE" ]]; then
      "$online/get_pca_transform.sh" --cmd run.pl --splice-opts "--left-context=3 --right-context=3" --max-utts 10000 --subsample 2 data/hi exp/pca
      "$online/train_diag_ubm.sh" --cmd run.pl --nj 1 --num-threads 1 --num-frames 700000 data/hi "$UBM" exp/pca exp/ubm
      "$online/train_ivector_extractor.sh" --cmd run.pl --ivector-dim "$IVECTOR" --nj 1 --num-processes 1 --num-threads 1 data/hi exp/ubm exp/extractor
    else
      mkdir -p exp/extractor
      cp -L "$SOURCE"/exp/extractor/{final.ie,final.mat,final.dubm,global_cmvn.stats,splice_opts,online_cmvn.conf} exp/extractor/
    fi
    utils/data/modify_speaker_info.sh --utts-per-spk-max 2 data/hi data/hi_max2
  fi
  for split in train dev test; do
    [[ -d data/$split ]] || continue
    input=data/hi_max2
    if [[ $split != train ]]; then
      input=data/$split
      steps/make_mfcc.sh --nj 1 --cmd run.pl --mfcc-config conf/hi.conf "$input" exp/mfcc_$split mfcc
      steps/compute_cmvn_stats.sh "$input" exp/mfcc_$split mfcc
    fi
    if (( IVECTOR )); then
      out=exp/ivectors_$split
      "$online/extract_ivectors_online.sh" --cmd run.pl --nj 1 "$input" exp/extractor "$out"
      test -s "$out/ivector_period"
      test "$(feat-to-dim scp:$out/ivector_online.scp -)" = "$IVECTOR"
    fi
  done
  ;;
3)
  if (( IVECTOR )); then train=data/train_sp; fi
  steps/train_mono.sh --nj 1 --cmd run.pl --totgauss 500 "$train" "$lang" exp/mono
  steps/align_si.sh --nj 1 --cmd run.pl "$train" "$lang" exp/mono exp/mono_ali
  steps/train_deltas.sh --cmd run.pl 200 1000 "$train" "$lang" exp/mono_ali exp/tri
  steps/align_si.sh --nj 1 --cmd run.pl "$train" "$lang" exp/tri exp/tri_ali
  steps/train_lda_mllt.sh --cmd run.pl 300 1500 "$train" "$lang" exp/tri_ali exp/lda
  steps/align_si.sh --nj 1 --cmd run.pl "$train" "$lang" exp/lda exp/lda_ali
  steps/train_sat.sh --cmd run.pl 400 2000 "$train" "$lang" exp/lda_ali exp/sat
  ;;
4)
  if (( IVECTOR )); then train=data/train_sp; fi
  sat=exp/sat
  if [ -n "$SOURCE" ]; then
    cmp "$lang/phones.txt" "$SOURCE/data/lang/phones.txt"
    cmp conf/hi.conf "$SOURCE/conf/hi.conf"
    if [[ -s "$SOURCE/exp/sat/final.mdl" ]]; then sat="$SOURCE/exp/sat"; fi
  fi
  steps/align_fmllr.sh --nj 1 --cmd run.pl "$train" "$lang" "$sat" exp/sat_ali
  mkdir -p data/chain
  cp -r data/lang/. data/chain/
  steps/nnet3/chain/gen_topo.py "$(cat "$lang/phones/nonsilence.csl")" "$(cat "$lang/phones/silence.csl")" > data/chain/topo
  steps/align_fmllr_lats.sh --nj 1 --cmd run.pl "$train" data/chain "$sat" exp/lats
  if [ -z "$SOURCE" ]; then
    steps/nnet3/chain/build_tree.sh --cmd run.pl --frame-subsampling-factor 3 \
      --context-opts '--context-width=2 --central-position=1' "$LEAVES" "$train" data/chain exp/sat_ali exp/tree
  else
    mkdir -p exp/tree
    cp "$SOURCE/exp/tree/tree" exp/tree/
    cp "$SOURCE/exp/net/final.mdl" exp/tree/
    cp exp/sat_ali/num_jobs exp/tree/
    cp data/chain/phones.txt exp/tree/
    convert-ali --frame-subsampling-factor=3 exp/sat_ali/final.mdl exp/tree/final.mdl exp/tree/tree 'ark:gunzip -c exp/sat_ali/ali.1.gz|' 'ark:|gzip -c >exp/tree/ali.1.gz'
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
    --trainer.num-chunk-per-minibatch "$BATCH" --cleanup.remove-egs false --cleanup.preserve-model-interval 1 \
    "${opts[@]}" --feat-dir data/hi --tree-dir exp/tree --lat-dir exp/lats --dir exp/net
  ;;
6)
  utils/mkgraph.sh --self-loop-scale 1.0 data/chain exp/net exp/graph
  fstconvert --fst_type=const exp/graph/HCLG.fst exp/graph/static.fst
  for split in dev test; do
    [[ -d data/$split ]] || continue
    opts=()
    if (( IVECTOR )); then opts+=(--online-ivector-dir exp/ivectors_$split); fi
    steps/nnet3/decode.sh --cmd run.pl --nj 1 --acwt 1.0 --skip-scoring true "${opts[@]}" exp/graph data/$split exp/net/decode_$split
    test -s exp/net/decode_$split/lat.1.gz
  done
  ;;
*) exit 2 ;;
esac
