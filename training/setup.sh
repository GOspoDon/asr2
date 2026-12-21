#!/usr/bin/env bash
set -eo pipefail
[[ $(uname -s) == Linux ]] || { echo "Use Linux or WSL2 Ubuntu"; exit 1; }
mode=${1:-cpu}
case "$mode" in
  cpu) cuda=no ;;
  gpu) cuda=yes; nvcc --version; nvidia-smi ;;
  *) exit 2 ;;
esac
for cmd in git cmake make g++ perl python3 automake libtoolize; do command -v "$cmd"; done
prefix=${2:-$HOME/asr2-tools}
mkdir -p "$prefix"
cd "$prefix"
prefix=$PWD
jobs=${JOBS:-2}
checkout() {
  if [[ ! -e $1 ]]; then
    git init "$1"
    git -C "$1" fetch --depth 1 "https://github.com/$2.git" "$3"
    git -C "$1" checkout --detach FETCH_HEAD
  fi
  [[ $(git -C "$1" rev-parse HEAD) == "$3" ]]
}
checkout kaldi kaldi-asr/kaldi e02e35f0254bb033fab73d1df99fc34123e31d56
checkout kenlm kpu/kenlm 38cf695980384b4981b6db552cbd616d79a75855
cmake -S kenlm -B kenlm/build -DCMAKE_BUILD_TYPE=Release
cmake --build kenlm/build --target lmplz -j "$jobs"
(cd kaldi/tools && extras/check_dependencies.sh && make -j "$jobs" OPENFST_VERSION=1.8.4)
cd kaldi/src
./configure --shared --mathlib=OPENBLAS --openblas-root="${OPENBLAS_ROOT:-/usr}" --use-cuda="$cuda"
make -j "$jobs" depend
make -j "$jobs"
cd "$prefix"
cat > env.sh <<EOF
export KALDI_ROOT="$prefix/kaldi"
export PATH="$prefix/kenlm/build/bin:$prefix/kaldi/tools/openfst/bin:\$PATH"
. "$prefix/kaldi/tools/config/common_path.sh"
EOF
. ./env.sh
for cmd in lmplz tree-info fstconvert nnet3-chain-train compute-mfcc-feats; do command -v "$cmd"; done
if [[ $cuda == yes ]]; then cuda-compiled; fi
