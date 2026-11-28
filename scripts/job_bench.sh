#!/usr/bin/env bash
set -u
ROOT=${EMEANS_ROOT:?set EMEANS_ROOT to the shared emeans directory}
B=$ROOT/out/bench_npy_cuda
export LD_LIBRARY_PATH=$(ls -d "$ROOT"/nvrtc/nvidia/*/lib | tr '\n' ':')${LD_LIBRARY_PATH:-}
nvidia-smi --query-gpu=name --format=csv,noheader
run() { echo "== $*"; "$B" "$@" 2>&1 | grep -v epoch_objectives; }
for data in "$ROOT/data_200k_64.npy 500" "$ROOT/data_1m_1024.npy 1000"; do
  set -- $data
  for rep in 1 2 3; do run --data "$1" --k "$2" --epochs 5 --seed 42 --algo emeans; done
  for iters in 5 25; do for rep in 1 2; do run --data "$1" --k "$2" --epochs $iters --seed 42 --algo lloyd; done; done
done
