#!/usr/bin/env bash
# Runs the CUDA tests and benchmarks on one GPU. Needs: the binaries in OUT, the driver, libnvrtc.
set -u
ROOT=${EMEANS_ROOT:?set EMEANS_ROOT to the shared emeans directory}
OUT=$ROOT/out
cd "$ROOT/src"
export EMEANS_FIXTURES=$ROOT/src/fixtures
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ! ldconfig -p | grep -q libnvrtc.so; then
  pip install -q --target "$ROOT/nvrtc" nvidia-cuda-nvrtc-cu12 2>&1 | tail -2
  export LD_LIBRARY_PATH=$(ls -d "$ROOT"/nvrtc/nvidia/*/lib | tr '\n' ':')${LD_LIBRARY_PATH:-}
fi
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
for t in "$OUT"/tests/parity-* "$OUT"/tests/properties-* "$OUT"/tests/schedule-*; do
  [ -x "$t" ] && { echo "== $t"; "$t" --nocapture --test-threads=1; }
done
EMB=${EMEANS_EMBEDDINGS:-$ROOT/../embeddings_f32.npy}
echo "== embeddings k=50 spherical 5 epochs seed 42"
for i in 1 2 3; do "$OUT/bench_npy_cuda" --data "$EMB" --k 50 --epochs 5 --seed 42 --spherical; done
