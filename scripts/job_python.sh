#!/usr/bin/env bash
set -u
ROOT=${EMEANS_ROOT:?set EMEANS_ROOT to the shared emeans directory}
cd "$ROOT/src"
nvidia-smi --query-gpu=name --format=csv,noheader
apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq gcc >/dev/null 2>&1
which gcc
pip install -q --target "$ROOT/pylibs" torch faiss-cpu numpy 2>&1 | tail -2
export PYTHONPATH="$ROOT/pylibs"
python3 -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.is_available())"
EMB=${EMEANS_EMBEDDINGS:-$ROOT/../embeddings_f32.npy}
python3 scripts/bench_python.py --data $EMB --k 50 --epochs 5 --seed 42 --spherical
python3 scripts/bench_python.py --data $ROOT/data_200k_64.npy --synthetic 200000:64:500 --k 500
python3 scripts/bench_python.py --data $ROOT/data_1m_1024.npy --synthetic 1000000:1024:1000 --k 1000
