#!/usr/bin/env bash
# One A100: PTX kernel tests, sanitizers, Nsight Compute tensor-pipe counters, throughput and
# training benchmarks, and warm Python as the baseline. Binaries come from scripts/build_cuda.sh.
set -u
ROOT=${EMEANS_ROOT:?set EMEANS_ROOT to the shared emeans directory}
OUT=$ROOT/${OUT_DIR:-out24}
TOOLS=$ROOT/cuda-tools
SAN=$TOOLS/compute-sanitizer/compute-sanitizer
NCU=$(ls $TOOLS/nsight-compute-2023.2.0/ncu 2>/dev/null || ls $TOOLS/nsight-compute-2023.2.0/target/*/ncu | head -1)
export EMEANS_FIXTURES=$ROOT/src/fixtures
export LD_LIBRARY_PATH=$(ls -d "$ROOT"/nvrtc/nvidia/*/lib | tr '\n' ':')${LD_LIBRARY_PATH:-}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "== tests"
for t in ptx_toolchain ptx_stats ptx_assign ptx_kernels ptx_train; do
  echo "-- $t"; $OUT/tests/$t-* --test-threads=1 --nocapture 2>&1 | grep -E "^test |test result|panicked|ptx |ratio"
done
for v in big2k64 big3k64 big64n big64n3; do
  echo "-- ptx_train with $v"; EMEANS_PTX_LOADS=$v $OUT/tests/ptx_train-* --test-threads=1 --nocapture 2>&1 | grep -E "^test |test result|panicked|ptx |ratio"
done
echo "== sanitizers"
for t in ptx_stats ptx_assign ptx_kernels; do
  for tool in memcheck racecheck synccheck initcheck; do
    echo "-- $t $tool"; timeout 3000 $SAN --tool $tool --error-exitcode 9 $OUT/tests/$t-* --test-threads=1 2>&1 | grep -E "ERROR SUMMARY|RACECHECK SUMMARY|test result|FAILED|panicked" | head -3
  done
done
echo "== launch overhead"; $OUT/ptx_launch 2>&1
echo "== stats bench"; $OUT/ptx_stats_bench 2>&1
echo "== assign bench"; $OUT/ptx_assign_bench 2>&1
echo "== ncu tensor pipe"
$NCU --metrics sm__inst_executed_pipe_tensor_op_hmma.sum,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum -k regex:assign_top2 -c 4 $OUT/ptx_assign_bench 2>&1 | grep -E "assign_top2|sm__inst|sm__pipe|gpu__time|ERR|rror" | head -24
B=$OUT/bench_npy_cuda
EMB=$ROOT/../embeddings_f32.npy
run() { echo "== $*"; "$B" "$@" 2>&1 | grep -vE "epoch_objectives"; }
for variant in plaink64 big2k64 big3k64 big64n big64n3; do
  export EMEANS_PTX_LOADS=$variant
  echo "##### variant $variant"
  for k in 10 50 100 1000; do
    for i in 1 2; do run --data $EMB --k $k --epochs 5 --seed 42 --spherical --algo ptx; done
  done
  for i in 1 2 3; do run --data $ROOT/data_200k_64.npy --k 500 --epochs 5 --seed 42 --algo ptx; done
  for i in 1 2 3; do run --data $ROOT/data_1m_1024.npy --k 1000 --epochs 5 --seed 42 --algo ptx --profile 20; done
done
unset EMEANS_PTX_LOADS
echo "== burn path for comparison"
run --data $EMB --k 50 --epochs 5 --seed 42 --spherical --algo emeans
run --data $ROOT/data_1m_1024.npy --k 1000 --epochs 5 --seed 42 --algo emeans
echo "== python baseline"
apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq gcc >/dev/null 2>&1
unset LD_LIBRARY_PATH
export PYTHONPATH=$ROOT/pylibs
cd $ROOT/src
python3 scripts/bench_python.py --data $EMB --k 50 --epochs 5 --seed 42 --spherical 2>&1 | grep -E "python n=|run="
python3 scripts/bench_python.py --data $ROOT/data_200k_64.npy --k 500 2>&1 | grep -E "python n=|run="
python3 scripts/bench_python.py --data $ROOT/data_1m_1024.npy --k 1000 2>&1 | grep -E "python n=|run="
echo FINISHED
