#!/usr/bin/env bash
# Static and dynamic checks of the PTX kernels on a box with the CUDA toolkit: ptxas -v, SASS
# instruction presence, compute-sanitizer on every kernel test, Nsight Compute tensor-pipe counts.
# usage: ptx_checks.sh OUT_DIR PTX_DUMP_DIR [CUDA_BIN_DIR]
set -u
OUT=$1
DUMP=$2
CUDA=${3:-/usr/local/cuda-12.2/bin}
export LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64:${LD_LIBRARY_PATH:-}
if [ -x $CUDA/ptxas ]; then
  for f in "$DUMP"/assign_top2_async_d1024.ptx "$DUMP"/assign_top2_deep3k64_d1024.ptx "$DUMP"/assign_top2_deep4_d1024.ptx "$DUMP"/assign_top2_plaink64_d1024.ptx "$DUMP"/assign_top2_async2k64_d1024.ptx "$DUMP"/assign_top2_big2k64_d1024.ptx "$DUMP"/assign_top2_big3k64_d1024.ptx "$DUMP"/assign_top2_big64n_d1024.ptx "$DUMP"/assign_top2_big64n3_d1024.ptx; do
    echo "== $f"
    $CUDA/ptxas -arch=sm_80 -v "$f" -o /tmp/k.cubin 2>&1 | grep -E "Used|spill"
    $CUDA/cuobjdump -sass /tmp/k.cubin | grep -oE "HMMA\.[0-9A-Z.]+|LDSM\.[0-9A-Z.]+|LDGSTS\.[0-9A-Z.]+" | sort | uniq -c
  done
fi
for test in ptx_stats ptx_assign ptx_kernels; do
  T=$(ls $OUT/tests/$test-*)
  for tool in memcheck racecheck synccheck initcheck; do
    echo "== $test $tool"; timeout 3000 $CUDA/compute-sanitizer --tool $tool --error-exitcode 9 $T --test-threads=1 2>&1 | grep -E "ERROR SUMMARY|RACECHECK SUMMARY|test result|FAILED|panicked" | head -3
  done
done
T=$(ls $OUT/tests/ptx_train-*)
echo "== ptx_train memcheck"; EMEANS_PTX_LOADS=${EMEANS_PTX_LOADS:-plain} timeout 3000 $CUDA/compute-sanitizer --tool memcheck --error-exitcode 9 $T --test-threads=1 2>&1 | grep -E "ERROR SUMMARY|test result|FAILED|panicked" | head -3
echo FINISHED
