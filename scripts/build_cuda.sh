#!/usr/bin/env bash
# Builds the CUDA examples and test binaries in a rust:1.98 container into $1 (default out).
set -e
cd "${EMEANS_ROOT:?set EMEANS_ROOT to the shared emeans directory}"
OUT=${1:-out}
docker volume create emeans-target >/dev/null
docker volume create emeans-cargo >/dev/null
mkdir -p "$OUT/tests"
rm -f "$OUT"/tests/* 2>/dev/null || true
docker run --rm -v $PWD/src:/work -v emeans-target:/target -v emeans-cargo:/usr/local/cargo/registry -v $PWD/$OUT:/out \
  -w /work -e CARGO_TARGET_DIR=/target rust:1.98 bash -c '
set -e
cargo build --release --features cuda --examples 2>&1 | tail -3
for e in bench_npy ptx_launch ptx_stats_bench ptx_assign_bench; do [ -f /target/release/examples/$e ] && cp /target/release/examples/$e /out/${e}; done
cp /target/release/examples/bench_npy /out/bench_npy_cuda
cargo test --release --features cuda --no-run 2>&1 | grep -oE "/target/release/deps/[a-z_0-9]+-[0-9a-f]+" | sort -u | while read f; do cp $f /out/tests/; done
ls -la /out /out/tests
echo BUILT
'
