<h1 align="center">
  <img src="assets/logo.svg" width="120" alt="emeans logo"><br>
  emeans
</h1>

<p align="center"><strong>Mini-batch k-means with revival, on any GPU Burn supports and on hand-written PTX for CUDA.</strong></p>

<p align="center"><img src="https://img.shields.io/badge/license-MIT-0e7490" alt="license: MIT"> <img src="https://img.shields.io/badge/rust-2021-0e7490" alt="rust: 2021"> <img src="https://img.shields.io/badge/backends-flex%20%2F%20wgpu%20%2F%20cuda-0e7490" alt="backends: flex / wgpu / cuda"> <img src="https://img.shields.io/badge/CUDA%20path-PTX,%20no%20nvcc-0e7490" alt="CUDA path: PTX, no nvcc"> <img src="https://img.shields.io/badge/reference-faiss%20e--means-0e7490" alt="reference: faiss e-means"></p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#credit-and-license">Credit</a>
</p>

---

Plain k-means spends most of its epochs finding out which centroids are wasted. e-means updates centroids with a running average per mini-batch and moves unused ones to split busy ones. emeans is a Rust port of the faiss reference, built on the [Burn](https://burn.dev) tensor framework, with a second CUDA path written directly in PTX.

## Highlights

- **One algorithm, three runtimes**: written once against Burn's backend-agnostic `Tensor`; runs on `flex` (pure-Rust CPU), `wgpu` (Metal, Vulkan) or `cuda`.
- **Hand-written PTX on CUDA**: fused bf16 tensor-core assignment (`mma.sync.m16n8k16`, up to 189 TFLOP/s on an A100), nothing n x k written to memory, training steps replayed as CUDA graphs. No nvcc, nvrtc or Python at build or run time.
- **Checked against the reference**: the step schedule equals the Python values; final objectives are within 1% (test limit) of faiss on the fixtures, and within 0.05% on the benchmarks below.
- **Cost-based revival** every 5 steps: unused centroids are moved to split the donors with the longest Oja axis.
- **Spherical and L2**: `assign` returns cosine similarity in spherical mode; typed errors through `EmeansError`.

## Benchmarks

One A100-SXM4-80GB, all rows measured in the same job (`results/a100_large_tile.log`). Training time with the data already on the device, 5 epochs, seed 42; final-centroid objective, lower is better. Python is the faiss e-means reference (Triton) after a warm-up call. emeans PTX uses the default assignment kernel for each k (`Big64N` for k <= 64, `Big2K64` above).

| data | k | emeans PTX | Python e-means, warm | objective PTX / Python |
|---|---|---|---|---|
| 30,393 text embeddings, d = 1024, spherical | 50 | **0.010-0.011 s** | 0.034-0.035 s | 27691.40 / 27676.75 |
| 200,000 x 64 Gaussian blobs, L2 | 500 | **0.015-0.016 s** | 0.028-0.029 s | 12761730 / 12762749.20 |
| 1,000,000 x 1024 Gaussian blobs, L2 | 1000 | **0.142-0.143 s** | 0.156-0.167 s | 1023226240 / 1023135833.77 |

The text embeddings are 1024-dimensional, L2-normalised vectors of a mixed sample of web pages, PDF documents and source code. The PTX path is about 3.2x faster than warm Python on the embeddings, 1.8x on 200k x 64 and 1.1x at 1M x 1024, with final objectives within 0.05%. The Burn path took 4.585 s at 1M in the same job. Not included: kernel load and upload (0.1 s on the embeddings, about 3 s at 1M) and Python's first call (19.0 s and 4.1 s, Triton compilation). Details and the RTX 4090 numbers are in [Results](#results).

## Install

```toml
[dependencies]
emeans-gpu = { version = "0.1", features = ["cuda"] }   # default feature: flex (CPU); also wgpu, fusion
```

## Usage

```rust
use emeans_gpu::{tensor_from_slice, Emeans};
use burn_tensor::Device;

let device = Device::cuda(0);                       // or Device::wgpu(..), Device::flex()
let x = tensor_from_slice(&host_rows, 1024, &device)?;   // one host-to-device copy
let trained = Emeans::new(1024, 1000).nepochs(5.0).seed(42).spherical(true).train(x.clone())?;
let (similarity, labels) = trained.assign(x)?;      // nearest *final* centroid
```

On CUDA, `Emeans::train_ptx(&[f32])` runs the PTX path on a host buffer and returns `PtxTrained`.

`Emeans::new(d, k)` carries the reference defaults (5 epochs, `batch_law` auto, cost-based revival, `alpha0` from the step law); the builder methods are `nepochs`, `batch_law`, `batch_size`, `alpha0`, `unused_threshold`, `max_points_per_centroid`, `seed`, `spherical`, `block_bytes`, `check_finite`, `precision`.

`train` returns `Trained { centroids (k x d), labels, objectives (per epoch), n_splits, recipe }`. `labels` are the last-pass labels, assigned while the centroids still moved, so they are not always the nearest final centroid; `Trained::assign` / `Trained::objective` evaluate the final centroids. In spherical mode `assign` returns cosine similarity, `objective` returns the sum of 2 - 2 cos.

Errors (`EmeansError`, `thiserror`): `TooManyClusters`, `DimensionMismatch`, `RaggedBuffer`, `InvalidParameter`, `BlockTooSmall`, `NonFinite` (behind `check_finite`), `Device`.

## Build and test

```
cargo test                               # flex CPU
cargo test --features wgpu               # Metal / Vulkan
cargo test --features cuda               # needs an NVIDIA driver and libnvrtc at run time
cargo clippy --all-targets --all-features -- -D warnings
cargo bench --bench emeans
cargo run --release --features cuda --example bench_npy -- --data x.npy --k 50 --epochs 5 --seed 42 --spherical
```

`cargo build --features cuda` needs no CUDA toolkit and no C compiler. The binary loads `libcuda` (driver) and `libnvrtc` at run time.

Fixtures (`fixtures/`, 2.5 MB) come from `uv run fixtures/make_fixtures.py`, which trains the Python reference (clone faiss at `b14b3d6` into `reference/`, gitignored). `scripts/` holds the GPU job scripts used for the A100 numbers.

## What is ported

- Minibatch EMA update with per-cluster mass: `N <- (1-a) N + a n`, `c <- c + (a n / N)(mean - c)`, mass initialised to 2^-16.
- Batch law (`auto` / `throughput` / `quality`), step law, power-of-two rounding, fractional epochs, cosine step decay to 0.1 alpha0, epoch seeds. The schedule is checked for equality against Python fixtures.
- Random initialisation from the data, `max_points_per_centroid` subsampling.
- Revival every 5 steps: cost-based (default, `unused_threshold = None`: centroids with zero or low removal cost are moved to split the donors with the longest Oja axis, `c -/+ s u`, `s = sqrt(2 |U| / (pi N))`) and mass-based (`Some(t)`, donors sampled by Gumbel top-k); `Some(0.0)` disables revival.
- Finalisation: each centroid ends on the exact mean of its rows in the last pass; spherical centroids are projected to unit norm.
- Spherical and squared-L2 modes, seeded determinism.

## Design

- Rows stay on the device for the whole run (`x` is uploaded once). Centroids, masses, removal statistics, closing sums and the objective are device tensors. Per step the host sends only the epoch permutation (once per epoch) and, every 5 steps, reads back three k-length vectors for the revival choice (`removal cost`, `mass`, `|U|`); pair selection is a few k-sized sorts on the host in f64.
- Assignment is `rows.matmul(-2 C^T) (+ |c|^2)` then `min_dim_with_indices` over k, in row blocks sized from `block_bytes` (the n x k temporaries of one block, default 512 MiB), so no full n x k matrix exists.
- Per-cluster sums, counts and the removal statistics are one-hot matmuls (`onehot^T @ rows`), which beat atomic scatter-add on CUDA and are free of float atomics; labels are captured with `select_assign`.
- `precision(Bf16 | F16)` stores the rows and runs the assignment matmul in that dtype; centroids, statistics and objective stay f32.

## Differences from the reference

- Burn 0.22.1 removed the `Backend` type parameter: `Tensor<D, K>` is backend-agnostic and the `Device` picks the runtime. The API is therefore `Emeans::train(&self, x: Tensor<2>)`, not `train::<B>`. The CPU reference is Burn's `flex` backend (the `ndarray` backend is deprecated in 0.22).
- `closing_handover` (the `twin_route` closing-pass reassignment of rows held by revived centroids) is not ported. Without it the reference drops the closing sums of a centroid pair when a revival splits them in the last pass (`closing_handover=False` in Python), and so does this crate. The Python fixtures are generated with `closing_handover=False`.
- Random numbers differ (host PCG instead of torch generators), so centroids do not match the reference bit for bit; objectives do to within a fraction of a percent.
- Cost-based revival computes `|U|` and the donor gain in f32 on the device (the reference uses f64 for the norm).
- No device out-of-memory error is surfaced: Burn 0.22 panics inside the runtime on allocation failure. `BlockTooSmall` reports a `block_bytes` budget that cannot hold one row.
- Same seed gives the same result on a given device; the same-seed test passes on flex, wgpu (M3 Pro) and CUDA (A100, RTX 4090). Across devices only the objectives agree to float rounding.

## Results

All numbers are as printed by the commands in `scripts/`; raw logs are in `results/`. Timings are wall time of `train` (device synchronized), with the data already on the device. "cold" is the first call in a process (kernel JIT and, where relevant, autotune); "warm" is the next call in the same process. Objectives are sums of squared distances (L2) or sum of 2 - 2 cos (spherical).

### Parity with the Python reference

Schedule (`cargo test --test schedule`): batch size, alpha0, epoch rows, steps per epoch, all 8 per-step alphas (< 1e-12) and epoch seeds are identical to the Python values for 8 (n, d, k, epochs, law) configurations.

Final-centroid objective on 8000 seeded points, 5 epochs, seed 42 (`tests/parity.rs`; test limit is 1%):

| fixture | Python | Rust flex / wgpu (M3 Pro) | Rust CUDA (A100) |
|---|---|---|---|
| spherical, d=32, k=40 | 900.37 | 899.98 (ratio 0.99958) | 900.80 (1.00048) |
| L2, d=32, k=40 | 246982.86 | 246863.61 (0.99952) | 246780.16 (0.99918) |
| L2, d=8, k=50 | 54912.82 | 54830.05 (0.99849) | 54869.71 (0.99921) |

Text embeddings (30,393 x 1024, L2-normalised vectors of a mixed sample of web pages, PDF documents and source code), k=50, spherical, 5 epochs, seed 42, on one A100 (Python: torch 2.15.0, Triton 3.9.0, e-means `b14b3d6`, default settings including the closing handover):

| run | moving-pass objective (last epoch) | final-centroid objective | train time |
|---|---|---|---|
| Python e-means, A100, Triton | 27842.57 | 27676.75 | 13.479 s cold, 0.037 s / 0.035 s warm |
| Rust, A100, f32 | 27864.81 | 27716.05 | 1.809 s cold, 0.779 s / 0.774 s warm |
| Rust, A100, bf16 | 27786.84 | 27648.23 | 1.311 s cold, 0.988 s warm |
| Rust, M3 Pro, wgpu, f32 | 27881.45 | 27705.03 | 1.217 s cold, 0.592 s / 0.602 s warm |
| Lloyd, A100, 25 iterations | - | 27667.30 | 0.553 s |

Against the Python final objective the Rust final objective is +0.14% (f32, A100) and +0.10% (wgpu, M3 Pro). The Rust version is slower than warm Python by a factor of about 20 on this size; it is faster than Python's cold start, which includes Triton compilation.

### Benchmarks on one A100 (`scripts/job_final.sh`)

Synthetic Gaussian blobs (`fixtures/make_fixtures.py` generator, 500 and 1000 centres, noise 1, centre scale 3), seed 42, 5 epochs. Lloyd is the plain k-means on the same Burn backend with random initialisation (`emeans_gpu::lloyd`), 5 and 25 iterations. Python is e-means on the same A100 (`scripts/bench_python.py`).

n=200,000, d=64, k=500, L2:

| method | time | objective |
|---|---|---|
| Rust e-means f32 | 2.068 s cold, 1.029 s / 1.051 s warm | 12761661.00 |
| Rust e-means bf16 | 1.489 s | 12762128.00 |
| Rust e-means, revival off | 0.612 s | 27133208.00 |
| Rust Lloyd, 5 iterations | 0.595 s / 0.542 s | 27236857.00 |
| Rust Lloyd, 25 iterations | 1.690 s / 1.692 s | 27233422.50 |
| Python e-means (Triton) | 5.693 s cold, 0.030 s / 0.028 s warm | 12762749.20 (moving 12817705.29) |

n=1,000,000, d=1024, k=1000, L2:

| method | time | objective |
|---|---|---|
| Rust e-means f32 | 4.515 s cold, 4.093 s / 4.093 s warm | 1023220352.00 |
| Rust e-means bf16 | 4.280 s | 1023221120.00 |
| Rust e-means, revival off | 2.193 s | 3294351872.00 |
| Rust Lloyd, 5 iterations | 2.856 s / 2.870 s | 3329005992.00 |
| Rust Lloyd, 25 iterations | 13.373 s / 13.418 s | 3328997184.00 |
| Python e-means (Triton, bf16 assignment) | 3.871 s cold, 0.177 s / 0.156 s warm | 1023135833.77 (moving 1025202860.12) |

Reading these honestly:

- Quality matches the reference: Rust e-means ends within 0.01% (1M) and 0.01% (200k) of the Python final objective. Random-init Lloyd stays far above both on this data (3.33e9 against 1.02e9 at 1M), so the Lloyd rows measure speed, not equal quality.
- Speed does not match the reference. Warm Python on the A100 is 26x (1M) and 35x (200k) faster than this crate: it runs a bf16 tensor-core assignment, fused Triton kernels for the statistics and CUDA graphs, none of which the tensor path has. Cold, the Rust crate beats Python on the small sizes and is 17% slower at 1M. No speedup over Python is claimed.
- On the same Burn backend, e-means costs 1.4x a Lloyd iteration per epoch at 1M (4.093 s for 5 epochs against 2.86 s for 5 Lloyd iterations) because of the revival statistics (revival off: 2.193 s, faster than 5 Lloyd iterations).
- bf16 does not help (4.280 s against 4.093 s at 1M): only the assignment matmul runs in bf16; the sums, the one-hot matmul and the removal statistics stay f32 and dominate.
- Criterion (`cargo bench`, n=20,000, d=64, k=100, 5 epochs / 5 iterations): flex CPU e-means 101.05 ms against Lloyd 35.923 ms; wgpu on the M3 Pro e-means 244.54 ms against Lloyd 59.731 ms.

### Profile and the fused kernel

A fused "block matmul + argmin" CubeCL kernel was not written. Profiling (RTX 4090, n=300,000, d=1024, k=1000, 5 epochs, device synced between phases; total 4.8 s) split the time as: row gather 0.21 s, matmul + argmin 0.63 s, per-cluster sums by atomic scatter 1.14 s, removal statistics 1.18 s. The n x k block traffic is not what dominates. Replacing the atomic scatter by a one-hot matmul (committed) cut 3.75 s to 2.80 s. What a kernel should target next is the per-cluster accumulation and the removal statistics (a sorted segmented sum, or the Triton-style fused update), not the argmin. Burn's `fusion` feature (the crate exposes it as the `fusion` cargo feature) builds and runs, but is slower here: RTX 4090 text embeddings 1.49-1.94 s against 0.96-1.02 s, 300k x 1024 2.24-2.46 s against 1.71-1.81 s, M3 wgpu warm 0.65 s against 0.60 s with a 3.3 s cold start. (An earlier note in this README said fusion could not be enabled because `burn-remote 0.22.1` was missing from crates.io; that was wrong, it was a stale local index cache.) The default Burn features (autotune + fusion in `burn-cubecl`) were also slower (RTX 4090 text embeddings: 3.0 s against 1.18 s; wgpu on M3: 0.8 s against 0.6 s, with 16-23 s cold), so the crate builds `burn-tensor` with `default-features = false`.

## CUDA fast path in PTX (`train_ptx`)

With `--features cuda` the crate also contains a second, Burn-free CUDA path: PTX text generated by Rust (`src/cuda/*_ptx.rs`), JIT-loaded through the driver API with `cudarc` (no nvcc, no nvrtc, no Python at build or run time), data resident on the device, steps replayed as CUDA graphs. `Emeans::train_ptx(&[f32]) -> PtxTrained`; the Burn path above stays the reference and the path for CPU and Metal.

- **Kernels:** fused bf16 assignment (`ldmatrix.x4`, `mma.sync.m16n8k16`, f32 accumulation, per-row running top-2 in registers, nothing n x k written); per-cluster sums/counts/removal statistics by one block per cluster (ballot compaction in index order, registers, no float atomics, bitwise deterministic); centroid preparation, objective, EMA update with removal statistics, split application, closing means and step bookkeeping.
- **Graph capture:** windows of 5 steps are captured once and replayed with device-side step counters and a rate table. Not captured: the revival decision (one host readback of mass, axis norm and cost per window, then `apply_splits` on the device), tail batches of partial size, the per-epoch permutation upload and objective readback.
- **Limits:** d <= 2048; assignment always bf16 with f32 accumulation (statistics, centroids and objective are f32/f64); needs sm_80 or newer.
- **Checks:** every kernel has a host f64 reference test on ragged shapes with NaN-poisoned outputs (`tests/ptx_stats.rs`, `ptx_assign.rs`, `ptx_kernels.rs`), the assign variants are bitwise equal to the plain-load kernel, `ptx_train.rs` checks parity with the Python fixtures (final-objective ratios 0.99968 / 0.99931 / 0.99924), PTX against the Burn path at d = 300, 1000, 1024, and bitwise determinism. The per-kernel tests found a real bug that the d <= 32 fixtures could not see: column predicates shared registers with scalar flags, corrupting any d > 256. `compute-sanitizer` memcheck, racecheck, synccheck and initcheck report 0 errors on the stats, assign (all variants) and kernel tests; memcheck and synccheck report 0 errors on the whole training test binary. `initcheck` on the training test binary reports 2,656,264 errors, none in the PTX-only training tests (`ptx_same_seed`, `ptx_variants`, `ptx_properties`, `ptx_final_objective`: 0 errors); they appear in the wide-dimension test that also trains with the Burn/CubeCL path, which I did not isolate further. Racecheck on the training binary was not completed. Raw logs: `results/rtx4090_ptx_*.log`.
- **ptxas:** 72-86 registers, 0 spills for every assign variant; SASS contains `HMMA.16816.F32.BF16` (16 or 32), `LDSM.16.M88.4` (10 or 20) and, for the pipelined variants, `LDGSTS.E.BYPASS.128`. Nsight Compute counters are refused with `ERR_NVGPUCTRPERM` both on the RTX 4090 box and inside the cluster container on the A100 (as root), so there is no tensor-pipe instruction count. The evidence that the tensor cores run is the HMMA instructions in the SASS and a measured 93-105 TFLOP/s of useful bf16 work, several times the 19.5 TFLOP/s fp32 CUDA-core peak of an A100.

### RTX 4090 numbers

Assignment kernel, 65,536 rows, d = 1024, `scripts/../examples/ptx_assign_bench.rs`, time per launch (plain launches, f32 accumulate). Roofline: about 1,008 GB/s HBM and about 165 TFLOP/s dense bf16 on the 4090. "GB/s" is the bf16 `x` read once.

| k | variant | ms | useful TFLOP/s | GB/s of x |
|---|---|---|---|---|
| 10 | PlainK64 | 0.134 | 10.0 | 1002 |
| 10 | Async2K64 | 0.132 | 10.2 | 1017 |
| 10 | Deep3K64 | 0.137 | 9.8 | 980 |
| 10 | Async / Deep4 / Plain (K32) | 0.238 / 0.237 / 0.268 | 5.6 / 5.7 / 5.0 | 564 / 566 / 500 |
| 50 | PlainK64 | 0.135 | 49.6 | 992 |
| 50 | Async2K64 | 0.133 | 50.5 | 1010 |
| 50 | Deep3K64 | 0.137 | 48.8 | 976 |
| 100 | PlainK64 | 0.216 | 62.1 | 621 |
| 100 | Async2K64 | 0.210 | 63.9 | 639 |
| 100 | Deep3K64 | 0.217 | 61.8 | 618 |
| 1000 | PlainK64 | 1.280 | 104.9 | |
| 1000 | Async2K64 | 1.358 | 98.8 | |
| 1000 | Deep3K64 | 1.371 | 97.9 | |
| 1000 | Deep4 / Async / Plain (K32) | 1.672 / 1.702 / 3.702 | 80.3 / 78.8 / 36.3 | |
| 10000 | PlainK64 | 12.751 | 105.3 | |
| 10000 | Async2K64 | 12.956 | 103.6 | |
| 10000 | Deep3K64 | 13.077 | 102.6 | |
| 10000 | Deep4 / Async / Plain (K32) | 15.703 / 15.599 / 36.775 | 85.5 / 86.0 / 36.5 | |

Variant resources (ptxas, d = 1024) and resident blocks per SM (128-thread blocks, from registers and shared memory):

| variant | stages x K chunk | registers | shared bytes | blocks/SM 4090 | blocks/SM A100 |
|---|---|---|---|---|---|
| Plain | 1 x 32 | 78 | 10,240 | 6 | 6 |
| Async | 2 x 32 | 72 | 20,480 | 4 | 7 |
| Deep4 | 4 x 32 | 72 | 40,960 | 2 | 4 |
| PlainK64 | 1 x 64 | 86 | 18,432 | 5 | 5 |
| Async2K64 | 2 x 64 | 72 | 36,864 | 2 | 4 |
| Deep3K64 | 3 x 64 | 72 | 55,296 | 1 | 2 |

Why the deeper cp.async pipelines do not win on the 4090: shared memory per block grows with stages x K chunk, so the number of resident blocks per SM drops from 5 (PlainK64) to 1 (Deep3K64) and the SM loses the latency hiding it got from many small blocks; K chunk 64 halves the barriers per k step, which is why every K64 variant beats every K32 variant. I tried one fix (a two-stage K64 pipeline, `Async2K64`): it is 1.5-3% faster at k <= 100 and 1.6-6% slower at k >= 1000 than `PlainK64`. I did not test `.ca` instead of `.cg`, a swizzled layout instead of padding, or other `wait_group` placements. At k = 10 and 50 the K64 kernels already read `x` at 976-1,017 GB/s, the 4090's bandwidth roofline, so I did not build a narrower centroid tile or a shared-memory-resident centroid variant. The default is `PlainK64` (`EMEANS_PTX_LOADS` overrides it for measurements); the A100 table decides whether that stays.

`train_ptx` end to end on the 4090 (`setup_s` is kernel JIT plus upload, `train_s` the training from the first step to the downloaded result; 5 epochs, seed 42):

| data | k | train_s | final objective | Burn path (4090 / A100) | Python warm (A100) |
|---|---|---|---|---|---|
| text embeddings 30,393 x 1024, spherical | 10 | 0.019-0.020 | 31159.56 | | |
| text embeddings | 50 | 0.009 | 27691.40 (moving obj. not printed) | 1.003 s / 0.774 s | 0.035 s, final 27676.75 |
| text embeddings | 100 | 0.007-0.009 | 26244.47 | | |
| text embeddings | 1000 | 0.022-0.029 | 21097.57-21099.80 | | |
| 200k x 64, L2 | 500 | 0.011-0.013 | 12761731 | / 1.029 s | 0.028 s, final 12762749 |
| 1M x 1024, L2 | 1000 | 0.179-0.205 | 1023226240 | / 4.093 s | 0.156 s, final 1023135833.77 |

These PTX numbers are RTX 4090 and the Python and Burn-on-A100 numbers are A100, so that table is not a like-for-like comparison; the A100 table below is.

### A100 numbers (`scripts/job_ptx.sh`, one A100-SXM4-80GB, driver 580.178.04)

The A100 job also reran the tests (all pass: `ptx_stats` 1, `ptx_assign` 3, `ptx_kernels` 6, `ptx_train` 5), the sanitizers (memcheck, racecheck, synccheck, initcheck: 0 errors on `ptx_stats`, `ptx_assign` and `ptx_kernels`) and warm Python in the same job. Raw log: `results/a100_ptx.log`.

Launch overhead: 2.90 us per plain launch, 1.51 us per kernel node in a replayed CUDA graph, 7.24 us per tiny Burn op. Statistics kernel (65,536 rows, d = 1024): k = 1000 0.495 ms (0.582 ms with removal statistics) against 8.622 ms (16.305 ms) for the Burn one-hot path; k = 10,000 2.240 ms (2.677 ms) at 65,536 rows and 8.968 ms (13.228 ms) at 262,144 rows.

Assignment kernel, 65,536 rows, d = 1024, ms (useful TFLOP/s; GB/s of x for k <= 100). A100 roofline: about 1,555 GB/s HBM, 312 TFLOP/s dense bf16.

| variant | k=10 | k=50 | k=100 | k=1000 | k=10000 |
|---|---|---|---|---|---|
| PlainK64 | 0.109 (12.3; 1230) | 0.109 (61.6; 1232) | 0.207 (64.8; 648) | 1.435 (93.5) | 14.410 (93.1) |
| Async2K64 | 0.134 (10.0; 1004) | 0.135 (49.5; 991) | 0.254 (52.8; 528) | 1.545 (86.9) | 15.491 (86.6) |
| Deep3K64 | 0.138 (9.7; 971) | 0.138 (48.7; 974) | 0.254 (52.7; 527) | 1.597 (84.0) | 15.044 (89.2) |
| Async (2 x 32) | 0.163 (8.2; 821) | 0.164 (40.9; 817) | 0.317 (42.4; 424) | 2.024 (66.3) | 21.808 (61.5) |
| Deep4 (4 x 32) | 0.167 (8.1; 806) | 0.167 (40.1; 802) | 0.325 (41.3; 413) | 2.083 (64.4) | 21.820 (61.5) |
| Plain (1 x 32) | 0.172 (7.8; 780) | 0.172 (38.9; 778) | 0.334 (40.2; 402) | 2.463 (54.5) | 22.824 (58.8) |

`PlainK64` is the fastest variant at every k on the A100 as well (it reads `x` at 1,230 GB/s at k = 10 and 50, about 79% of the HBM roofline; at k = 1000 and 10,000 it reaches 93 TFLOP/s, 30% of the tensor-core peak), so it was the default before the large-tile variants below. The deeper `cp.async` pipelines lose here too, although the A100 fits more resident blocks (table above): at K chunk 64 the extra shared memory per block costs more than the overlap gains. Small k is already at 79% of the bandwidth roofline with the 64-centroid tile, so I built no narrower-tile variant; the remaining gap at k = 100 to 10,000 is the kernel's own mma schedule (128 threads, 64 x 64 tile), which I did not tune.

`train_ptx` end to end on the A100 (`train_s`, 5 epochs, seed 42; two or three runs each; every PTX variant reached the same objective except where noted), against warm Python on the same A100 in the same job:

| data | k | PlainK64 `train_s` | other variants `train_s` | final objective | Python warm (cold) | Burn path |
|---|---|---|---|---|---|---|
| text embeddings 30,393 x 1024, spherical | 10 | 0.035 | 0.029-0.036 | 31159.56 | | |
| text embeddings | 50 | 0.015 | 0.014-0.016 | 27691.40 | 0.034-0.036 s (17.473 s), final 27676.75 | 0.872 s, 27716.05 |
| text embeddings | 100 | 0.013 | 0.012-0.014 | 26244.47 | | |
| text embeddings | 1000 | 0.036-0.037 | 0.032-0.048 | 21097.57 | | |
| 200k x 64, L2 | 500 | 0.018 | 0.018-0.019 | 12761730 | 0.028-0.029 s (5.508 s), final 12762749.20 | 1.029 s, 12761661 |
| 1M x 1024, L2 | 1000 | 0.208-0.210 | 0.214-0.219 | 1023226240 | 0.156-0.171 s (4.039 s), final 1023135833.77 | 4.599 s, 1023220352 |

So on the A100 the PTX path is faster than warm Python on the text embeddings (k = 50: 0.015 s against 0.034-0.036 s, about 2.4x) and on 200k x 64 (0.018 s against 0.028-0.029 s, about 1.6x), and slower on 1M x 1024 (0.208-0.210 s against 0.156-0.171 s, about 1.3x slower). Against its own Burn path it is 22x faster at 1M. Its final objectives are within 0.01% of Python's at 200k and 1M and 0.05% above Python's final objective on the text embeddings at k = 50. `setup_s` (kernel JIT, plus the upload and bf16 conversion) is 0.10-0.11 s on the text embeddings and 2.8-3.1 s at 1M; Python's cold figure includes Triton compilation. At 1M the time is the assignment (about 1.4 ms per batch of 65,536 rows, 80 steps) plus the statistics kernel (0.58 ms per batch) and the rest of the step; the large-tile section below closes that gap.

### Large-tile assignment and the 1M step

New variants in `src/cuda/assign_big.rs`: 32 x 64 warp tiles (`wm` x `wn` mma tiles per warp), XOR-swizzled shared memory instead of padding, a `cp.async` ring with one barrier per K chunk, and the per-row top-2 merged across the warps that share a row through shared memory. `Big2K64` is a 128 x 128 tile (8 warps, 2 stages), `Big3K64` the same with 3 stages, `Big64N` a 128 x 64 tile (4 warps, 2 stages), `Big64N3` the same with 3 stages. ptxas: `Big2K64` 128 registers, `Big3K64` 168, `Big64N` 166, 0 spills each. All four are bitwise equal to `PlainK64` on `tests/ptx_assign.rs`, which now also covers k < 128, n and k not multiples of 128, d = 64..2048 and ties between centroids in different warps and tiles. Two more tilings I tried were dropped: `Big4K32` (K chunk 32, 4 stages) was slower than `Big2K64` on the RTX 4090 at every k, and a 64 x 32 warp tile spilled 12 bytes at the 128-register limit. `train_ptx` picks `Big64N` for k <= 64 and `Big2K64` above, from the A100 table below; `EMEANS_PTX_LOADS` still overrides.

Same A100 job (`scripts/job_ptx.sh`, one A100-SXM4-80GB, raw log `results/a100_large_tile.log`), assignment kernel, 65,536 rows, d = 1024, ms (useful TFLOP/s; GB/s of x for k <= 100):

| variant | k=10 | k=50 | k=100 | k=1000 | k=10000 |
|---|---|---|---|---|---|
| PlainK64 | 0.098 (13.6; 1363) | 0.102 (65.9; 1318) | 0.208 (64.6; 646) | 1.437 (93.4) | 14.440 (92.9) |
| Big2K64 | 0.239 (5.6; 561) | 0.299 (22.4; 449) | 0.117 (114.5; 1145) | 0.709 (189.3) | 7.357 (182.4) |
| Big3K64 | 0.177 (7.6; 757) | 0.221 (30.4; 608) | 0.142 (94.8; 948) | 0.830 (161.7) | 8.072 (166.3) |
| Big64N | 0.088 (15.2; 1518) | 0.093 (72.0; 1440) | 0.176 (76.2; 762) | 1.247 (107.6) | 12.643 (106.2) |
| Big64N3 | 0.092 (14.5; 1454) | 0.099 (67.5; 1350) | 0.185 (72.7; 727) | 1.307 (102.7) | 13.371 (100.4) |

The older variants measured in that job: Async2K64 1.527 ms and Deep3K64 1.579 ms at k = 1000 (full rows in the log). At k = 1000 `Big2K64` is 2.03x faster than `PlainK64` and reaches 189 TFLOP/s, 61% of the 312 TFLOP/s bf16 peak. `Big2K64` is slower below k = 64 (a 128-wide tile at k_pad = 64 leaves half the block idle), which is why the default switches to `Big64N` there.

RTX 4090, same kernels (`results/rtx4090_large_tile.log`, CUDA 12.2 ptxas): k = 1000 `PlainK64` 1.282 ms, `Big64N` 0.891, `Big2K64` 0.911, `Big3K64` 0.936, `Big64N3` 1.035. The 4090 prefers `Big64N` at k = 1000 and 10000 and the A100 prefers `Big2K64`; the default follows the A100.

Per-phase device time of one uncaptured step at 1M x 1024, k = 1000, 65,536-row batches, A100 (`--profile 20`, same job, first run of each variant, ms):

| phase | PlainK64 | Big2K64 |
|---|---|---|
| gather | 0.0072 | 0.0098 |
| prep | 0.0102 | 0.0124 |
| assign | 1.3846 | 0.8087 |
| objective | 0.0706 | 0.0819 |
| stats (with removal) | 1.2411 | 1.4786 |
| update | 0.0255 | 0.0291 |
| advance | 0.0066 | 0.0076 |
| total | 2.7457 | 2.4280 |

The three runs per variant differ (Big2K64 assign 0.8087, 0.6958, 0.6942 ms; stats 1.4786, 1.2492, 1.2413 ms), the first one being slower; the log has all of them. Host side of `train_s` (`PtxTrained.phases`, run 1, s): PlainK64 `train_s` 0.199 = epoch order wait 0.0068 + perm/flags upload 0.0024 + capture 0.0002 + window waits and revive 0.1656 (the graph windows 0.1309 by events) + final download 0.0064; Big2K64 `train_s` 0.142 = 0.0061 + 0.0021 + 0.0002 + 0.1133 (graphs 0.0897) + 0.0078. The rest is the uncaptured partial batch of each epoch.

Changes outside the assignment kernel, same branch: the epoch permutations are shuffled on a helper thread while the previous epoch runs (same seeds, same order; the wait for the order went from 26 ms to about 10 ms on the 4090, before/after in one run each), and the stats kernel keeps four matched rows in flight per cluster instead of one (same accumulation order, 1M objective unchanged at 1023226240). The stats change was measured on the RTX 4090 (1.21 -> 0.78 ms per step in `--profile`); on the A100 the stats microbenchmark in this job reads 0.541 ms (removal=false) and 0.782 ms (removal=true) per batch against 0.495 and 0.582 ms in the earlier A100 job, so the stats change did not help the A100 and may have cost it; I did not run the old stats kernel in the same A100 job, so I cannot say by how much.

`train_ptx` end to end on the A100, `train_s` (5 epochs, seed 42; runs of the same job; the objective is identical for every variant), against warm Python in the same job:

| data | k | PlainK64 | Big2K64 | Big3K64 | Big64N | Big64N3 | final objective | Python warm (cold) |
|---|---|---|---|---|---|---|---|---|
| text embeddings 30,393 x 1024, spherical | 10 | 0.025 | 0.020 | 0.020 | 0.020 | 0.020 | 31159.56 | |
| text embeddings | 50 | 0.011 | 0.011 | 0.010-0.011 | 0.010-0.011 | 0.010-0.011 | 27691.40 | 0.034-0.035 s (19.039 s), final 27676.75 |
| text embeddings | 100 | 0.011 | 0.009-0.010 | 0.009 | 0.010 | 0.010 | 26244.47 | |
| text embeddings | 1000 | 0.037 | 0.024-0.025 | 0.026 | 0.029-0.030 | 0.028-0.029 | 21097.57 | |
| 200k x 64, L2 | 500 | 0.015-0.016 | 0.015-0.016 | 0.015-0.016 | 0.015 | 0.015 | 12761730 | 0.028-0.029 s (5.480 s), final 12762749.20 |
| 1M x 1024, L2 | 1000 | 0.199-0.200 | 0.142-0.143 | 0.148-0.175 | 0.189-0.200 | 0.188-0.209 | 1023226240 | 0.156-0.167 s (4.072 s), final 1023135833.77 |

At 1M x 1024, k = 1000 `train_ptx` with `Big2K64` takes 0.142-0.143 s against 0.156-0.167 s for warm Python on the same A100 (about 1.1x faster), where the earlier job had 0.208-0.210 s against 0.156-0.171 s. The Burn path in the same job took 4.585 s at 1M. `setup_s` is 2.8-3.1 s at 1M. The default-by-k selection itself was not run end to end in the job; its rows are the explicit `Big64N` (k <= 64) and `Big2K64` (k > 64) columns.

Checks in the same job: `ptx_stats` 1, `ptx_assign` 4, `ptx_kernels` 6 and `ptx_train` 5 tests pass (the train tests also with each large-tile variant); compute-sanitizer memcheck, racecheck, synccheck and initcheck report 0 errors on `ptx_stats`, `ptx_assign` (all variants) and `ptx_kernels`. The training binary was not put under the sanitizers in this job. Nsight Compute counters are still refused, so the tensor-pipe instruction count is not available; the SASS of every variant contains `HMMA.16816.F32.BF16`.

## Not done

- Fused CubeCL kernel (see above: profiling points at other work).
- `closing_handover` / `twin_route` (see Differences).
- A typed device out-of-memory error with the attempted block size: Burn 0.22 panics inside the runtime instead of returning an error, so only `BlockTooSmall` exists.
- bf16/f16 on wgpu-Metal: `cubecl-wgpu` has no bf16 WGSL type, and the matmul panics inside Burn.
- Multi-GPU, streaming from host memory for data larger than device memory, sharded centroids.

## Credit and license

e-means is by Meta: "e-means: outperforming k-means (in one-tenth the epochs)", arXiv 2611.09501, implemented in faiss `contrib/e_means` (pinned at commit `b14b3d6`, `e_means_torch.py`). emeans is a port, not a fork, and includes no faiss source. MIT licensed, with the faiss/Meta copyright notice kept in `LICENSE`.
