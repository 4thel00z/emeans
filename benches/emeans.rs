#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
use burn_tensor::Device;
use criterion::{criterion_group, criterion_main, Criterion};
use emeans_gpu::lloyd::Lloyd;
use emeans_gpu::{tensor_from_slice, Emeans};
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use rand_pcg::Pcg64Mcg;

fn device() -> Device {
    #[cfg(feature = "cuda")]
    return Device::cuda(0);
    #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
    return Device::wgpu(burn_tensor::DeviceKind::DefaultDevice);
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    Device::flex()
}

fn blobs(n: usize, d: usize, centers: usize) -> Vec<f32> {
    let mut rng = Pcg64Mcg::seed_from_u64(0);
    let means: Vec<f32> = (0..centers * d)
        .map(|_| 3.0 * rng.sample::<f32, _>(StandardNormal))
        .collect();
    (0..n)
        .flat_map(|_| {
            let c = rng.random_range(0..centers);
            (0..d)
                .map(|j| means[c * d + j] + rng.sample::<f32, _>(StandardNormal))
                .collect::<Vec<f32>>()
        })
        .collect()
}

fn bench(c: &mut Criterion) {
    let device = device();
    let (n, d, k) = (20_000, 64, 100);
    let x = tensor_from_slice(&blobs(n, d, 50), d, &device).unwrap();
    let mut group = c.benchmark_group("n20000_d64_k100");
    group.sample_size(10);
    group.bench_function("emeans_5_epochs", |b| {
        b.iter(|| {
            Emeans::new(d, k)
                .seed(42)
                .train(x.clone())
                .unwrap()
                .n_splits
        })
    });
    group.bench_function("lloyd_5_iterations", |b| {
        b.iter(|| Lloyd::new(k, 5).train(x.clone()).unwrap().objectives.len())
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
