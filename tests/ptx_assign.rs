#![cfg(feature = "cuda")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use emeans_gpu::cuda::assign_ptx::{padded_d, padded_k, Epilogue, Loads, BLOCK_ROWS};
use emeans_gpu::cuda::{
    bf16_bits, bf16_value, to_bf16_padded, Assign, AssignOperands, AssignOutputs, Gpu,
};
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

const BIG: [Loads; 4] = [
    Loads::Big2K64,
    Loads::Big3K64,
    Loads::Big64N,
    Loads::Big64N3,
];

struct Data {
    n: usize,
    d: usize,
    k: usize,
    rows: Vec<f32>,
    ids: Vec<u32>,
    cent: Vec<f32>,
}

fn rounded(values: &[f32]) -> Vec<f64> {
    values
        .iter()
        .map(|&v| f64::from(bf16_value(bf16_bits(v))))
        .collect()
}

fn make(
    seed: u64,
    n: usize,
    d: usize,
    k: usize,
    batch: usize,
    scale: f32,
    duplicate_centroids: bool,
) -> Data {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let rows: Vec<f32> = (0..n * d)
        .map(|_| (rng.random::<f32>() - 0.5) * scale)
        .collect();
    let ids: Vec<u32> = (0..batch).map(|_| rng.random_range(0..n) as u32).collect();
    let mut cent: Vec<f32> = (0..k * d)
        .map(|_| (rng.random::<f32>() - 0.5) * scale)
        .collect();
    if duplicate_centroids && k > 6 {
        let source = cent[3 * d..4 * d].to_vec();
        cent[5 * d..6 * d].copy_from_slice(&source);
    }
    Data {
        n,
        d,
        k,
        rows,
        ids,
        cent,
    }
}

struct Device<'a> {
    rows: cudarc::driver::CudaSlice<u16>,
    ids: cudarc::driver::CudaSlice<u32>,
    cent: cudarc::driver::CudaSlice<u16>,
    norms: cudarc::driver::CudaSlice<f32>,
    gpu: &'a Gpu,
}

fn upload<'a>(gpu: &'a Gpu, data: &Data) -> Device<'a> {
    let k_pad = padded_k(data.k);
    let cent = to_bf16_padded(&data.cent, data.k, data.d, k_pad);
    let cent_values = rounded(&data.cent);
    let mut norms = vec![f32::INFINITY; k_pad];
    for j in 0..data.k {
        norms[j] = cent_values[j * data.d..(j + 1) * data.d]
            .iter()
            .map(|v| v * v)
            .sum::<f64>() as f32;
    }
    Device {
        rows: gpu
            .upload(&to_bf16_padded(&data.rows, data.n, data.d, data.n))
            .unwrap(),
        ids: gpu.upload(&data.ids).unwrap(),
        cent: gpu.upload(&cent).unwrap(),
        norms: gpu.upload(&norms).unwrap(),
        gpu,
    }
}

fn run_dots(device: &Device, data: &Data, loads: Loads) -> Vec<f32> {
    let kernel = Assign::new(device.gpu, data.d, Epilogue::Dots, loads).unwrap();
    let k_pad = padded_k(data.k);
    let batch = data.ids.len();
    let mut a = device
        .gpu
        .upload(&vec![f32::NAN; Assign::blocks(batch) * BLOCK_ROWS * k_pad])
        .unwrap();
    let mut b = device.gpu.zeros::<u32>(1).unwrap();
    let mut c = device.gpu.zeros::<f32>(1).unwrap();
    let operands = AssignOperands {
        rows: &device.rows,
        ids: &device.ids,
        centroids: &device.cent,
        norms: &device.norms,
    };
    kernel
        .launch(
            device.gpu,
            &operands,
            &mut AssignOutputs {
                a: &mut a,
                b: &mut b,
                c: &mut c,
            },
            batch,
            data.k,
        )
        .unwrap();
    device.gpu.synchronize().unwrap();
    device.gpu.download(&a).unwrap()
}

#[test]
fn mma_tile_matches_host_dot_products_and_async_matches_plain() {
    let gpu = Gpu::new(0).unwrap();
    for (seed, d, k, batch) in [
        (1u64, 8usize, 3usize, 1usize),
        (2, 70, 100, 200),
        (3, 128, 64, 64),
        (4, 1024, 130, 333),
        (5, 33, 65, 65),
        (6, 1024, 10, 129),
        (7, 300, 50, 70),
        (8, 1024, 100, 257),
        (9, 64, 127, 129),
        (10, 200, 129, 255),
        (11, 520, 257, 130),
        (12, 1536, 192, 300),
        (13, 2048, 70, 131),
        (14, 96, 64, 1),
        (15, 1024, 129, 128),
        (16, 1024, 256, 257),
    ] {
        let data = make(seed, 400, d, k, batch, 1.0, false);
        let device = upload(&gpu, &data);
        let plain = run_dots(&device, &data, Loads::Plain);
        for variant in [
            Loads::Async,
            Loads::Deep4,
            Loads::Deep3K64,
            Loads::PlainK64,
            Loads::Async2K64,
        ]
        .into_iter()
        .chain(BIG)
        {
            let other = run_dots(&device, &data, variant);
            assert_eq!(
                plain, other,
                "{variant:?} differs from plain loads (d={d}, k={k})"
            );
        }
        let k_pad = padded_k(k);
        let (x, c) = (rounded(&data.rows), rounded(&data.cent));
        for (i, &id) in data.ids.iter().enumerate() {
            for j in 0..k_pad {
                let got = plain[i * k_pad + j];
                let want: f64 = if j < k {
                    (0..d).map(|t| x[id as usize * d + t] * c[j * d + t]).sum()
                } else {
                    0.0
                };
                assert!(
                    got.is_finite()
                        && (f64::from(got) - want).abs() <= 1e-4 * (1.0 + (d as f64).sqrt()),
                    "dot[{i}][{j}] = {got} vs {want} (d={d}, k={k})"
                );
            }
        }
    }
}

struct Top2 {
    score: Vec<f32>,
    label: Vec<u32>,
    margin: Vec<f32>,
}

fn run_top2(device: &Device, data: &Data) -> Top2 {
    run_top2_with(device, data, Loads::Async)
}

fn run_top2_with(device: &Device, data: &Data, loads: Loads) -> Top2 {
    let kernel = Assign::new(device.gpu, data.d, Epilogue::Top2, loads).unwrap();
    let batch = data.ids.len();
    let mut a = device.gpu.upload(&vec![f32::NAN; batch]).unwrap();
    let mut b = device.gpu.upload(&vec![u32::MAX; batch]).unwrap();
    let mut c = device.gpu.upload(&vec![f32::NAN; batch]).unwrap();
    let operands = AssignOperands {
        rows: &device.rows,
        ids: &device.ids,
        centroids: &device.cent,
        norms: &device.norms,
    };
    kernel
        .launch(
            device.gpu,
            &operands,
            &mut AssignOutputs {
                a: &mut a,
                b: &mut b,
                c: &mut c,
            },
            batch,
            data.k,
        )
        .unwrap();
    device.gpu.synchronize().unwrap();
    Top2 {
        score: device.gpu.download(&a).unwrap(),
        label: device.gpu.download(&b).unwrap(),
        margin: device.gpu.download(&c).unwrap(),
    }
}

#[test]
fn top2_matches_host_reference() {
    let gpu = Gpu::new(0).unwrap();
    let shapes = [
        (11u64, 8usize, 2usize, 1usize),
        (12, 70, 3, 65),
        (13, 64, 50, 200),
        (14, 1024, 129, 333),
        (15, 300, 1000, 130),
        (16, 33, 65, 64),
        (17, 1024, 10, 200),
        (18, 1024, 50, 129),
        (19, 1024, 100, 333),
        (20, 64, 127, 129),
        (21, 200, 129, 255),
        (22, 1024, 1000, 300),
        (23, 520, 257, 131),
        (24, 2048, 130, 129),
        (25, 128, 3, 130),
        (26, 1024, 1025, 257),
        (27, 96, 64, 1),
    ];
    for (seed, d, k, batch) in shapes {
        for (scale, duplicates) in [
            (1.0f32, false),
            (3.0, false),
            (0.01, false),
            (-1.0, false),
            (1.0, true),
        ] {
            let data = make(seed, 500, d, k, batch, scale, duplicates);
            let device = upload(&gpu, &data);
            let got = run_top2(&device, &data);
            for variant in [
                Loads::Deep4,
                Loads::Deep3K64,
                Loads::PlainK64,
                Loads::Async2K64,
            ]
            .into_iter()
            .chain(BIG)
            {
                let other = run_top2_with(&device, &data, variant);
                assert_eq!(
                    (&got.label, &got.score, &got.margin),
                    (&other.label, &other.score, &other.margin),
                    "{variant:?} (d={d}, k={k})"
                );
            }
            let (x, c) = (rounded(&data.rows), rounded(&data.cent));
            let norms: Vec<f64> = (0..k)
                .map(|j| c[j * d..(j + 1) * d].iter().map(|v| v * v).sum())
                .collect();
            let tolerance =
                1e-4 * (1.0 + (d as f64).sqrt()) * f64::from(scale.abs().max(1.0)).powi(2);
            for (i, &id) in data.ids.iter().enumerate() {
                let scores: Vec<f64> = (0..k)
                    .map(|j| {
                        norms[j]
                            - 2.0
                                * (0..d)
                                    .map(|t| x[id as usize * d + t] * c[j * d + t])
                                    .sum::<f64>()
                    })
                    .collect();
                let best = scores.iter().copied().fold(f64::INFINITY, f64::min);
                let label = got.label[i] as usize;
                assert!(
                    label < k,
                    "row {i}: label {label} out of range (d={d}, k={k})"
                );
                assert!(scores[label] - best <= tolerance, "row {i}: label {label} scores {} but best is {best} (d={d}, k={k}, scale={scale})", scores[label]);
                assert!(
                    (f64::from(got.score[i]) - best).abs() <= tolerance,
                    "row {i}: score {} vs {best}",
                    got.score[i]
                );
                let mut sorted = scores.clone();
                sorted.sort_by(f64::total_cmp);
                if k > 1 {
                    let margin = sorted[1] - sorted[0];
                    assert!(
                        (f64::from(got.margin[i]) - margin).abs() <= 2.0 * tolerance,
                        "row {i}: margin {} vs {margin}",
                        got.margin[i]
                    );
                    let gap_ok = sorted[1] - sorted[0] > 4.0 * tolerance;
                    if gap_ok {
                        let expected = scores.iter().position(|&s| s == best).unwrap();
                        assert_eq!(label, expected, "row {i}: label mismatch with a clear gap (d={d}, k={k}, scale={scale})");
                    }
                }
                if duplicates && k > 6 && label == 5 {
                    panic!("row {i}: duplicate centroid 5 chosen over its twin 3");
                }
            }
        }
    }
    let _ = padded_d(8);
}

#[test]
fn identical_rows_and_centroids_give_zero_margin_and_lowest_index() {
    let gpu = Gpu::new(0).unwrap();
    let (n, d, k, batch) = (64usize, 40usize, 10usize, 100usize);
    let mut data = make(21, n, d, k, batch, 1.0, false);
    for r in 1..n {
        let first = data.rows[..d].to_vec();
        data.rows[r * d..(r + 1) * d].copy_from_slice(&first);
    }
    for j in 1..k {
        let first = data.cent[..d].to_vec();
        data.cent[j * d..(j + 1) * d].copy_from_slice(&first);
    }
    let device = upload(&gpu, &data);
    let got = run_top2(&device, &data);
    assert!(got.label.iter().all(|&l| l == 0), "{:?}", got.label);
    assert!(got.margin.iter().all(|&m| m == 0.0), "{:?}", got.margin);
    for variant in BIG {
        let other = run_top2_with(&device, &data, variant);
        assert!(other.label.iter().all(|&l| l == 0), "{variant:?}");
        assert!(other.margin.iter().all(|&m| m == 0.0), "{variant:?}");
    }
}

#[test]
fn twins_across_warps_and_tiles_resolve_to_the_lowest_index() {
    let gpu = Gpu::new(0).unwrap();
    let (d, k) = (256usize, 300usize);
    let mut data = make(31, 400, d, k, 257, 1.0, false);
    let twins = [71usize, 135, 199, 263, 299];
    for &twin in &twins {
        let source = data.cent[7 * d..8 * d].to_vec();
        data.cent[twin * d..(twin + 1) * d].copy_from_slice(&source);
    }
    for &id in data.ids.clone().iter().take(40) {
        let source = data.cent[7 * d..8 * d].to_vec();
        data.rows[id as usize * d..(id as usize + 1) * d].copy_from_slice(&source);
    }
    let device = upload(&gpu, &data);
    let reference = run_top2_with(&device, &data, Loads::PlainK64);
    assert!(
        reference.label.iter().filter(|&&l| l == 7).count() >= 40,
        "rows copied from centroid 7 must choose it"
    );
    for variant in BIG {
        let other = run_top2_with(&device, &data, variant);
        assert_eq!(
            (&reference.label, &reference.score, &reference.margin),
            (&other.label, &other.score, &other.margin),
            "{variant:?}"
        );
        assert!(other.label.iter().all(|l| !twins.contains(&(*l as usize))));
    }
}
