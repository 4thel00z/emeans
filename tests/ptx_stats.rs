#![cfg(feature = "cuda")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use emeans_gpu::cuda::{ClusterStats, Gpu, StatsOperands};
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

struct Case {
    n: usize,
    d: usize,
    k: usize,
    batch: usize,
    scale: f32,
    duplicate_rows: bool,
}

struct Reference {
    sums: Vec<f64>,
    counts: Vec<f64>,
    axis: Vec<f64>,
    cost: Vec<f64>,
}

fn reference(
    case: &Case,
    rows: &[f32],
    ids: &[u32],
    labels: &[u32],
    cent: &[f32],
    axes: &[f32],
    margin: &[f32],
) -> Reference {
    let (d, k) = (case.d, case.k);
    let mut r = Reference {
        sums: vec![0.0; k * d],
        counts: vec![0.0; k],
        axis: vec![0.0; k * d],
        cost: vec![0.0; k],
    };
    for i in 0..case.batch {
        let j = labels[i] as usize;
        let row = &rows[ids[i] as usize * d..][..d];
        let mut p = 0.0f64;
        for c in 0..d {
            r.sums[j * d + c] += f64::from(row[c]);
            p += (f64::from(row[c]) - f64::from(cent[j * d + c])) * f64::from(axes[j * d + c]);
        }
        for c in 0..d {
            r.axis[j * d + c] += p * (f64::from(row[c]) - f64::from(cent[j * d + c]));
        }
        r.counts[j] += 1.0;
        r.cost[j] += f64::from(margin[i]);
    }
    r
}

fn close(name: &str, got: &[f32], want: &[f64], bound: f64) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let tolerance = bound * (1.0 + w.abs());
        assert!(
            (f64::from(*g) - w).abs() <= tolerance,
            "{name}[{i}]: {g} vs {w}"
        );
    }
}

fn run_case(gpu: &Gpu, case: &Case, seed: u64) {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let (n, d, k) = (case.n, case.d, case.k);
    let mut rows: Vec<f32> = (0..n * d)
        .map(|_| (rng.random::<f32>() - 0.5) * case.scale)
        .collect();
    if case.duplicate_rows && n > 1 {
        let first = rows[..d].to_vec();
        for r in 1..n {
            rows[r * d..(r + 1) * d].copy_from_slice(&first);
        }
    }
    let ids: Vec<u32> = (0..case.batch)
        .map(|_| rng.random_range(0..n) as u32)
        .collect();
    let used = k.saturating_sub(1).max(1);
    let labels: Vec<u32> = (0..case.batch)
        .map(|_| rng.random_range(0..used) as u32)
        .collect();
    let cent: Vec<f32> = (0..k * d)
        .map(|_| (rng.random::<f32>() - 0.5) * case.scale)
        .collect();
    let axes: Vec<f32> = (0..k * d).map(|_| rng.random::<f32>() - 0.5).collect();
    let margin: Vec<f32> = (0..case.batch).map(|_| rng.random::<f32>()).collect();
    let want = reference(case, &rows, &ids, &labels, &cent, &axes, &margin);

    for removal in [false, true] {
        let kernel = ClusterStats::new(gpu, d, removal).unwrap();
        let width = kernel.width();
        let (drows, dids, dlabels) = (
            gpu.upload(&rows).unwrap(),
            gpu.upload(&ids).unwrap(),
            gpu.upload(&labels).unwrap(),
        );
        let (dcent, daxes, dmargin) = (
            gpu.upload(&cent).unwrap(),
            gpu.upload(&axes).unwrap(),
            gpu.upload(&margin).unwrap(),
        );
        let mut outputs = Vec::new();
        for _ in 0..2 {
            let mut out = gpu.upload(&vec![f32::NAN; k * width]).unwrap();
            let operands = StatsOperands {
                rows: &drows,
                ids: &dids,
                labels: &dlabels,
                centroids: &dcent,
                axes: &daxes,
                margin: &dmargin,
            };
            kernel
                .launch(gpu, &operands, &mut out, case.batch, k)
                .unwrap();
            gpu.synchronize().unwrap();
            outputs.push(gpu.download(&out).unwrap());
        }
        assert_eq!(outputs[0], outputs[1], "not bitwise deterministic");
        let out = &outputs[0];
        assert!(
            out.iter().all(|v| v.is_finite()),
            "unwritten or non-finite output"
        );
        let per_row = |column: usize, count: usize| -> Vec<f32> {
            (0..k)
                .flat_map(|j| (0..count).map(move |c| out[j * width + column + c]))
                .collect()
        };
        let bound = 2e-6 * (case.batch as f64).sqrt().max(4.0) * f64::from(case.scale.max(1.0));
        close("sums", &per_row(0, d), &want.sums, bound);
        let counts = per_row(d, 1);
        assert_eq!(
            counts.iter().map(|&c| f64::from(c)).collect::<Vec<_>>(),
            want.counts,
            "counts"
        );
        if removal {
            close(
                "axis",
                &per_row(d + 1, d),
                &want.axis,
                bound * 20.0 * f64::from(case.scale.max(1.0)),
            );
            close("cost", &per_row(2 * d + 1, 1), &want.cost, 1e-5);
        }
    }
}

#[test]
fn cluster_stats_matches_f64_reference_across_shapes() {
    let gpu = Gpu::new(0).unwrap();
    let mut seed = 0;
    for d in [8usize, 64, 70, 300, 1024] {
        for (k, batch, n) in [
            (2usize, 1usize, 1usize),
            (3, 255, 400),
            (37, 256, 500),
            (129, 257, 600),
            (128, 3000, 3000),
        ] {
            for (scale, duplicate_rows) in [
                (1.0f32, false),
                (3.0, false),
                (0.01, false),
                (-1.0, false),
                (1.0, true),
            ] {
                seed += 1;
                run_case(
                    &gpu,
                    &Case {
                        n,
                        d,
                        k,
                        batch,
                        scale,
                        duplicate_rows,
                    },
                    seed,
                );
            }
        }
    }
}
