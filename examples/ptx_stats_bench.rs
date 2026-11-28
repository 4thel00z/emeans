//! Per-cluster statistics of one batch: the PTX kernel against the Burn one-hot matmul path.
use std::time::Instant;

use burn_tensor::{Device, Int, Tensor};
use emeans_gpu::cuda::{ClusterStats, Gpu, StatsOperands};
use emeans_gpu::data::{int_tensor, read_floats};
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

fn main() -> Result<(), emeans_gpu::EmeansError> {
    let (n, d) = (300_000usize, 1024usize);
    let mut rng = Pcg64Mcg::seed_from_u64(1);
    let rows: Vec<f32> = (0..n * d).map(|_| rng.random::<f32>() - 0.5).collect();
    let gpu = Gpu::new(0)?;
    let drows = gpu.upload(&rows)?;
    for (k, batch) in [
        (1000usize, 65_536usize),
        (10_000, 65_536),
        (10_000, 262_144),
    ] {
        let ids: Vec<u32> = (0..batch).map(|_| rng.random_range(0..n) as u32).collect();
        let labels: Vec<u32> = (0..batch).map(|_| rng.random_range(0..k) as u32).collect();
        let cent: Vec<f32> = (0..k * d).map(|_| rng.random::<f32>() - 0.5).collect();
        let axes: Vec<f32> = (0..k * d).map(|_| rng.random::<f32>() - 0.5).collect();
        let margin: Vec<f32> = (0..batch).map(|_| rng.random::<f32>()).collect();
        let (dids, dlabels) = (gpu.upload(&ids)?, gpu.upload(&labels)?);
        let (dcent, daxes, dmargin) =
            (gpu.upload(&cent)?, gpu.upload(&axes)?, gpu.upload(&margin)?);
        for removal in [false, true] {
            let kernel = ClusterStats::new(&gpu, d, removal)?;
            let mut out = gpu.zeros::<f32>(k * kernel.width())?;
            let operands = StatsOperands {
                rows: &drows,
                ids: &dids,
                labels: &dlabels,
                centroids: &dcent,
                axes: &daxes,
                margin: &dmargin,
            };
            for _ in 0..3 {
                kernel.launch(&gpu, &operands, &mut out, batch, k)?;
            }
            gpu.synchronize()?;
            let reps = 20;
            let start = Instant::now();
            for _ in 0..reps {
                kernel.launch(&gpu, &operands, &mut out, batch, k)?;
            }
            gpu.synchronize()?;
            println!("ptx cluster_stats removal={removal}: {:.3} ms per batch of {batch} rows, d={d}, k={k}", start.elapsed().as_secs_f64() * 1e3 / reps as f64);
        }
        if k == 1000 {
            burn_reference(
                &BurnOperands {
                    rows: &rows,
                    ids: &ids,
                    labels: &labels,
                    cent: &cent,
                    axes: &axes,
                },
                [n, d, k, batch],
            )?;
        }
    }
    Ok(())
}

struct BurnOperands<'a> {
    rows: &'a [f32],
    ids: &'a [u32],
    labels: &'a [u32],
    cent: &'a [f32],
    axes: &'a [f32],
}

fn burn_reference(host: &BurnOperands, shape: [usize; 4]) -> Result<(), emeans_gpu::EmeansError> {
    let [n, d, k, batch] = shape;
    let device = Device::cuda(0);
    let rows_t = Tensor::<1>::from_floats(host.rows, &device).reshape([n, d]);
    let ids_t = int_tensor(host.ids.iter().map(|&v| i64::from(v)).collect(), &device);
    let labels_t: Tensor<1, Int> =
        int_tensor(host.labels.iter().map(|&v| i64::from(v)).collect(), &device);
    let cent_t = Tensor::<1>::from_floats(host.cent, &device).reshape([k, d]);
    let axes_t = Tensor::<1>::from_floats(host.axes, &device).reshape([k, d]);
    let positions = Tensor::<1, Int>::arange(0..k as i64, &device).reshape([1, k]);
    let burn_path = |removal: bool| -> Tensor<2> {
        let batch_rows = rows_t.clone().select(0, ids_t.clone());
        let member = labels_t
            .clone()
            .reshape([batch, 1])
            .expand([batch, k])
            .equal(positions.clone().expand([batch, k]))
            .float()
            .transpose();
        let sums = member.clone().matmul(batch_rows.clone());
        if !removal {
            return sums;
        }
        let y = batch_rows - cent_t.clone().select(0, labels_t.clone());
        let p = (y.clone() * axes_t.clone().select(0, labels_t.clone())).sum_dim(1);
        sums + member.matmul(y * p)
    };
    for removal in [false, true] {
        for _ in 0..3 {
            let _ = read_floats(burn_path(removal).sum())?;
        }
        let reps = 20;
        let start = Instant::now();
        let mut last = None;
        for _ in 0..reps {
            last = Some(burn_path(removal).sum());
        }
        if let Some(sum) = last {
            let _ = read_floats(sum)?;
        }
        println!(
            "burn one-hot path removal={removal}: {:.3} ms per batch",
            start.elapsed().as_secs_f64() * 1e3 / reps as f64
        );
    }
    Ok(())
}
