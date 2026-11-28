//! Throughput of the fused bf16 assignment kernel.
use std::time::Instant;

use emeans_gpu::cuda::assign_ptx::{padded_k, Epilogue, Loads};
use emeans_gpu::cuda::{to_bf16_padded, Assign, AssignOperands, AssignOutputs, Gpu};
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

fn main() -> Result<(), emeans_gpu::EmeansError> {
    let (n, d) = (200_000usize, 1024usize);
    let mut rng = Pcg64Mcg::seed_from_u64(3);
    let rows: Vec<f32> = (0..n * d).map(|_| rng.random::<f32>() - 0.5).collect();
    let gpu = Gpu::new(0)?;
    let drows = gpu.upload(&to_bf16_padded(&rows, n, d, n))?;
    for (k, batch) in [
        (10usize, 65_536usize),
        (50, 65_536),
        (100, 65_536),
        (1000, 65_536),
        (10_000, 65_536),
    ] {
        let cent: Vec<f32> = (0..k * d).map(|_| rng.random::<f32>() - 0.5).collect();
        let k_pad = padded_k(k);
        let mut norms = vec![f32::INFINITY; k_pad];
        norms[..k].iter_mut().for_each(|v| *v = 0.0);
        let ids: Vec<u32> = (0..batch).map(|_| rng.random_range(0..n) as u32).collect();
        let (dids, dcent, dnorms) = (
            gpu.upload(&ids)?,
            gpu.upload(&to_bf16_padded(&cent, k, d, k_pad))?,
            gpu.upload(&norms)?,
        );
        for loads in [
            Loads::Plain,
            Loads::Async,
            Loads::Deep4,
            Loads::PlainK64,
            Loads::Async2K64,
            Loads::Deep3K64,
            Loads::Big2K64,
            Loads::Big3K64,
            Loads::Big64N,
            Loads::Big64N3,
        ] {
            let kernel = Assign::new(&gpu, d, Epilogue::Top2, loads)?;
            let mut a = gpu.zeros::<f32>(batch)?;
            let mut b = gpu.zeros::<u32>(batch)?;
            let mut c = gpu.zeros::<f32>(batch)?;
            let operands = AssignOperands {
                rows: &drows,
                ids: &dids,
                centroids: &dcent,
                norms: &dnorms,
            };
            for _ in 0..3 {
                kernel.launch(
                    &gpu,
                    &operands,
                    &mut AssignOutputs {
                        a: &mut a,
                        b: &mut b,
                        c: &mut c,
                    },
                    batch,
                    k,
                )?;
            }
            gpu.synchronize()?;
            let reps = 20;
            let start = Instant::now();
            for _ in 0..reps {
                kernel.launch(
                    &gpu,
                    &operands,
                    &mut AssignOutputs {
                        a: &mut a,
                        b: &mut b,
                        c: &mut c,
                    },
                    batch,
                    k,
                )?;
            }
            gpu.synchronize()?;
            let seconds = start.elapsed().as_secs_f64() / reps as f64;
            let tflops = 2.0 * batch as f64 * k as f64 * d as f64 / seconds / 1e12;
            let gbps = batch as f64 * d as f64 * 2.0 / seconds / 1e9;
            println!("assign {loads:?} k={k} batch={batch} d={d}: {:.3} ms, {tflops:.1} useful TFLOP/s, {gbps:.0} GB/s of x (bf16, f32 accumulate)", seconds * 1e3);
        }
    }
    Ok(())
}
