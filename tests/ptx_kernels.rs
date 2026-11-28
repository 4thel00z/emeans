#![cfg(feature = "cuda")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use emeans_gpu::cuda::assign_ptx::{padded_d, padded_k};
use emeans_gpu::cuda::train_ptx as tp;
use emeans_gpu::cuda::{bf16_value, Gpu};
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

fn cfg(grid: usize, block: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (grid as u32, 1, 1),
        block_dim: (block as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn floats(rng: &mut Pcg64Mcg, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| (rng.random::<f32>() - 0.5) * scale)
        .collect()
}

fn near(name: &str, got: &[f32], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{name}[{i}] is not finite (unwritten?)");
        assert!(
            (f64::from(*g) - w).abs() <= tolerance * (1.0 + w.abs()),
            "{name}[{i}]: {g} vs {w}"
        );
    }
}

fn poisoned(gpu: &Gpu, len: usize) -> CudaSlice<f32> {
    gpu.upload(&vec![f32::NAN; len]).unwrap()
}

#[test]
fn prep_centroids_matches_host() {
    let gpu = Gpu::new(0).unwrap();
    for spherical in [false, true] {
        for (d, k) in [(8usize, 3usize), (70, 37), (300, 65), (1024, 130)] {
            let mut rng = Pcg64Mcg::seed_from_u64(d as u64 * 31 + k as u64);
            let mut cent = floats(&mut rng, k * d, 4.0);
            cent[..d].iter_mut().for_each(|v| *v = 0.0);
            let (d_pad, k_pad) = (padded_d(d), padded_k(k));
            let function = gpu
                .function(
                    &tp::prep_centroids(d, spherical, d_pad),
                    &tp::prep_name(d, spherical),
                )
                .unwrap();
            let dcent = gpu.upload(&cent).unwrap();
            let mut ro = poisoned(&gpu, k * d);
            let mut bf = gpu.upload(&vec![0xFFFFu16; k_pad * d_pad]).unwrap();
            let mut norms = poisoned(&gpu, k_pad);
            let kk = k as u32;
            unsafe {
                gpu.stream
                    .launch_builder(&function)
                    .arg(&dcent)
                    .arg(&mut ro)
                    .arg(&mut bf)
                    .arg(&mut norms)
                    .arg(&kk)
                    .launch(cfg(k_pad, 256))
                    .unwrap()
            };
            gpu.synchronize().unwrap();
            let (ro, bf, norms) = (
                gpu.download(&ro).unwrap(),
                gpu.download(&bf).unwrap(),
                gpu.download(&norms).unwrap(),
            );
            for j in 0..k_pad {
                for c in 0..d_pad {
                    let got = bf16_value(bf[j * d_pad + c]);
                    if j >= k || c >= d {
                        assert_eq!(got, 0.0, "padding ({j},{c}) not zero");
                        continue;
                    }
                    let row = &cent[j * d..(j + 1) * d];
                    let norm = row
                        .iter()
                        .map(|&v| f64::from(v).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    let want = if spherical && norm > 0.0 {
                        f64::from(row[c]) / norm
                    } else {
                        f64::from(row[c])
                    };
                    assert!(
                        (f64::from(got) - want).abs() <= want.abs() * 2f64.powi(-7) + 1e-30,
                        "bf16 ({j},{c}): {got} vs {want}"
                    );
                    if spherical {
                        assert!(
                            (f64::from(ro[j * d + c]) - want).abs() <= 1e-5 * (1.0 + want.abs()),
                            "readout ({j},{c})"
                        );
                    }
                }
                if j >= k {
                    assert!(
                        norms[j].is_infinite() && norms[j] > 0.0,
                        "padding norm {}",
                        norms[j]
                    );
                    continue;
                }
                let rounded: f64 = (0..d)
                    .map(|c| f64::from(bf16_value(bf[j * d_pad + c])).powi(2))
                    .sum();
                let want = if spherical { 0.0 } else { rounded };
                assert!(
                    (f64::from(norms[j]) - want).abs() <= 1e-5 * (1.0 + want),
                    "norm {j}: {} vs {want}",
                    norms[j]
                );
            }
        }
    }
}

struct UpdateCase {
    d: usize,
    k: usize,
    removal: bool,
    accumulate: bool,
    step: u32,
}

fn run_update(gpu: &Gpu, case: &UpdateCase, seed: u64) {
    let UpdateCase {
        d,
        k,
        removal,
        accumulate,
        step,
    } = *case;
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let width = if removal { 2 * d + 2 } else { d + 1 };
    let mut stats = floats(&mut rng, k * width, 6.0);
    for j in 0..k {
        let count = if j % 4 == 1 {
            0.0
        } else {
            rng.random_range(1..400) as f32
        };
        stats[j * width + d] = count;
        if count == 0.0 {
            stats[j * width..j * width + d]
                .iter_mut()
                .for_each(|v| *v = 0.0);
        }
        if removal {
            stats[j * width + 2 * d + 1] = rng.random::<f32>() * 3.0;
        }
    }
    let cent = floats(&mut rng, k * d, 2.0);
    let usage: Vec<f32> = (0..k).map(|_| rng.random::<f32>() * 50.0 + 1e-3).collect();
    let ustat = floats(&mut rng, k * d, 1.0);
    let rcost: Vec<f32> = (0..k).map(|_| rng.random::<f32>()).collect();
    let mut axes = floats(&mut rng, k * d, 1.0);
    for row in axes.chunks_mut(d) {
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        row.iter_mut().for_each(|v| *v /= norm);
    }
    let psum = floats(&mut rng, k * d, 1.0);
    let pcount: Vec<f32> = (0..k).map(|_| rng.random_range(0..9) as f32).collect();
    let rates: Vec<f32> = (0..6)
        .flat_map(|s| [0.3 / (s as f32 + 1.0), 1.0 - 0.3 / (s as f32 + 1.0)])
        .collect();
    let (alpha, decay) = (
        f64::from(rates[2 * step as usize]),
        f64::from(rates[2 * step as usize + 1]),
    );

    let function = gpu
        .function(&tp::update(d, removal), &tp::update_name(d, removal))
        .unwrap();
    let dstats = gpu.upload(&stats).unwrap();
    let (mut dcent, mut dusage, mut dustat, mut drcost, mut daxes) = (
        gpu.upload(&cent).unwrap(),
        gpu.upload(&usage).unwrap(),
        gpu.upload(&ustat).unwrap(),
        gpu.upload(&rcost).unwrap(),
        gpu.upload(&axes).unwrap(),
    );
    let mut daxnorm = poisoned(gpu, k);
    let (mut dpsum, mut dpcount) = (gpu.upload(&psum).unwrap(), gpu.upload(&pcount).unwrap());
    let drates = gpu.upload(&rates).unwrap();
    let dcounters = gpu.upload(&[step, 0u32]).unwrap();
    let dflags = gpu.upload(&[u32::from(accumulate), 0u32]).unwrap();
    unsafe {
        gpu.stream
            .launch_builder(&function)
            .arg(&dstats)
            .arg(&mut dcent)
            .arg(&mut dusage)
            .arg(&mut dustat)
            .arg(&mut drcost)
            .arg(&mut daxes)
            .arg(&mut daxnorm)
            .arg(&mut dpsum)
            .arg(&mut dpcount)
            .arg(&drates)
            .arg(&dcounters)
            .arg(&dflags)
            .launch(cfg(k, 256))
            .unwrap()
    };
    gpu.synchronize().unwrap();

    let mut want_cent = vec![0.0f64; k * d];
    let (mut want_usage, mut want_psum, mut want_pcount) =
        (vec![0.0f64; k], vec![0.0f64; k * d], vec![0.0f64; k]);
    let (mut want_ustat, mut want_rcost, mut want_axes, mut want_norm) = (
        vec![0.0f64; k * d],
        vec![0.0f64; k],
        vec![0.0f64; k * d],
        vec![0.0f64; k],
    );
    for j in 0..k {
        let n = f64::from(stats[j * width + d]);
        let decayed = f64::from(usage[j]) * decay;
        let mass = decayed + alpha * n;
        want_usage[j] = if n > 0.0 { mass } else { decayed };
        let weight = if n > 0.0 { alpha * n / mass } else { 0.0 };
        for c in 0..d {
            let mean = if n > 0.0 {
                f64::from(stats[j * width + c]) / n
            } else {
                0.0
            };
            let old = f64::from(cent[j * d + c]);
            want_cent[j * d + c] = old + (mean - old) * weight;
            want_psum[j * d + c] = f64::from(psum[j * d + c])
                + if accumulate {
                    f64::from(stats[j * width + c])
                } else {
                    0.0
                };
        }
        want_pcount[j] = f64::from(pcount[j]) + if accumulate { n } else { 0.0 };
        if removal {
            let mut sumsq = 0.0;
            for c in 0..d {
                let u = f64::from(ustat[j * d + c]) * decay
                    + alpha * f64::from(stats[j * width + d + 1 + c]);
                want_ustat[j * d + c] = u;
                sumsq += u * u;
            }
            want_rcost[j] =
                f64::from(rcost[j]) * decay + alpha * f64::from(stats[j * width + 2 * d + 1]);
            want_norm[j] = sumsq.sqrt();
            for c in 0..d {
                want_axes[j * d + c] = if want_norm[j] > 0.0 {
                    want_ustat[j * d + c] / want_norm[j]
                } else {
                    f64::from(axes[j * d + c])
                };
            }
        }
    }
    let tolerance = 3e-5;
    near(
        "cent",
        &gpu.download(&dcent).unwrap(),
        &want_cent,
        tolerance,
    );
    near(
        "usage",
        &gpu.download(&dusage).unwrap(),
        &want_usage,
        tolerance,
    );
    near(
        "psum",
        &gpu.download(&dpsum).unwrap(),
        &want_psum,
        tolerance,
    );
    near(
        "pcount",
        &gpu.download(&dpcount).unwrap(),
        &want_pcount,
        tolerance,
    );
    if removal {
        near(
            "ustat",
            &gpu.download(&dustat).unwrap(),
            &want_ustat,
            tolerance,
        );
        near(
            "rcost",
            &gpu.download(&drcost).unwrap(),
            &want_rcost,
            tolerance,
        );
        near(
            "axes",
            &gpu.download(&daxes).unwrap(),
            &want_axes,
            tolerance,
        );
        near(
            "axis_norm",
            &gpu.download(&daxnorm).unwrap(),
            &want_norm,
            tolerance,
        );
    }
}

#[test]
fn update_matches_host_ema() {
    let gpu = Gpu::new(0).unwrap();
    let mut seed = 100;
    for (d, k) in [(8usize, 3usize), (70, 37), (300, 65), (1000, 13)] {
        for (removal, accumulate, step) in [
            (true, true, 3u32),
            (true, false, 0),
            (false, true, 5),
            (false, false, 1),
        ] {
            seed += 1;
            run_update(
                &gpu,
                &UpdateCase {
                    d,
                    k,
                    removal,
                    accumulate,
                    step,
                },
                seed,
            );
        }
    }
}

#[test]
fn apply_splits_matches_host() {
    let gpu = Gpu::new(0).unwrap();
    for (d, k, m) in [
        (8usize, 10usize, 3usize),
        (70, 37, 8),
        (300, 65, 20),
        (1000, 9, 4),
    ] {
        for zero_pass in [0u32, 1] {
            let mut rng = Pcg64Mcg::seed_from_u64(d as u64 + k as u64 + u64::from(zero_pass));
            let cent = floats(&mut rng, k * d, 2.0);
            let usage: Vec<f32> = (0..k).map(|_| rng.random::<f32>() * 9.0 + 1.0).collect();
            let ustat = floats(&mut rng, k * d, 1.0);
            let rcost: Vec<f32> = (0..k).map(|_| rng.random::<f32>()).collect();
            let axes = floats(&mut rng, k * d, 1.0);
            let psum = floats(&mut rng, k * d, 1.0);
            let pcount: Vec<f32> = (0..k).map(|_| rng.random_range(1..9) as f32).collect();
            let donors: Vec<u32> = (0..m as u32).collect();
            let victims: Vec<u32> = (m as u32..2 * m as u32).collect();
            let spread: Vec<f32> = (0..m)
                .map(|p| if p == 1 { 0.0 } else { rng.random::<f32>() })
                .collect();

            let function = gpu
                .function(&tp::apply_splits(d), &tp::split_name(d))
                .unwrap();
            let (mut dcent, mut dusage, mut dustat, mut drcost, mut daxes) = (
                gpu.upload(&cent).unwrap(),
                gpu.upload(&usage).unwrap(),
                gpu.upload(&ustat).unwrap(),
                gpu.upload(&rcost).unwrap(),
                gpu.upload(&axes).unwrap(),
            );
            let (mut dpsum, mut dpcount) =
                (gpu.upload(&psum).unwrap(), gpu.upload(&pcount).unwrap());
            let (ddonors, dvictims, dspread) = (
                gpu.upload(&donors).unwrap(),
                gpu.upload(&victims).unwrap(),
                gpu.upload(&spread).unwrap(),
            );
            unsafe {
                gpu.stream
                    .launch_builder(&function)
                    .arg(&mut dcent)
                    .arg(&mut dusage)
                    .arg(&mut dustat)
                    .arg(&mut drcost)
                    .arg(&mut daxes)
                    .arg(&mut dpsum)
                    .arg(&mut dpcount)
                    .arg(&ddonors)
                    .arg(&dvictims)
                    .arg(&dspread)
                    .arg(&zero_pass)
                    .launch(cfg(m, 256))
                    .unwrap()
            };
            gpu.synchronize().unwrap();

            let to64 = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| f64::from(x)).collect() };
            let (
                mut w_cent,
                mut w_usage,
                mut w_ustat,
                mut w_rcost,
                mut w_axes,
                mut w_psum,
                mut w_pcount,
            ) = (
                to64(&cent),
                to64(&usage),
                to64(&ustat),
                to64(&rcost),
                to64(&axes),
                to64(&psum),
                to64(&pcount),
            );
            for p in 0..m {
                let (j, v, s) = (
                    donors[p] as usize,
                    victims[p] as usize,
                    f64::from(spread[p]),
                );
                for c in 0..d {
                    let (cj, a) = (f64::from(cent[j * d + c]), f64::from(axes[j * d + c]));
                    let nudge = if s == 0.0 && c == 0 {
                        (cj.abs() + 1.0) * 1e-6
                    } else {
                        0.0
                    };
                    w_cent[j * d + c] = cj - s * a;
                    w_cent[v * d + c] = cj + s * a + nudge;
                    let half = f64::from(ustat[j * d + c]) * 0.5;
                    w_ustat[j * d + c] = half;
                    w_ustat[v * d + c] = half;
                    w_axes[v * d + c] = a;
                    if zero_pass == 1 {
                        w_psum[j * d + c] = 0.0;
                        w_psum[v * d + c] = 0.0;
                    }
                }
                w_usage[j] = f64::from(usage[j]) * 0.5;
                w_usage[v] = w_usage[j];
                w_rcost[j] = f64::from(rcost[j]) * 0.5;
                w_rcost[v] = w_rcost[j];
                if zero_pass == 1 {
                    w_pcount[j] = 0.0;
                    w_pcount[v] = 0.0;
                }
            }
            near("cent", &gpu.download(&dcent).unwrap(), &w_cent, 1e-5);
            near("usage", &gpu.download(&dusage).unwrap(), &w_usage, 1e-6);
            near("ustat", &gpu.download(&dustat).unwrap(), &w_ustat, 1e-6);
            near("rcost", &gpu.download(&drcost).unwrap(), &w_rcost, 1e-6);
            near("axes", &gpu.download(&daxes).unwrap(), &w_axes, 1e-6);
            near("psum", &gpu.download(&dpsum).unwrap(), &w_psum, 1e-6);
            near("pcount", &gpu.download(&dpcount).unwrap(), &w_pcount, 1e-6);
        }
    }
}

#[test]
fn finalize_matches_host() {
    let gpu = Gpu::new(0).unwrap();
    for spherical in [false, true] {
        for (d, k) in [(8usize, 3usize), (70, 37), (300, 65), (1000, 13)] {
            let mut rng = Pcg64Mcg::seed_from_u64(d as u64 * 7 + k as u64);
            let cent = floats(&mut rng, k * d, 3.0);
            let psum = floats(&mut rng, k * d, 50.0);
            let pcount: Vec<f32> = (0..k)
                .map(|j| {
                    if j % 3 == 0 {
                        0.0
                    } else {
                        rng.random_range(1..60) as f32
                    }
                })
                .collect();
            let function = gpu
                .function(
                    &tp::finalize(d, spherical),
                    &tp::finalize_name(d, spherical),
                )
                .unwrap();
            let (dcent, dpsum, dpcount) = (
                gpu.upload(&cent).unwrap(),
                gpu.upload(&psum).unwrap(),
                gpu.upload(&pcount).unwrap(),
            );
            let mut out = poisoned(&gpu, k * d);
            unsafe {
                gpu.stream
                    .launch_builder(&function)
                    .arg(&dcent)
                    .arg(&dpsum)
                    .arg(&dpcount)
                    .arg(&mut out)
                    .launch(cfg(k, 256))
                    .unwrap()
            };
            gpu.synchronize().unwrap();
            let mut want = vec![0.0f64; k * d];
            for j in 0..k {
                for c in 0..d {
                    want[j * d + c] = if pcount[j] > 0.0 {
                        f64::from(psum[j * d + c]) / f64::from(pcount[j])
                    } else {
                        f64::from(cent[j * d + c])
                    };
                }
                if spherical {
                    let norm = want[j * d..(j + 1) * d]
                        .iter()
                        .map(|v| v * v)
                        .sum::<f64>()
                        .sqrt();
                    if norm > 0.0 {
                        want[j * d..(j + 1) * d].iter_mut().for_each(|v| *v /= norm);
                    }
                }
            }
            near("final", &gpu.download(&out).unwrap(), &want, 3e-5);
        }
    }
}

#[test]
fn objective_matches_host() {
    let gpu = Gpu::new(0).unwrap();
    for spherical in [false, true] {
        for (batch, n) in [(1usize, 5usize), (1000, 1500), (5003, 6000)] {
            for capture in [0u32, 1] {
                let mut rng = Pcg64Mcg::seed_from_u64(batch as u64 + u64::from(capture));
                let best = floats(&mut rng, batch, 4.0);
                let label: Vec<u32> = (0..batch).map(|_| rng.random_range(0..50)).collect();
                let mut perm: Vec<u32> = (0..n as u32).collect();
                for i in 0..n {
                    perm.swap(i, rng.random_range(0..n));
                }
                let ids: Vec<u32> = perm[..batch].to_vec();
                let xnorm: Vec<f32> = (0..n).map(|_| rng.random::<f32>() * 3.0).collect();
                let function = gpu
                    .function(&tp::objective(spherical), &tp::objective_name(spherical))
                    .unwrap();
                let (dbest, dlabel, dids, dxnorm) = (
                    gpu.upload(&best).unwrap(),
                    gpu.upload(&label).unwrap(),
                    gpu.upload(&ids).unwrap(),
                    gpu.upload(&xnorm).unwrap(),
                );
                let mut labels_out = gpu.zeros::<u32>(n).unwrap();
                let mut obj = gpu.upload(&[0.5f64]).unwrap();
                let flags = gpu.upload(&[0u32, capture]).unwrap();
                let b = batch as u32;
                unsafe {
                    gpu.stream
                        .launch_builder(&function)
                        .arg(&dbest)
                        .arg(&dlabel)
                        .arg(&dids)
                        .arg(&dxnorm)
                        .arg(&mut labels_out)
                        .arg(&mut obj)
                        .arg(&flags)
                        .arg(&b)
                        .launch(cfg(1, 1024))
                        .unwrap()
                };
                gpu.synchronize().unwrap();
                let want: f64 = 0.5
                    + (0..batch)
                        .map(|i| {
                            if spherical {
                                f64::from(best[i]) + 2.0
                            } else {
                                (f64::from(best[i]) + f64::from(xnorm[ids[i] as usize])).max(0.0)
                            }
                        })
                        .sum::<f64>();
                let got = gpu.download(&obj).unwrap()[0];
                assert!(
                    (got - want).abs() <= 1e-6 * (1.0 + want.abs()),
                    "objective {got} vs {want}"
                );
                let written = gpu.download(&labels_out).unwrap();
                let mut expected = vec![0u32; n];
                if capture == 1 {
                    for i in 0..batch {
                        expected[ids[i] as usize] = label[i] + 1;
                    }
                }
                assert_eq!(written, expected, "labels_out (capture={capture})");
            }
        }
    }
}

#[test]
fn gather_ids_and_advance_step() {
    let gpu = Gpu::new(0).unwrap();
    let n = 1000usize;
    let perm: Vec<u32> = (0..n as u32).rev().collect();
    let gather = gpu.function(&tp::gather_ids(), "gather_ids").unwrap();
    let advance = gpu.function(&tp::advance(), "advance_step").unwrap();
    let dperm = gpu.upload(&perm).unwrap();
    let mut ids = gpu.upload(&vec![u32::MAX; 300]).unwrap();
    let mut counters = gpu.upload(&[7u32, 2u32]).unwrap();
    let (stride, batch) = (300u32, 257u32);
    unsafe {
        gpu.stream
            .launch_builder(&gather)
            .arg(&dperm)
            .arg(&mut ids)
            .arg(&counters)
            .arg(&stride)
            .arg(&batch)
            .launch(cfg(2, 256))
            .unwrap();
        gpu.stream
            .launch_builder(&advance)
            .arg(&mut counters)
            .launch(cfg(1, 1))
            .unwrap();
    }
    gpu.synchronize().unwrap();
    let got = gpu.download(&ids).unwrap();
    for i in 0..257 {
        assert_eq!(got[i], perm[2 * 300 + i], "id {i}");
    }
    assert!(
        got[257..].iter().all(|&v| v == u32::MAX),
        "wrote past the batch"
    );
    assert_eq!(gpu.download(&counters).unwrap(), vec![8, 3]);
}
