//! Wall time and final objective of e-means or Lloyd on one device.
//!
//! cargo run --release --features cuda --example bench_npy -- \
//!   --data x.npy|synthetic:N:D:C --k 50 --epochs 5 --seed 42 [--spherical] [--algo emeans|lloyd]
use std::time::Instant;

use burn_tensor::{Device, Tensor};
use emeans_gpu::lloyd::Lloyd;
use emeans_gpu::{tensor_from_slice, Emeans, Precision};
use ndarray::Array2;
use ndarray_npy::read_npy;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use rand_pcg::Pcg64Mcg;

struct Args {
    data: String,
    k: usize,
    epochs: f64,
    seed: u64,
    spherical: bool,
    algo: String,
    precision: Precision,
    revival: Option<f64>,
    profile: usize,
}

fn parse() -> Result<Args, String> {
    let mut args = Args {
        data: String::new(),
        k: 50,
        epochs: 5.0,
        seed: 42,
        spherical: false,
        algo: "emeans".into(),
        precision: Precision::F32,
        revival: None,
        profile: 0,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--data" => args.data = value()?,
            "--k" => args.k = value()?.parse().map_err(|e| format!("{e}"))?,
            "--epochs" => args.epochs = value()?.parse().map_err(|e| format!("{e}"))?,
            "--seed" => args.seed = value()?.parse().map_err(|e| format!("{e}"))?,
            "--algo" => args.algo = value()?,
            "--spherical" => args.spherical = true,
            "--profile" => args.profile = value()?.parse().map_err(|e| format!("{e}"))?,
            "--revival" => {
                args.revival = match value()?.as_str() {
                    "off" => Some(0.0),
                    "mass" => Some(0.1),
                    _ => None,
                }
            }
            "--precision" => {
                args.precision = match value()?.as_str() {
                    "bf16" => Precision::Bf16,
                    "f16" => Precision::F16,
                    _ => Precision::F32,
                }
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    Ok(args)
}

fn device() -> (Device, &'static str) {
    #[cfg(feature = "cuda")]
    return (Device::cuda(0), "cuda");
    #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
    return (Device::wgpu(burn_tensor::DeviceKind::DefaultDevice), "wgpu");
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    (Device::flex(), "flex")
}

fn synthetic(n: usize, d: usize, centers: usize, spherical: bool, seed: u64) -> Vec<f32> {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let means: Vec<f32> = (0..centers * d)
        .map(|_| 3.0 * rng.sample::<f32, _>(StandardNormal))
        .collect();
    let mut out = Vec::with_capacity(n * d);
    for _ in 0..n {
        let c = rng.random_range(0..centers);
        let start = out.len();
        out.extend((0..d).map(|j| means[c * d + j] + rng.sample::<f32, _>(StandardNormal)));
        if spherical {
            let norm = out[start..]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt()
                .max(1e-12);
            out[start..].iter_mut().for_each(|v| *v /= norm);
        }
    }
    out
}

fn load(data: &str, spherical: bool, seed: u64) -> Result<(Vec<f32>, usize), String> {
    if let Some(spec) = data.strip_prefix("synthetic:") {
        let parts: Vec<usize> = spec
            .split(':')
            .map(|p| p.parse().map_err(|e| format!("{e}")))
            .collect::<Result<_, _>>()?;
        let [n, d, centers] = parts[..] else {
            return Err("synthetic:N:D:C".into());
        };
        return Ok((synthetic(n, d, centers, spherical, seed), d));
    }
    let x: Array2<f32> = read_npy(data).map_err(|e| format!("{e}"))?;
    let d = x.ncols();
    let mut flat: Vec<f32> = x.iter().copied().collect();
    if spherical {
        for row in flat.chunks_mut(d) {
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            row.iter_mut().for_each(|v| *v /= norm);
        }
    }
    Ok((flat, d))
}

fn run(args: &Args) -> Result<(), String> {
    let (device, backend) = device();
    let (flat, d) = load(&args.data, args.spherical, args.seed)?;
    #[cfg(feature = "cuda")]
    let flat_host = (args.algo == "ptx").then(|| flat.clone());
    let n = flat.len() / d;
    let start = Instant::now();
    let x: Tensor<2> = tensor_from_slice(&flat, d, &device).map_err(|e| e.to_string())?;
    drop(flat);
    device.sync().map_err(|e| format!("{e:?}"))?;
    let upload = start.elapsed().as_secs_f64();
    println!(
        "backend={backend} algo={} n={n} d={d} k={} epochs={} spherical={} seed={} precision={:?}",
        args.algo, args.k, args.epochs, args.spherical, args.seed, args.precision
    );
    println!("upload_s={upload:.3}");
    let start = Instant::now();
    let (objective, per_epoch, splits) = match args.algo.as_str() {
        "lloyd" => {
            let model = Lloyd {
                spherical: args.spherical,
                seed: args.seed,
                ..Lloyd::new(args.k, args.epochs as usize)
            };
            let trained = model.train(x.clone()).map_err(|e| e.to_string())?;
            device.sync().map_err(|e| format!("{e:?}"))?;
            println!("train_s={:.3}", start.elapsed().as_secs_f64());
            (
                model.objective(&trained, x).map_err(|e| e.to_string())?,
                trained.objectives,
                0,
            )
        }
        #[cfg(feature = "cuda")]
        "ptx" => {
            let model = Emeans::new(d, args.k)
                .nepochs(args.epochs)
                .seed(args.seed)
                .spherical(args.spherical)
                .unused_threshold(args.revival);
            let host = flat_host.as_deref().ok_or("no host rows")?;
            let trained = model.train_ptx(host).map_err(|e| e.to_string())?;
            println!("setup_s={:.3}", trained.setup_seconds);
            println!("train_s={:.3}", trained.train_seconds);
            let p = &trained.phases;
            println!(
                "host_s order={:.4} upload={:.4} capture={:.4} revive={:.4} (wait {:.4}, download {:.4}, apply {:.4}) tail={:.4} graph_device={:.4}",
                p.order, p.upload, p.capture, p.revive, p.revive_wait, p.revive_download, p.revive_apply, p.tail, p.graph
            );
            if args.profile > 0 {
                let profile = model
                    .profile_ptx(host, args.profile)
                    .map_err(|e| e.to_string())?;
                let total: f64 = profile.phases.iter().map(|(_, ms)| ms).sum();
                for (name, ms) in &profile.phases {
                    println!("step_phase {name} {ms:.4} ms");
                }
                println!(
                    "step_phase total {total:.4} ms over {} steps",
                    profile.steps
                );
            }
            println!(
                "batch={} alpha0={:.4}",
                trained.recipe.batch_size, trained.recipe.alpha0
            );
            let centroids =
                tensor_from_slice(&trained.centroids, d, &device).map_err(|e| e.to_string())?;
            let labels = emeans_gpu::data::int_tensor(vec![0], &device);
            let evaluated = emeans_gpu::Trained {
                centroids,
                labels,
                objectives: trained.objectives.clone(),
                n_splits: trained.n_splits,
                recipe: trained.recipe.clone(),
                spherical: trained.spherical,
                block_bytes: 512 << 20,
            };
            (
                evaluated.objective(x).map_err(|e| e.to_string())?,
                trained.objectives.clone(),
                trained.n_splits,
            )
        }
        _ => {
            let model = Emeans::new(d, args.k)
                .nepochs(args.epochs)
                .seed(args.seed)
                .spherical(args.spherical)
                .precision(args.precision)
                .unused_threshold(args.revival);
            let trained = model.train(x.clone()).map_err(|e| e.to_string())?;
            device.sync().map_err(|e| format!("{e:?}"))?;
            println!("train_s={:.3}", start.elapsed().as_secs_f64());
            println!(
                "batch={} alpha0={:.4}",
                trained.recipe.batch_size, trained.recipe.alpha0
            );
            (
                trained.objective(x).map_err(|e| e.to_string())?,
                trained.objectives.clone(),
                trained.n_splits,
            )
        }
    };
    println!("objective={objective:.2}");
    println!("epoch_objectives={per_epoch:?}");
    println!("splits={splits}");
    Ok(())
}

fn main() {
    match parse().and_then(|args| run(&args)) {
        Ok(()) => {}
        Err(message) => {
            eprintln!("error: {message}");
            std::process::exit(2);
        }
    }
}
