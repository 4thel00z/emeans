#![cfg(feature = "cuda")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod common;

use common::{load_rows, runs};
use emeans_gpu::{tensor_from_slice, Emeans, Trained};

fn final_objective(host: &emeans_gpu::cuda::PtxTrained, rows: &[f32], d: usize, k: usize) -> f64 {
    let device = common::device();
    let centroids = tensor_from_slice(&host.centroids, d, &device).unwrap();
    let labels = emeans_gpu::data::int_tensor(vec![0], &device);
    let trained = Trained {
        centroids,
        labels,
        objectives: host.objectives.clone(),
        n_splits: host.n_splits,
        recipe: host.recipe.clone(),
        spherical: host.spherical,
        block_bytes: 512 << 20,
    };
    let _ = k;
    trained
        .objective(tensor_from_slice(rows, d, &device).unwrap())
        .unwrap()
}

#[test]
fn ptx_final_objective_within_one_percent_of_python() {
    for run in runs() {
        let name = run["name"].as_str().unwrap();
        let (rows, _, d) = load_rows(name);
        let k = run["k"].as_u64().unwrap() as usize;
        let spherical = run["spherical"].as_bool().unwrap();
        let model = Emeans::new(d, k).nepochs(5.0).seed(42).spherical(spherical);
        let trained = model.train_ptx(&rows).unwrap();
        assert_eq!(
            trained.recipe.batch_size as u64,
            run["batch"].as_u64().unwrap()
        );
        let objective = final_objective(&trained, &rows, d, k);
        let expected = run["final_objective"].as_f64().unwrap();
        let ratio = objective / expected;
        println!("{name}: ptx {objective:.2} python {expected:.2} ratio {ratio:.5} splits {} (python {})", trained.n_splits, run["n_splits"]);
        println!(
            "  epochs ptx {:?}\n  epochs py  {:?}",
            trained.objectives, run["obj"]
        );
        assert!((ratio - 1.0).abs() < 0.01, "{name}: ratio {ratio}");
    }
}

#[test]
fn ptx_same_seed_same_result_bitwise() {
    let (rows, _, d) = load_rows("l2_small");
    let model = Emeans::new(d, 40).seed(7);
    let a = model.train_ptx(&rows).unwrap();
    let b = model.train_ptx(&rows).unwrap();
    assert_eq!(a.centroids, b.centroids);
    assert_eq!(a.labels, b.labels);
    assert_eq!(a.objectives, b.objectives);
    let c = Emeans::new(d, 40).seed(8).train_ptx(&rows).unwrap();
    assert_ne!(a.objectives, c.objectives);
}

#[test]
fn ptx_properties_hold() {
    for (name, spherical) in [("sph_small", true), ("l2_small", false), ("l2_lowd", false)] {
        let (rows, n, d) = load_rows(name);
        let trained = Emeans::new(d, 40)
            .seed(42)
            .spherical(spherical)
            .train_ptx(&rows)
            .unwrap();
        let mut counts = vec![0usize; 40];
        trained
            .labels
            .iter()
            .filter(|&&l| l >= 0)
            .for_each(|&l| counts[l as usize] += 1);
        assert!(
            counts.iter().all(|&c| c > 0),
            "{name}: empty last-pass cluster {counts:?}"
        );
        assert_eq!(trained.labels.len(), n);
        if spherical {
            for row in trained.centroids.chunks(d) {
                let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
                assert!((norm - 1.0).abs() < 1e-4, "{norm}");
            }
        }
        assert!(trained.centroids.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn ptx_variants_train() {
    let (rows, n, d) = load_rows("l2_small");
    let mass = Emeans::new(d, 40)
        .unused_threshold(Some(0.1))
        .train_ptx(&rows)
        .unwrap();
    assert_eq!(mass.objectives.len(), 5);
    let off = Emeans::new(d, 40)
        .unused_threshold(Some(0.0))
        .train_ptx(&rows)
        .unwrap();
    assert_eq!(off.n_splits, 0);
    let fractional = Emeans::new(d, 40).nepochs(1.4).train_ptx(&rows).unwrap();
    assert_eq!(fractional.objectives.len(), 2);
    let capped = Emeans::new(d, 40)
        .max_points_per_centroid(50)
        .train_ptx(&rows)
        .unwrap();
    assert_eq!(capped.labels.len(), n);
    assert_eq!(capped.labels.iter().filter(|&&l| l >= 0).count(), 40 * 50);
    let identity = Emeans::new(d, n).nepochs(1.0).train_ptx(&rows).unwrap();
    assert_eq!(identity.centroids.len(), n * d);
    assert!(matches!(
        Emeans::new(d, n + 1).train_ptx(&rows),
        Err(emeans_gpu::EmeansError::TooManyClusters { .. })
    ));
    assert!(matches!(
        Emeans::new(d, 4).train_ptx(&rows[..rows.len() - 1]),
        Err(emeans_gpu::EmeansError::RaggedBuffer { .. })
    ));
}

fn blobs(n: usize, d: usize, centers: usize, seed: u64, spherical: bool) -> Vec<f32> {
    use rand::{Rng, SeedableRng};
    let mut rng = rand_pcg::Pcg64Mcg::seed_from_u64(seed);
    let means: Vec<f32> = (0..centers * d)
        .map(|_| 3.0 * (rng.random::<f32>() - 0.5))
        .collect();
    let mut rows = Vec::with_capacity(n * d);
    for _ in 0..n {
        let c = rng.random_range(0..centers);
        rows.extend((0..d).map(|j| means[c * d + j] + (rng.random::<f32>() - 0.5)));
    }
    if spherical {
        for row in rows.chunks_mut(d) {
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            row.iter_mut().for_each(|v| *v /= norm);
        }
    }
    rows
}

#[test]
fn ptx_matches_burn_path_at_wide_dimensions() {
    let device = common::device();
    for (d, k, spherical) in [
        (300usize, 20usize, false),
        (300, 20, true),
        (1024, 30, true),
        (1000, 17, false),
    ] {
        let rows = blobs(6000, d, 25, 5, spherical);
        let model = Emeans::new(d, k).nepochs(5.0).seed(42).spherical(spherical);
        let ptx = model.train_ptx(&rows).unwrap();
        let burn = model
            .train(tensor_from_slice(&rows, d, &device).unwrap())
            .unwrap();
        let x = tensor_from_slice(&rows, d, &device).unwrap();
        let burn_objective = burn.objective(x).unwrap();
        let ptx_objective = final_objective(&ptx, &rows, d, k);
        let ratio = ptx_objective / burn_objective;
        println!("d={d} k={k} spherical={spherical}: ptx {ptx_objective:.3} burn {burn_objective:.3} ratio {ratio:.5} splits {} vs {}", ptx.n_splits, burn.n_splits);
        assert!((ratio - 1.0).abs() < 0.02, "d={d}: ratio {ratio}");
    }
}
