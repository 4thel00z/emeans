#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod common;

use common::{device, load_x};
use emeans_gpu::data::{read_floats, read_ints};
use emeans_gpu::{Emeans, EmeansError};

fn label_counts(labels: Vec<i64>, k: usize) -> Vec<usize> {
    let mut counts = vec![0usize; k];
    labels
        .iter()
        .filter(|&&l| l >= 0)
        .for_each(|&l| counts[l as usize] += 1);
    counts
}

#[test]
fn no_empty_clusters_after_training() {
    let device = device();
    for (name, spherical) in [("sph_small", true), ("l2_small", false), ("l2_lowd", false)] {
        let (x, _, d) = load_x(name, &device);
        let trained = Emeans::new(d, 40)
            .seed(42)
            .spherical(spherical)
            .train(x.clone())
            .unwrap();
        let counts = label_counts(read_ints(trained.labels.clone()).unwrap(), 40);
        assert!(
            counts.iter().all(|&c| c > 0),
            "{name}: empty last-pass cluster {counts:?}"
        );
        let (_, labels) = trained.assign(x).unwrap();
        let final_counts = label_counts(read_ints(labels).unwrap(), 40);
        println!(
            "{name}: splits {} final-assignment empty clusters {}",
            trained.n_splits,
            final_counts.iter().filter(|&&c| c == 0).count()
        );
    }
}

#[test]
fn spherical_centroids_have_unit_norm() {
    let device = device();
    let (x, _, d) = load_x("sph_small", &device);
    let trained = Emeans::new(d, 40).seed(1).spherical(true).train(x).unwrap();
    let norms = read_floats(trained.centroids.powi_scalar(2).sum_dim(1).sqrt()).unwrap();
    assert!(norms.iter().all(|n| (n - 1.0).abs() < 1e-4), "{norms:?}");
}

#[test]
fn same_seed_same_result() {
    let device = device();
    let (x, _, d) = load_x("l2_small", &device);
    let model = Emeans::new(d, 40).seed(7);
    let a = model.train(x.clone()).unwrap();
    let b = model.train(x.clone()).unwrap();
    assert_eq!(
        read_floats(a.centroids).unwrap(),
        read_floats(b.centroids).unwrap()
    );
    assert_eq!(read_ints(a.labels).unwrap(), read_ints(b.labels).unwrap());
    assert_eq!(a.objectives, b.objectives);
    let c = Emeans::new(d, 40).seed(8).train(x).unwrap();
    assert_ne!(a.objectives, c.objectives);
}

#[test]
fn rejects_bad_shapes() {
    let device = device();
    let (x, n, d) = load_x("l2_lowd", &device);
    assert!(matches!(
        Emeans::new(d, n + 1).train(x.clone()),
        Err(EmeansError::TooManyClusters { .. })
    ));
    assert!(matches!(
        Emeans::new(d + 1, 4).train(x.clone()),
        Err(EmeansError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        Emeans::new(d, 0).train(x.clone()),
        Err(EmeansError::InvalidParameter { .. })
    ));
    assert!(matches!(
        Emeans::new(d, 50).block_bytes(8).train(x),
        Err(EmeansError::BlockTooSmall { .. })
    ));
}

#[test]
fn non_finite_input_is_reported_behind_the_flag() {
    let device = device();
    let mut values = vec![0.5f32; 64 * 4];
    values[10] = f32::NAN;
    let x = emeans_gpu::tensor_from_slice(&values, 4, &device).unwrap();
    assert!(matches!(
        Emeans::new(4, 2).check_finite(true).train(x),
        Err(EmeansError::NonFinite)
    ));
}

#[test]
fn ragged_buffer_is_rejected() {
    assert!(matches!(
        emeans_gpu::tensor_from_slice(&[1.0; 7], 4, &device()),
        Err(EmeansError::RaggedBuffer { .. })
    ));
}

#[test]
fn variants_train_without_error() {
    let device = device();
    let (x, n, d) = load_x("l2_small", &device);
    let mass = Emeans::new(d, 40)
        .unused_threshold(Some(0.1))
        .train(x.clone())
        .unwrap();
    assert_eq!(mass.objectives.len(), 5);
    let off = Emeans::new(d, 40)
        .unused_threshold(Some(0.0))
        .train(x.clone())
        .unwrap();
    assert_eq!(off.n_splits, 0);
    let fractional = Emeans::new(d, 40).nepochs(1.4).train(x.clone()).unwrap();
    assert_eq!(fractional.objectives.len(), 2);
    let capped = Emeans::new(d, 40)
        .max_points_per_centroid(50)
        .train(x.clone())
        .unwrap();
    let labels = read_ints(capped.labels).unwrap();
    assert_eq!(labels.len(), n);
    assert_eq!(labels.iter().filter(|&&l| l >= 0).count(), 40 * 50);
    let identity = Emeans::new(d, n).nepochs(1.0).train(x).unwrap();
    assert_eq!(identity.centroids.dims(), [n, d]);
}

#[test]
fn small_blocks_match_one_block() {
    let device = device();
    let (x, _, d) = load_x("l2_small", &device);
    let big = Emeans::new(d, 40).seed(3).train(x.clone()).unwrap();
    let small = Emeans::new(d, 40)
        .seed(3)
        .block_bytes(40 * 16 * 100)
        .train(x)
        .unwrap();
    for (a, b) in big.objectives.iter().zip(&small.objectives) {
        assert!((a - b).abs() / a < 1e-4, "{a} {b}");
    }
}

#[test]
#[cfg(any(feature = "cuda", not(feature = "wgpu")))]
fn reduced_precision_stays_close_to_f32() {
    let device = device();
    let (x, _, d) = load_x("sph_small", &device);
    let full = Emeans::new(d, 40)
        .seed(42)
        .spherical(true)
        .train(x.clone())
        .unwrap();
    let reference = full.objective(x.clone()).unwrap();
    for precision in [emeans_gpu::Precision::Bf16, emeans_gpu::Precision::F16] {
        let trained = Emeans::new(d, 40)
            .seed(42)
            .spherical(true)
            .precision(precision)
            .train(x.clone())
            .unwrap();
        let objective = trained.objective(x.clone()).unwrap();
        println!("{precision:?}: {objective:.2} vs f32 {reference:.2}");
        assert!(
            (objective / reference - 1.0).abs() < 0.02,
            "{precision:?} {objective} {reference}"
        );
    }
}
