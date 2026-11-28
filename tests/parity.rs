#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod common;

use common::{device, load_x, runs};
use emeans_gpu::Emeans;

#[test]
fn final_objective_within_one_percent_of_python() {
    let device = device();
    for run in runs() {
        let name = run["name"].as_str().unwrap();
        let (x, _, d) = load_x(name, &device);
        let k = run["k"].as_u64().unwrap() as usize;
        let spherical = run["spherical"].as_bool().unwrap();
        let model = Emeans::new(d, k).nepochs(5.0).seed(42).spherical(spherical);
        let trained = model.train(x.clone()).unwrap();
        assert_eq!(
            trained.recipe.batch_size as u64,
            run["batch"].as_u64().unwrap()
        );
        let objective = trained.objective(x).unwrap();
        let expected = run["final_objective"].as_f64().unwrap();
        let ratio = objective / expected;
        println!("{name}: rust {objective:.2} python {expected:.2} ratio {ratio:.5} splits {} (python {})",
                 trained.n_splits, run["n_splits"]);
        println!(
            "  epochs rust {:?}\n  epochs py   {:?}",
            trained.objectives, run["obj"]
        );
        assert!((ratio - 1.0).abs() < 0.01, "{name}: ratio {ratio}");
    }
}
