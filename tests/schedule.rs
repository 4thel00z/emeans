#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod common;

use emeans_gpu::schedule::{epoch_seed, resolve_recipe, scheduled_alpha, BatchLaw};
use serde_json::Value;

fn fixture() -> Vec<Value> {
    let text = std::fs::read_to_string(common::fixture("schedules.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

#[test]
fn schedule_matches_python_reference() {
    for case in fixture() {
        let n = case["n"].as_u64().unwrap() as usize;
        let d = case["d"].as_u64().unwrap() as usize;
        let k = case["k"].as_u64().unwrap() as usize;
        let nepochs = case["nepochs"].as_f64().unwrap();
        let law = match case["law"].as_str().unwrap() {
            "quality" => BatchLaw::Quality,
            _ => BatchLaw::Throughput,
        };
        assert_eq!(BatchLaw::Auto.resolve(d), law, "auto law at d={d}");
        let recipe = resolve_recipe(n, k, nepochs, BatchLaw::Auto.resolve(d), None, None);
        assert_eq!(
            recipe.batch_size as u64,
            case["batch"].as_u64().unwrap(),
            "batch n={n} k={k}"
        );
        assert!((recipe.alpha0 - case["alpha0"].as_f64().unwrap()).abs() < 1e-12);
        let rows: Vec<u64> = case["epoch_rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(
            recipe
                .epoch_rows
                .iter()
                .map(|&r| r as u64)
                .collect::<Vec<_>>(),
            rows
        );
        let steps: Vec<u64> = case["epoch_steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(
            recipe
                .epoch_steps
                .iter()
                .map(|&r| r as u64)
                .collect::<Vec<_>>(),
            steps
        );
        let alphas = case["alphas"].as_array().unwrap();
        assert_eq!(alphas.len(), recipe.total_steps);
        for (step, expected) in alphas.iter().enumerate() {
            let got = scheduled_alpha(recipe.alpha0, step, recipe.total_steps);
            assert!((got - expected.as_f64().unwrap()).abs() < 1e-12);
        }
        let seeds = case["epoch_seeds"].as_array().unwrap();
        for (epoch, expected) in seeds.iter().enumerate() {
            assert_eq!(epoch_seed(42, epoch as u64), expected.as_u64().unwrap());
        }
    }
}
