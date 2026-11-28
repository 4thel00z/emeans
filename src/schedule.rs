use std::f64::consts::PI;

pub const ALPHA_MIN_FACTOR: f64 = 0.1;
pub const CHECK_UNUSED_EVERY: usize = 5;
pub const INIT_USAGE: f32 = 1.0 / 65536.0;
pub const UNUSED_THRESHOLD: f64 = 0.1;
pub const REMOVAL_THRESHOLD: f64 = 0.3;
pub const SPLIT_GAIN: f64 = 2.0 / PI;
pub const AUTO_QUALITY_MAX_D: usize = 16;

const THROUGHPUT_LAW: (f64, f64, f64, f64) = (0.035134, 0.134749, 0.876473, 0.813344);
const QUALITY_LAW: (f64, f64, f64, f64) = (0.00439175, 0.134749, 0.876473, 0.813344);
const ALPHA_LAW: (f64, f64, f64, f64, f64) = (0.8244, -0.4617, 0.9003, -0.4498, -0.1057);

/// Batch-size law selector. `Auto` picks `Quality` at d <= 16 and `Throughput` above.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchLaw {
    Auto,
    Throughput,
    Quality,
}

impl BatchLaw {
    /// Resolve `Auto` from the dimension; other laws are returned unchanged.
    pub fn resolve(self, d: usize) -> BatchLaw {
        if self != BatchLaw::Auto {
            return self;
        }
        if d <= AUTO_QUALITY_MAX_D {
            return BatchLaw::Quality;
        }
        BatchLaw::Throughput
    }
}

/// Resolved training plan: batch size, initial step and per-epoch row counts.
#[derive(Clone, Debug, PartialEq)]
pub struct Recipe {
    pub batch_size: usize,
    pub alpha0: f64,
    pub epoch_rows: Vec<usize>,
    pub epoch_steps: Vec<usize>,
    pub total_steps: usize,
}

/// Round a positive value to the nearest power of two.
pub fn round_power_of_two(value: f64) -> usize {
    if value <= 1.0 {
        return 1;
    }
    let low = 2f64.powi(value.log2().floor() as i32);
    let high = 2.0 * low;
    if value / low < high / value {
        return low as usize;
    }
    high as usize
}

/// Initial EMA step for a batch size, clamped to [1e-4, 1].
pub fn step_law(n: usize, k: usize, nepochs: f64, batch_size: usize) -> f64 {
    let (coefficient, k_exp, batch_exp, n_exp, iter_exp) = ALPHA_LAW;
    let alpha0 = coefficient
        * (k as f64).powf(k_exp)
        * (batch_size as f64).powf(batch_exp)
        * (n as f64).powf(n_exp)
        * nepochs.powf(iter_exp);
    alpha0.clamp(1e-4, 1.0)
}

/// Whole passes, a rounded fractional prefix, then the closing pass.
pub fn epoch_rows(n: usize, nepochs: f64) -> Vec<usize> {
    let whole = nepochs.floor() as usize;
    let remainder = ((nepochs - whole as f64) * n as f64).round_ties_even() as usize;
    if whole == 0 {
        return vec![remainder];
    }
    let mut rows = vec![n; whole - 1];
    if remainder > 0 {
        rows.push(remainder);
    }
    rows.push(n);
    rows
}

/// Batch size and initial step from the fitted laws, unless given.
pub fn resolve_recipe(
    n: usize,
    k: usize,
    nepochs: f64,
    law: BatchLaw,
    batch_size: Option<usize>,
    alpha0: Option<f64>,
) -> Recipe {
    let batch_size = match batch_size {
        Some(given) => given.min(n),
        None => law_batch_size(n, k, nepochs, law),
    };
    let alpha0 = alpha0.unwrap_or_else(|| step_law(n, k, nepochs, batch_size));
    let epoch_rows = epoch_rows(n, nepochs);
    let epoch_steps: Vec<usize> = epoch_rows
        .iter()
        .map(|rows| rows.div_ceil(batch_size))
        .collect();
    let total_steps = epoch_steps.iter().sum();
    Recipe {
        batch_size,
        alpha0,
        epoch_rows,
        epoch_steps,
        total_steps,
    }
}

fn law_batch_size(n: usize, k: usize, nepochs: f64, law: BatchLaw) -> usize {
    let throughput = law == BatchLaw::Throughput;
    let (coefficient, k_exp, n_exp, iter_exp) = if throughput {
        THROUGHPUT_LAW
    } else {
        QUALITY_LAW
    };
    let raw =
        coefficient * (k as f64).powf(k_exp) * (n as f64).powf(n_exp) * nepochs.powf(iter_exp);
    let batch = round_power_of_two(raw);
    let capped = match throughput {
        true => batch.min(round_power_of_two(n as f64 / 2.0)),
        false => batch.min(n / 2),
    };
    capped.clamp(1, n.max(1))
}

/// Reproducible permutation seed of one pass, distinct from the initialization seed.
pub fn epoch_seed(seed: u64, iteration: u64) -> u64 {
    const MODULUS: u128 = 1 << 32;
    let derived = ((seed as u128 * 1_000_003 + iteration as u128) % MODULUS) as u64;
    if derived != seed % (1 << 32) {
        return derived;
    }
    (derived + 0x9E37_79B9) % (1 << 32)
}

/// Cosine-anneal the EMA step towards a tenth of its initial value.
pub fn scheduled_alpha(alpha0: f64, step: usize, total_steps: usize) -> f64 {
    let fraction = step.min(total_steps) as f64 / total_steps.max(1) as f64;
    let cosine = 0.5 * (1.0 + (PI * fraction).cos());
    alpha0 * (ALPHA_MIN_FACTOR + (1.0 - ALPHA_MIN_FACTOR) * cosine)
}
