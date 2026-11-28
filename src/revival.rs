use rand::Rng;

use crate::schedule::{REMOVAL_THRESHOLD, SPLIT_GAIN};

/// Donor and victim centroids of one revival check, as parallel index lists.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pairs {
    pub donors: Vec<usize>,
    pub victims: Vec<usize>,
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    (sorted[(n - 1) / 2] + sorted[n / 2]) / 2.0
}

/// Cost-based revival: centroids cheap to remove are moved to split the longest donors.
///
/// `removal` is the EMA of d2 - d1 per centroid, `usage` the EMA mass, `axis_norm` the norm of
/// the donor's principal-axis statistic. A pair moves only while the donor's split gain
/// exceeds the victim's removal cost, in order, stopping at the first unpaid pair.
pub fn removal_pairs(removal: &[f64], usage: &[f64], axis_norm: &[f64]) -> Pairs {
    if removal.is_empty() {
        return Pairs::default();
    }
    let cutoff = REMOVAL_THRESHOLD * median(removal);
    let mut victims: Vec<usize> = (0..removal.len())
        .filter(|&j| removal[j] <= 0.0 || removal[j] < cutoff)
        .collect();
    if victims.is_empty() {
        return Pairs::default();
    }
    victims.sort_by(|&a, &b| removal[a].total_cmp(&removal[b]));
    let mut taken = vec![false; removal.len()];
    victims.iter().for_each(|&j| taken[j] = true);
    let mut donors: Vec<usize> = (0..usage.len())
        .filter(|&j| usage[j] > 0.0 && !taken[j])
        .collect();
    let norm32 = |j: usize| axis_norm[j] as f32;
    donors.sort_by(|&a, &b| norm32(b).total_cmp(&norm32(a)));
    let paired = victims.len().min(donors.len());
    let paying = (0..paired)
        .take_while(|&i| {
            let cost = removal[victims[i]];
            cost <= 0.0 || SPLIT_GAIN * f64::from(norm32(donors[i])) > cost
        })
        .count();
    donors.truncate(paying);
    victims.truncate(paying);
    Pairs { donors, victims }
}

/// Mass-based revival: clusters below `threshold` of the mean mass are re-seeded by splitting
/// donors sampled without replacement in proportion to their usage.
pub fn mass_pairs<R: Rng>(usage: &[f64], threshold: f64, rng: &mut R) -> Pairs {
    let k = usage.len();
    let cutoff = usage.iter().sum::<f64>() * threshold / k as f64;
    let unused: Vec<usize> = (0..k).filter(|&j| usage[j] < cutoff).collect();
    let mut keyed: Vec<(usize, f64)> = (0..k)
        .filter(|&j| usage[j] >= cutoff && usage[j] > 0.0)
        .map(|j| {
            let uniform: f64 = rng.random::<f64>().max(f64::MIN_POSITIVE);
            (j, usage[j].ln() - (-uniform.ln()).ln())
        })
        .collect();
    let count = unused.len().min(keyed.len());
    if count == 0 {
        return Pairs::default();
    }
    keyed.sort_by(|a, b| b.1.total_cmp(&a.1));
    Pairs {
        donors: keyed.iter().take(count).map(|&(j, _)| j).collect(),
        victims: unused.into_iter().take(count).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removal_pairs_orders_victims_by_cost_and_donors_by_axis_norm() {
        let removal = [5.0, 0.0, 9.0, -1.0, 7.0, 8.0];
        let usage = [1.0; 6];
        let axis_norm = [3.0, 0.5, 9.0, 0.1, 6.0, 2.0];
        let pairs = removal_pairs(&removal, &usage, &axis_norm);
        assert_eq!(pairs.victims, vec![3, 1]);
        assert_eq!(pairs.donors, vec![2, 4]);
    }

    #[test]
    fn removal_pairs_stops_at_first_unpaid_pair() {
        let removal = [
            0.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 50.0, 5.0,
        ];
        let usage = [1.0; 10];
        let axis_norm = [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let pairs = removal_pairs(&removal, &usage, &axis_norm);
        assert_eq!(pairs.victims, vec![0]);
    }
}
