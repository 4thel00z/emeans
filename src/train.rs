use std::f64::consts::PI;

use burn_tensor::{s, Device, FloatDType, IndexingUpdateOp, Int, Tensor};
use rand::seq::{index, SliceRandom};
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use rand_pcg::Pcg64Mcg;

use crate::assign::{block_rows, Codebook};
use crate::config::{Emeans, Revival};
use crate::data::{int_tensor, read_floats, read_ints};
use crate::error::EmeansError;
use crate::revival::{mass_pairs, removal_pairs, Pairs};
use crate::schedule::{
    epoch_seed, resolve_recipe, scheduled_alpha, Recipe, CHECK_UNUSED_EVERY, INIT_USAGE,
};

const ADD: IndexingUpdateOp = IndexingUpdateOp::Add;

/// Result of a training run.
pub struct Trained {
    /// Final centroids, k x d. Unit rows in spherical mode.
    pub centroids: Tensor<2>,
    /// Labels of the last pass, n entries, -1 for rows the last pass did not visit.
    pub labels: Tensor<1, Int>,
    /// Moving-pass objective per epoch.
    pub objectives: Vec<f64>,
    pub n_splits: usize,
    pub recipe: Recipe,
    pub spherical: bool,
    pub block_bytes: usize,
}

struct Removal {
    usage_axis: Tensor<2>,
    cost: Tensor<1>,
    axes: Tensor<2>,
}

struct Run<'a> {
    cfg: &'a Emeans,
    device: Device,
    x: Tensor<2>,
    centroids: Tensor<2>,
    usage: Tensor<1>,
    removal: Option<Removal>,
    revival: Revival,
    pass_sums: Option<Tensor<2>>,
    pass_counts: Tensor<1>,
    objective: Tensor<1>,
    labels: Tensor<1, Int>,
    split_rng: Pcg64Mcg,
    n_splits: usize,
    block: usize,
}

struct Batch {
    sums: Tensor<2>,
    counts: Tensor<1>,
    axis_stat: Option<Tensor<2>>,
    cost_stat: Option<Tensor<1>>,
}

pub(crate) fn normalize_rows(rows: Tensor<2>) -> Tensor<2> {
    let norm = rows
        .clone()
        .powi_scalar(2)
        .sum_dim(1)
        .sqrt()
        .clamp_min(1e-30);
    rows / norm
}

fn row_mask(k: usize, indices: &[usize], device: &Device) -> Tensor<2> {
    let mut mask = vec![0.0f32; k];
    indices.iter().for_each(|&j| mask[j] = 1.0);
    Tensor::<1>::from_floats(mask.as_slice(), device).reshape([k, 1])
}

fn indices_tensor(indices: &[usize], device: &Device) -> Tensor<1, Int> {
    int_tensor(indices.iter().map(|&j| j as i64).collect(), device)
}

struct Splice {
    keep: Tensor<2>,
    indices: Tensor<1, Int>,
}

impl Splice {
    fn new(k: usize, indices: &[usize], device: &Device) -> Splice {
        Splice {
            keep: row_mask(k, indices, device).neg().add_scalar(1.0),
            indices: indices_tensor(indices, device),
        }
    }

    fn rows(&self, table: Tensor<2>, rows: Tensor<2>) -> Tensor<2> {
        (table * self.keep.clone()).select_assign(0, self.indices.clone(), rows, ADD)
    }

    fn entries(&self, table: Tensor<1>, values: Tensor<1>) -> Tensor<1> {
        let [k] = table.dims();
        (table * self.keep.clone().reshape([k])).select_assign(0, self.indices.clone(), values, ADD)
    }
}

impl Emeans {
    /// Train on `x` (n x d) and return centroids and last-pass labels.
    pub fn train(&self, x: Tensor<2>) -> Result<Trained, EmeansError> {
        self.validate()?;
        let [n, d] = x.dims();
        if d != self.d {
            return Err(EmeansError::DimensionMismatch {
                expected: self.d,
                got: d,
            });
        }
        if self.k > n {
            return Err(EmeansError::TooManyClusters { k: self.k, n });
        }
        let device = x.device();
        let block = block_rows(self.k, self.block_bytes, n)?;
        if self.check_finite {
            check_finite(&x, block)?;
        }
        let mut rng = Pcg64Mcg::seed_from_u64(self.seed);
        let subset = self.training_subset(n, &mut rng);
        let Some(keep) = subset else {
            return self
                .train_rows(x, &mut rng, block)
                .map(|(trained, _)| trained);
        };
        let rows = x.select(0, indices_tensor(&keep, &device));
        let (mut trained, sampled) = self.train_rows(rows, &mut rng, block)?;
        let shifted = sampled.add_scalar(1);
        let full = Tensor::<1, Int>::zeros([n], &device).select_assign(
            0,
            indices_tensor(&keep, &device),
            shifted,
            ADD,
        );
        trained.labels = full.sub_scalar(1);
        Ok(trained)
    }

    pub(crate) fn training_subset(&self, n: usize, rng: &mut Pcg64Mcg) -> Option<Vec<usize>> {
        let limit = self.max_points_per_centroid? * self.k;
        if n <= limit {
            return None;
        }
        let mut keep = index::sample(rng, n, limit).into_vec();
        keep.sort_unstable();
        Some(keep)
    }

    fn train_rows(
        &self,
        x: Tensor<2>,
        rng: &mut Pcg64Mcg,
        block: usize,
    ) -> Result<(Trained, Tensor<1, Int>), EmeansError> {
        let [n, d] = x.dims();
        let device = x.device();
        let law = self.batch_law.resolve(d);
        let recipe = resolve_recipe(n, self.k, self.nepochs, law, self.batch_size, self.alpha0);
        let initial = self.initial_centroids(&x, rng, &device);
        let revival = self.revival();
        let mut run = Run {
            cfg: self,
            device: device.clone(),
            centroids: if self.spherical {
                normalize_rows(initial)
            } else {
                initial
            },
            usage: Tensor::full([self.k], INIT_USAGE, &device),
            removal: None,
            revival,
            pass_sums: None,
            pass_counts: Tensor::zeros([self.k], &device),
            objective: Tensor::zeros([1], &device),
            labels: Tensor::zeros([n], &device),
            split_rng: Pcg64Mcg::seed_from_u64(self.seed),
            n_splits: 0,
            block: block.min(recipe.batch_size.max(1)),
            x: x.cast(self.precision.dtype()),
        };
        if revival != Revival::Off {
            run.removal = Some(run.initial_removal());
        }
        let objectives = run.run_epochs(&recipe)?;
        let centroids = run.closing_centroids();
        let labels = run.labels.clone().sub_scalar(1);
        let trained = Trained {
            centroids,
            labels: labels.clone(),
            objectives,
            n_splits: run.n_splits,
            recipe,
            spherical: self.spherical,
            block_bytes: self.block_bytes,
        };
        Ok((trained, labels))
    }

    fn initial_centroids(&self, x: &Tensor<2>, rng: &mut Pcg64Mcg, device: &Device) -> Tensor<2> {
        let [n, _] = x.dims();
        if n == self.k {
            return x.clone();
        }
        let chosen = index::sample(rng, n, self.k).into_vec();
        x.clone().select(0, indices_tensor(&chosen, device))
    }
}

fn check_finite(x: &Tensor<2>, block: usize) -> Result<(), EmeansError> {
    let [n, _] = x.dims();
    for begin in (0..n).step_by(block.max(1)) {
        let rows = x.clone().slice(s![begin..(begin + block).min(n)]);
        let bad = rows.clone().is_nan().int().sum() + rows.is_inf().int().sum();
        let count = read_ints(bad)?;
        if count.first().copied().unwrap_or(0) != 0 {
            return Err(EmeansError::NonFinite);
        }
    }
    Ok(())
}

impl Run<'_> {
    fn k(&self) -> usize {
        self.cfg.k
    }

    fn d(&self) -> usize {
        self.cfg.d
    }

    fn initial_removal(&mut self) -> Removal {
        let (k, d) = (self.k(), self.d());
        let normal: Vec<f32> = (0..k * d)
            .map(|_| StandardNormal.sample(&mut self.split_rng))
            .collect();
        let axes = Tensor::<1>::from_floats(normal.as_slice(), &self.device).reshape([k, d]);
        Removal {
            usage_axis: Tensor::zeros([k, d], &self.device),
            cost: Tensor::zeros([k], &self.device),
            axes: normalize_rows(axes),
        }
    }

    fn readout(&self) -> Tensor<2> {
        match self.cfg.spherical {
            true => normalize_rows(self.centroids.clone()),
            false => self.centroids.clone(),
        }
    }

    fn run_epochs(&mut self, recipe: &Recipe) -> Result<Vec<f64>, EmeansError> {
        let [n, _] = self.x.dims();
        let epochs = recipe.epoch_rows.len();
        let mut objectives = Vec::with_capacity(epochs);
        let mut step = 0usize;
        for (epoch, &rows) in recipe.epoch_rows.iter().enumerate() {
            let last = epoch + 1 == epochs;
            self.pass_counts = Tensor::zeros([self.k()], &self.device);
            self.objective = Tensor::zeros([1], &self.device);
            self.pass_sums = last.then(|| Tensor::zeros([self.k(), self.d()], &self.device));
            let mut order: Vec<i64> = (0..n as i64).collect();
            order.shuffle(&mut Pcg64Mcg::seed_from_u64(epoch_seed(
                self.cfg.seed,
                epoch as u64,
            )));
            let order = int_tensor(order, &self.device);
            for begin in (0..rows).step_by(recipe.batch_size) {
                let end = (begin + recipe.batch_size).min(rows);
                let alpha = scheduled_alpha(recipe.alpha0, step, recipe.total_steps);
                let batch = self.accumulate(order.clone().slice(s![begin..end]), last)?;
                self.apply(batch, alpha as f32, (1.0 - alpha) as f32);
                step += 1;
                if step % CHECK_UNUSED_EVERY == 0 {
                    self.revive()?;
                }
            }
            let value = read_floats(self.objective.clone())?;
            objectives.push(f64::from(value.first().copied().unwrap_or(f32::NAN)));
        }
        Ok(objectives)
    }

    fn accumulate(&mut self, ids: Tensor<1, Int>, capture: bool) -> Result<Batch, EmeansError> {
        let [b] = ids.dims();
        let (k, d) = (self.k(), self.d());
        let spherical = self.cfg.spherical;
        let book = Codebook::new(self.readout(), spherical, self.cfg.precision.dtype());
        let cost_based = self.revival == Revival::Cost;
        let mut sums = Tensor::<2>::zeros([k, d], &self.device);
        let mut counts = Tensor::<1>::zeros([k], &self.device);
        let mut axis_stat = self
            .removal
            .as_ref()
            .map(|_| Tensor::<2>::zeros([k, d], &self.device));
        let mut cost_stat = self
            .removal
            .as_ref()
            .map(|_| Tensor::<1>::zeros([k], &self.device));
        for begin in (0..b).step_by(self.block) {
            let end = (begin + self.block).min(b);
            let block_ids = ids.clone().slice(s![begin..end]);
            let stored = self.x.clone().select(0, block_ids.clone());
            let rows = stored.clone().cast(FloatDType::F32);
            let assigned = book.assign(rows.clone(), stored, cost_based);
            let r = end - begin;
            let labels = assigned.labels.clone();
            let member = book.one_hot(labels.clone());
            counts = counts + member.clone().sum_dim(0).reshape([k]);
            let member = member.transpose();
            sums = sums + member.clone().matmul(rows.clone());
            if let (Some(removal), Some(axis), Some(cost)) =
                (self.removal.as_ref(), axis_stat.take(), cost_stat.take())
            {
                let y = rows - book.readout.clone().select(0, labels.clone());
                let p = (y.clone() * removal.axes.clone().select(0, labels.clone())).sum_dim(1);
                let margin = match assigned.second.as_ref() {
                    Some(second) => {
                        (second.clone() - assigned.distance.clone()).nan_to_num_or_zero()
                    }
                    None => Tensor::zeros([r], &self.device),
                };
                axis_stat = Some(axis + member.matmul(y * p));
                cost_stat = Some(cost.select_assign(0, labels.clone(), margin, ADD));
            }
            let mut total = assigned.distance.sum();
            if spherical {
                total = total.add_scalar(2.0 * r as f32);
            }
            self.objective = self.objective.clone() + total;
            if capture {
                self.labels =
                    self.labels
                        .clone()
                        .select_assign(0, block_ids, labels.add_scalar(1), ADD);
            }
        }
        Ok(Batch {
            sums,
            counts,
            axis_stat,
            cost_stat,
        })
    }

    fn apply(&mut self, batch: Batch, alpha: f32, decay: f32) {
        let k = self.k();
        let Batch {
            sums,
            counts,
            axis_stat,
            cost_stat,
        } = batch;
        self.pass_counts = self.pass_counts.clone() + counts.clone();
        if let Some(pass) = self.pass_sums.take() {
            self.pass_sums = Some(pass + sums.clone());
        }
        if let (Some(removal), Some(axis), Some(cost)) =
            (self.removal.as_mut(), axis_stat, cost_stat)
        {
            let stat = removal.usage_axis.clone().mul_scalar(decay) + axis.mul_scalar(alpha);
            removal.cost = removal.cost.clone().mul_scalar(decay) + cost.mul_scalar(alpha);
            let norm = stat.clone().powi_scalar(2).sum_dim(1).sqrt();
            let positive = norm.clone().greater_elem(0.0);
            let unit = stat.clone() / norm.clamp_min(1e-30);
            removal.axes = removal
                .axes
                .clone()
                .mask_where(positive.expand([k, self.cfg.d]), unit);
            removal.usage_axis = stat;
        }
        let touched = counts.clone().greater_elem(0.0);
        let untouched = touched.clone().bool_not();
        let safe = counts.clone().mask_fill(untouched.clone(), 1.0);
        let mean = sums / safe.reshape([k, 1]);
        let decayed = self.usage.clone().mul_scalar(decay);
        let mass = decayed.clone() + counts.clone().mul_scalar(alpha);
        let weight = counts.mul_scalar(alpha) / mass.clone().mask_fill(untouched, 1.0);
        let moved =
            self.centroids.clone() + (mean - self.centroids.clone()) * weight.reshape([k, 1]);
        self.centroids = self.centroids.clone().mask_where(
            touched.clone().reshape([k, 1]).expand([k, self.cfg.d]),
            moved,
        );
        self.usage = decayed.mask_where(touched, mass);
    }

    fn revive(&mut self) -> Result<(), EmeansError> {
        let Some(removal) = self.removal.as_ref() else {
            return Ok(());
        };
        let k = self.k();
        let norm = removal
            .usage_axis
            .clone()
            .powi_scalar(2)
            .sum_dim(1)
            .sqrt()
            .reshape([k]);
        let packed = read_floats(Tensor::cat(
            vec![removal.cost.clone(), self.usage.clone(), norm],
            0,
        ))?;
        let cost = to_f64(packed[..k].to_vec());
        let usage = to_f64(packed[k..2 * k].to_vec());
        let norm = to_f64(packed[2 * k..].to_vec());
        let pairs = match self.revival {
            Revival::Off => return Ok(()),
            Revival::Cost => removal_pairs(&cost, &usage, &norm),
            Revival::Mass(threshold) => mass_pairs(&usage, threshold, &mut self.split_rng),
        };
        if pairs.donors.is_empty() {
            return Ok(());
        }
        self.split(&pairs, &usage, &norm)
    }

    fn split(
        &mut self,
        pairs: &Pairs,
        usage_host: &[f64],
        norm_host: &[f64],
    ) -> Result<(), EmeansError> {
        let Some(removal) = self.removal.take() else {
            return Ok(());
        };
        let m = pairs.donors.len();
        let device = self.device.clone();
        let spread: Vec<f32> = pairs
            .donors
            .iter()
            .map(|&j| {
                let valid = norm_host[j] > 0.0 && usage_host[j] > 0.0 && norm_host[j].is_finite();
                match valid {
                    true => (2.0 * norm_host[j] / (PI * usage_host[j])).sqrt() as f32,
                    false => 0.0,
                }
            })
            .collect();
        let collapsed: Vec<f32> = spread
            .iter()
            .map(|&s| f32::from(u8::from(s == 0.0)))
            .collect();
        let donor_ids = indices_tensor(&pairs.donors, &device);
        let axes = removal.axes.clone().select(0, donor_ids.clone());
        let offset =
            axes.clone() * Tensor::<1>::from_floats(spread.as_slice(), &device).reshape([m, 1]);
        let donor = self.centroids.clone().select(0, donor_ids.clone());
        let first = donor.clone().slice([0..m, 0..1]);
        let nudge = Tensor::<1>::from_floats(collapsed.as_slice(), &device).reshape([m, 1])
            * (first.abs().add_scalar(1.0).mul_scalar(1e-6));
        let nudge = Tensor::cat(vec![nudge, Tensor::zeros([m, self.d() - 1], &device)], 1);
        let low = donor.clone() - offset.clone();
        let high = donor + offset + nudge;
        let both: Vec<usize> = pairs.donors.iter().chain(&pairs.victims).copied().collect();
        let all = Splice::new(self.k(), &both, &device);
        let victims = Splice::new(self.k(), &pairs.victims, &device);
        self.centroids = all.rows(self.centroids.clone(), Tensor::cat(vec![low, high], 0));
        let half = self
            .usage
            .clone()
            .select(0, donor_ids.clone())
            .mul_scalar(0.5);
        self.usage = all.entries(self.usage.clone(), Tensor::cat(vec![half.clone(), half], 0));
        let half_axis = removal
            .usage_axis
            .clone()
            .select(0, donor_ids.clone())
            .mul_scalar(0.5);
        let half_cost = removal
            .cost
            .clone()
            .select(0, donor_ids.clone())
            .mul_scalar(0.5);
        let usage_axis = all.rows(
            removal.usage_axis,
            Tensor::cat(vec![half_axis.clone(), half_axis], 0),
        );
        let cost = all.entries(
            removal.cost,
            Tensor::cat(vec![half_cost.clone(), half_cost], 0),
        );
        let axes = victims.rows(removal.axes, axes);
        self.removal = Some(Removal {
            usage_axis,
            cost,
            axes,
        });
        if self.revival == Revival::Cost {
            if let Some(pass) = self.pass_sums.take() {
                let zeros = Tensor::<2>::zeros([2 * m, self.d()], &device);
                self.pass_sums = Some(all.rows(pass, zeros));
                self.pass_counts =
                    all.entries(self.pass_counts.clone(), Tensor::zeros([2 * m], &device));
            }
        }
        self.n_splits += m;
        Ok(())
    }

    fn closing_centroids(&self) -> Tensor<2> {
        let k = self.k();
        let Some(sums) = self.pass_sums.clone() else {
            return self.readout();
        };
        let touched = self.pass_counts.clone().greater_elem(0.0);
        let safe = self
            .pass_counts
            .clone()
            .mask_fill(touched.clone().bool_not(), 1.0);
        let mean = sums / safe.reshape([k, 1]);
        let closed = self
            .centroids
            .clone()
            .mask_where(touched.reshape([k, 1]).expand([k, self.cfg.d]), mean);
        match self.cfg.spherical {
            true => normalize_rows(closed),
            false => closed,
        }
    }
}

fn to_f64(values: Vec<f32>) -> Vec<f64> {
    values.into_iter().map(f64::from).collect()
}

trait ZeroNan {
    fn nan_to_num_or_zero(self) -> Self;
}

impl ZeroNan for Tensor<1> {
    fn nan_to_num_or_zero(self) -> Self {
        let bad = self.clone().is_nan().bool_or(self.clone().is_inf());
        self.mask_fill(bad, 0.0)
    }
}
