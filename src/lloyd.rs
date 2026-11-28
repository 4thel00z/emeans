use burn_tensor::{s, FloatDType, IndexingUpdateOp, Tensor};
use rand::seq::index;
use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;

use crate::assign::{block_rows, Codebook};
use crate::data::{int_tensor, read_floats};
use crate::error::EmeansError;
use crate::train::normalize_rows;

/// Plain Lloyd k-means on the same tensor path, used as the benchmark baseline.
#[derive(Clone, Debug)]
pub struct Lloyd {
    pub k: usize,
    pub iterations: usize,
    pub seed: u64,
    pub spherical: bool,
    pub block_bytes: usize,
}

/// Lloyd result: centroids and the objective of each iteration's assignment.
pub struct LloydTrained {
    pub centroids: Tensor<2>,
    pub objectives: Vec<f64>,
}

impl Lloyd {
    pub fn new(k: usize, iterations: usize) -> Lloyd {
        Lloyd {
            k,
            iterations,
            seed: 1234,
            spherical: false,
            block_bytes: 512 << 20,
        }
    }

    pub fn train(&self, x: Tensor<2>) -> Result<LloydTrained, EmeansError> {
        let [n, d] = x.dims();
        if self.k > n {
            return Err(EmeansError::TooManyClusters { k: self.k, n });
        }
        let device = x.device();
        let block = block_rows(self.k, self.block_bytes, n)?;
        let mut rng = Pcg64Mcg::seed_from_u64(self.seed);
        let chosen: Vec<i64> = index::sample(&mut rng, n, self.k)
            .into_iter()
            .map(|j| j as i64)
            .collect();
        let mut centroids = x.clone().select(0, int_tensor(chosen, &device));
        let mut objectives = Vec::with_capacity(self.iterations);
        for _ in 0..self.iterations {
            let book = Codebook::new(centroids.clone(), self.spherical, FloatDType::F32);
            let mut sums = Tensor::<2>::zeros([self.k, d], &device);
            let mut counts = Tensor::<1>::zeros([self.k], &device);
            let mut total = Tensor::<1>::zeros([1], &device);
            for begin in (0..n).step_by(block) {
                let end = (begin + block).min(n);
                let rows = x.clone().slice(s![begin..end]);
                let assigned = book.assign(rows.clone(), rows.clone(), false);
                sums = sums.select_assign(0, assigned.labels.clone(), rows, IndexingUpdateOp::Add);
                counts = counts.select_assign(
                    0,
                    assigned.labels,
                    Tensor::ones([end - begin], &device),
                    IndexingUpdateOp::Add,
                );
                let shift = if self.spherical {
                    2.0 * (end - begin) as f32
                } else {
                    0.0
                };
                total = total + assigned.distance.sum().add_scalar(shift);
            }
            let value = read_floats(total)?;
            objectives.push(f64::from(value.first().copied().unwrap_or(f32::NAN)));
            let touched = counts.clone().greater_elem(0.0);
            let safe = counts.mask_fill(touched.clone().bool_not(), 1.0);
            let mean = sums / safe.reshape([self.k, 1]);
            centroids =
                centroids.mask_where(touched.reshape([self.k, 1]).expand([self.k, d]), mean);
            if self.spherical {
                centroids = normalize_rows(centroids);
            }
        }
        Ok(LloydTrained {
            centroids,
            objectives,
        })
    }

    /// Objective of centroids on `x`, in the same units as [`crate::Trained::objective`].
    pub fn objective(&self, trained: &LloydTrained, x: Tensor<2>) -> Result<f64, EmeansError> {
        let [n, _] = x.dims();
        let book = Codebook::new(trained.centroids.clone(), self.spherical, FloatDType::F32);
        let block = block_rows(self.k, self.block_bytes, n)?;
        let mut total = 0.0f64;
        for begin in (0..n).step_by(block) {
            let rows = x.clone().slice(s![begin..(begin + block).min(n)]);
            let r = rows.dims()[0];
            let assigned = book.assign(rows.clone(), rows, false);
            let shift = if self.spherical { 2.0 * r as f32 } else { 0.0 };
            let value = read_floats(assigned.distance.sum().add_scalar(shift))?;
            total += f64::from(value.first().copied().unwrap_or(f32::NAN));
        }
        Ok(total)
    }
}
