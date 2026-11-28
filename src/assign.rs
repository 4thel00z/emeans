use burn_tensor::{FloatDType, Int, Tensor};

use crate::error::EmeansError;

const BLOCK_TEMPORARIES: usize = 6;

/// Centroid operands of one assignment pass, prepared once per batch.
pub struct Codebook {
    pub readout: Tensor<2>,
    transposed: Tensor<2>,
    norms: Tensor<2>,
    positions: Tensor<2, Int>,
    spherical: bool,
    k: usize,
}

/// Nearest-centroid result for one block of rows.
pub struct Assigned {
    pub distance: Tensor<1>,
    pub labels: Tensor<1, Int>,
    pub second: Option<Tensor<1>>,
}

impl Codebook {
    pub fn new(readout: Tensor<2>, spherical: bool, dtype: FloatDType) -> Codebook {
        let [k, _] = readout.dims();
        let device = readout.device();
        let norms = match spherical {
            true => Tensor::zeros([1, k], &device),
            false => readout.clone().powi_scalar(2).sum_dim(1).reshape([1, k]),
        };
        let positions = Tensor::<1, Int>::arange(0..k as i64, &device).reshape([1, k]);
        let transposed = readout.clone().transpose().mul_scalar(-2.0).cast(dtype);
        Codebook {
            transposed,
            readout,
            norms,
            positions,
            spherical,
            k,
        }
    }

    /// One-hot membership matrix (rows x k) of `labels`.
    pub fn one_hot(&self, labels: Tensor<1, Int>) -> Tensor<2> {
        let [r] = labels.dims();
        labels
            .reshape([r, 1])
            .expand([r, self.k])
            .equal(self.positions.clone().expand([r, self.k]))
            .float()
    }

    /// Nearest centroid per row. Spherical mode returns the score -2 <x, c>; squared-L2 mode
    /// returns the clamped squared distance. `want_second` also returns the second-best value
    /// in the same units.
    pub fn assign(&self, rows: Tensor<2>, operand: Tensor<2>, want_second: bool) -> Assigned {
        let [r, _] = rows.dims();
        let product = operand
            .matmul(self.transposed.clone())
            .cast(FloatDType::F32);
        let scores = match self.spherical {
            true => product,
            false => product + self.norms.clone(),
        };
        let (best, labels) = scores.clone().min_dim_with_indices(1);
        let second = match want_second && self.k > 1 {
            true => {
                let hit = labels
                    .clone()
                    .expand([r, self.k])
                    .equal(self.positions.clone().expand([r, self.k]));
                Some(scores.mask_fill(hit, f32::INFINITY).min_dim(1))
            }
            false => None,
        };
        let labels = labels.reshape([r]);
        let best = best.reshape([r]);
        if self.spherical {
            return Assigned {
                distance: best,
                labels,
                second: second.map(|s| s.reshape([r])),
            };
        }
        let row_norms = rows.powi_scalar(2).sum_dim(1).reshape([r]);
        let distance = (best + row_norms.clone()).clamp_min(0.0);
        let second = second.map(|s| (s.reshape([r]) + row_norms).clamp_min(0.0));
        Assigned {
            distance,
            labels,
            second,
        }
    }
}

/// Rows per block so that the n x k temporaries of one block fit in `block_bytes`.
pub fn block_rows(k: usize, block_bytes: usize, rows: usize) -> Result<usize, EmeansError> {
    let row_bytes = k * std::mem::size_of::<f32>() * BLOCK_TEMPORARIES;
    let fit = block_bytes / row_bytes.max(1);
    if fit == 0 {
        return Err(EmeansError::BlockTooSmall {
            block_rows: 1,
            k,
            needed: row_bytes,
            block_bytes,
        });
    }
    Ok(fit.min(rows.max(1)))
}
