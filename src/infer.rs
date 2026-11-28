use burn_tensor::{s, FloatDType, Int, Tensor};

use crate::assign::{block_rows, Codebook};
use crate::error::EmeansError;
use crate::train::Trained;

impl Trained {
    /// Nearest final centroid for new vectors.
    ///
    /// Returns `(distances, labels)`. Squared-L2 mode gives squared distances; spherical mode gives
    /// the cosine similarity of unit rows to unit centroids. The last-pass labels in
    /// [`Trained::labels`] were assigned while the centroids still moved, so they can differ from
    /// the nearest final centroid; use this method to evaluate the final centroids.
    pub fn assign(&self, x: Tensor<2>) -> Result<(Tensor<1>, Tensor<1, Int>), EmeansError> {
        let [n, d] = x.dims();
        let [k, centroid_d] = self.centroids.dims();
        if d != centroid_d {
            return Err(EmeansError::DimensionMismatch {
                expected: centroid_d,
                got: d,
            });
        }
        let book = Codebook::new(self.centroids.clone(), self.spherical, FloatDType::F32);
        let block = block_rows(k, self.block_bytes, n)?;
        let mut distances = Vec::new();
        let mut labels = Vec::new();
        for begin in (0..n).step_by(block) {
            let rows = x.clone().slice(s![begin..(begin + block).min(n)]);
            let assigned = book.assign(rows.clone(), rows, false);
            distances.push(match self.spherical {
                true => assigned.distance.mul_scalar(-0.5),
                false => assigned.distance,
            });
            labels.push(assigned.labels);
        }
        Ok((Tensor::cat(distances, 0), Tensor::cat(labels, 0)))
    }

    /// Objective of the final centroids on `x`: sum of squared distances, or sum of 2 - 2 cos.
    pub fn objective(&self, x: Tensor<2>) -> Result<f64, EmeansError> {
        let (distance, _) = self.assign(x)?;
        let total = match self.spherical {
            true => distance.mul_scalar(-2.0).add_scalar(2.0).sum(),
            false => distance.sum(),
        };
        let value = crate::data::read_floats(total)?;
        Ok(f64::from(value.first().copied().unwrap_or(f32::NAN)))
    }
}
