use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};

use super::device::{driver_error, Gpu};
use super::ptx;
use crate::error::EmeansError;

/// Per-cluster sums, counts and removal statistics of one batch, as one PTX launch.
pub struct ClusterStats {
    function: CudaFunction,
    d: usize,
    removal: bool,
}

fn invalid(name: &'static str, reason: String) -> EmeansError {
    EmeansError::InvalidParameter { name, reason }
}

impl ClusterStats {
    pub fn new(gpu: &Gpu, d: usize, removal: bool) -> Result<ClusterStats, EmeansError> {
        if d == 0 {
            return Err(invalid("d", "must be >= 1".to_string()));
        }
        let name = ptx::cluster_stats_name(d, removal);
        let function = gpu.function(&ptx::cluster_stats(d, removal), &name)?;
        Ok(ClusterStats {
            function,
            d,
            removal,
        })
    }

    pub fn width(&self) -> usize {
        ptx::stats_width(self.d, self.removal)
    }

    /// `out` is k x width: sums (d), count, then with removal the axis statistic (d) and cost.
    /// Every element of `out` is written, including the rows of empty clusters.
    pub fn launch(
        &self,
        gpu: &Gpu,
        operands: &StatsOperands,
        out: &mut CudaSlice<f32>,
        batch: usize,
        k: usize,
    ) -> Result<(), EmeansError> {
        if operands.ids.len() < batch
            || operands.labels.len() < batch
            || (operands.margin.len() < batch && self.removal)
        {
            return Err(invalid(
                "batch",
                format!("buffers shorter than the batch of {batch} rows"),
            ));
        }
        if out.len() < k * self.width()
            || operands.centroids.len() < k * self.d
            || operands.axes.len() < k * self.d
        {
            return Err(invalid(
                "k",
                format!("buffers too small for k = {k}, d = {}", self.d),
            ));
        }
        let batch =
            u32::try_from(batch).map_err(|_| invalid("batch", "exceeds u32".to_string()))?;
        let config = LaunchConfig {
            grid_dim: (k as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            gpu.stream
                .launch_builder(&self.function)
                .arg(operands.rows)
                .arg(operands.ids)
                .arg(operands.labels)
                .arg(operands.centroids)
                .arg(operands.axes)
                .arg(operands.margin)
                .arg(out)
                .arg(&batch)
                .launch(config)
        }
        .map(|_| ())
        .map_err(|e| driver_error("launch cluster_stats", e))
    }
}

/// Device buffers read by [`ClusterStats::launch`].
pub struct StatsOperands<'a> {
    pub rows: &'a CudaSlice<f32>,
    pub ids: &'a CudaSlice<u32>,
    pub labels: &'a CudaSlice<u32>,
    pub centroids: &'a CudaSlice<f32>,
    pub axes: &'a CudaSlice<f32>,
    pub margin: &'a CudaSlice<f32>,
}
