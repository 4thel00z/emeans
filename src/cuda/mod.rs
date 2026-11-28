//! CUDA fast path: hand-emitted PTX loaded through the driver API, no Burn, no nvcc, no nvrtc.

mod assign;
pub mod assign_big;
pub mod assign_ptx;
mod device;
pub mod ptx;
mod stats;
pub mod train_ptx;
mod trainer;

pub use assign::{bf16_bits, bf16_value, to_bf16_padded, Assign, AssignOperands, AssignOutputs};
pub use device::Gpu;
pub use stats::{ClusterStats, StatsOperands};
pub use trainer::{PtxPhases, PtxStepProfile, PtxTrained};
