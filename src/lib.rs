//! e-means mini-batch k-means on Burn tensors.
//!
//! The algorithm is written once against Burn's backend-agnostic `Tensor` and runs on whichever
//! device the input tensor lives on (`flex` CPU, `wgpu`, `cuda`). Port of faiss `contrib/e_means`.

mod assign;
mod config;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod data;
mod error;
mod infer;
pub mod lloyd;
mod revival;
pub mod schedule;
mod train;

pub use burn_tensor;
pub use config::{Emeans, Precision};
pub use data::tensor_from_slice;
pub use error::EmeansError;
pub use schedule::{BatchLaw, Recipe};
pub use train::Trained;
