use thiserror::Error;

/// Failures reported by training and assignment.
#[derive(Debug, Error)]
pub enum EmeansError {
    #[error("k = {k} exceeds the number of rows n = {n}")]
    TooManyClusters { k: usize, n: usize },
    #[error("expected {expected} columns, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("buffer of {len} floats is not a multiple of d = {d}")]
    RaggedBuffer { len: usize, d: usize },
    #[error("invalid parameter {name}: {reason}")]
    InvalidParameter { name: &'static str, reason: String },
    #[error(
        "block of {block_rows} rows x {k} centroids needs {needed} bytes, budget is {block_bytes}"
    )]
    BlockTooSmall {
        block_rows: usize,
        k: usize,
        needed: usize,
        block_bytes: usize,
    },
    #[error("device out of memory with a block of {block_rows} rows: {message}")]
    OutOfMemory { block_rows: usize, message: String },
    #[error("non-finite value in the input")]
    NonFinite,
    #[error("CUDA driver error in {operation}: {message}")]
    Cuda {
        operation: &'static str,
        message: String,
    },
    #[error("CUDA out of memory allocating {requested} bytes: {message}")]
    CudaOutOfMemory { requested: usize, message: String },
    #[error("device error: {0}")]
    Device(String),
}
