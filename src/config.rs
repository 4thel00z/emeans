use burn_tensor::FloatDType;

use crate::error::EmeansError;
use crate::schedule::BatchLaw;

const DEFAULT_BLOCK_BYTES: usize = 512 << 20;

/// Storage and matmul precision of the training matrix. Statistics and centroids stay f32.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    #[default]
    F32,
    Bf16,
    F16,
}

impl Precision {
    pub(crate) fn dtype(self) -> FloatDType {
        match self {
            Precision::F32 => FloatDType::F32,
            Precision::Bf16 => FloatDType::BF16,
            Precision::F16 => FloatDType::F16,
        }
    }
}

/// e-means configuration. Defaults follow the reference: no knobs to tune.
#[derive(Clone, Debug)]
pub struct Emeans {
    pub d: usize,
    pub k: usize,
    pub nepochs: f64,
    pub batch_law: BatchLaw,
    pub batch_size: Option<usize>,
    pub alpha0: Option<f64>,
    pub unused_threshold: Option<f64>,
    pub max_points_per_centroid: Option<usize>,
    pub seed: u64,
    pub spherical: bool,
    pub block_bytes: usize,
    pub check_finite: bool,
    pub precision: Precision,
}

impl Emeans {
    pub fn new(d: usize, k: usize) -> Emeans {
        Emeans {
            d,
            k,
            nepochs: 5.0,
            batch_law: BatchLaw::Auto,
            batch_size: None,
            alpha0: None,
            unused_threshold: None,
            max_points_per_centroid: None,
            seed: 1234,
            spherical: false,
            block_bytes: DEFAULT_BLOCK_BYTES,
            check_finite: false,
            precision: Precision::F32,
        }
    }

    pub fn nepochs(mut self, nepochs: f64) -> Emeans {
        self.nepochs = nepochs;
        self
    }

    pub fn batch_law(mut self, batch_law: BatchLaw) -> Emeans {
        self.batch_law = batch_law;
        self
    }

    pub fn batch_size(mut self, batch_size: usize) -> Emeans {
        self.batch_size = Some(batch_size);
        self
    }

    pub fn alpha0(mut self, alpha0: f64) -> Emeans {
        self.alpha0 = Some(alpha0);
        self
    }

    /// `None` (default) uses cost-based revival; `Some(0.0)` disables revival;
    /// `Some(t)` revives clusters below `t` times the mean mass.
    pub fn unused_threshold(mut self, unused_threshold: Option<f64>) -> Emeans {
        self.unused_threshold = unused_threshold;
        self
    }

    pub fn max_points_per_centroid(mut self, max_points_per_centroid: usize) -> Emeans {
        self.max_points_per_centroid = Some(max_points_per_centroid);
        self
    }

    pub fn seed(mut self, seed: u64) -> Emeans {
        self.seed = seed;
        self
    }

    /// Cosine similarity on L2-normalized rows. The caller normalizes the input.
    pub fn spherical(mut self, spherical: bool) -> Emeans {
        self.spherical = spherical;
        self
    }

    /// Byte budget of the n x k temporaries of one assignment block.
    pub fn block_bytes(mut self, block_bytes: usize) -> Emeans {
        self.block_bytes = block_bytes;
        self
    }

    pub fn check_finite(mut self, check_finite: bool) -> Emeans {
        self.check_finite = check_finite;
        self
    }

    /// Store the rows and run the assignment matmul in bf16 or f16.
    pub fn precision(mut self, precision: Precision) -> Emeans {
        self.precision = precision;
        self
    }

    pub fn validate(&self) -> Result<(), EmeansError> {
        let invalid = |name: &'static str, reason: &str| EmeansError::InvalidParameter {
            name,
            reason: reason.to_string(),
        };
        if self.d == 0 {
            return Err(invalid("d", "must be >= 1"));
        }
        if self.k == 0 {
            return Err(invalid("k", "must be >= 1"));
        }
        if self.nepochs <= 0.0 || !self.nepochs.is_finite() {
            return Err(invalid("nepochs", "must be positive and finite"));
        }
        if self.batch_size == Some(0) {
            return Err(invalid("batch_size", "must be >= 1"));
        }
        if self.max_points_per_centroid == Some(0) {
            return Err(invalid("max_points_per_centroid", "must be >= 1"));
        }
        if self.unused_threshold.is_some_and(|t| t.is_nan() || t < 0.0) {
            return Err(invalid(
                "unused_threshold",
                "must be >= 0 (0 disables revival)",
            ));
        }
        Ok(())
    }

    pub(crate) fn revival(&self) -> Revival {
        match self.unused_threshold {
            None if self.k > 1 => Revival::Cost,
            None => Revival::Off,
            Some(t) if t > 0.0 && self.k > 1 => Revival::Mass(t),
            Some(_) => Revival::Off,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Revival {
    Off,
    Cost,
    Mass(f64),
}
