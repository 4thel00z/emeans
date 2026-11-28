use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};

use super::assign_ptx::{self, Epilogue, Loads, BLOCK_ROWS};
use super::device::{driver_error, Gpu};
use crate::error::EmeansError;

/// Round to bf16 with round-to-nearest-even, returned as the raw 16 bits.
pub fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

pub fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Row-major `rows x d` f32 values as bf16 bits, each row zero-padded to the kernel's `padded_d`
/// and the matrix padded to `padded_rows` rows.
pub fn to_bf16_padded(values: &[f32], rows: usize, d: usize, padded_rows: usize) -> Vec<u16> {
    let d_pad = assign_ptx::padded_d(d);
    let mut out = vec![0u16; padded_rows * d_pad];
    for r in 0..rows {
        for c in 0..d {
            out[r * d_pad + c] = bf16_bits(values[r * d + c]);
        }
    }
    out
}

/// A compiled assignment kernel for one dimension.
pub struct Assign {
    function: CudaFunction,
    d: usize,
    epilogue: Epilogue,
    loads: Loads,
    shared_bytes: u32,
}

/// Device buffers read by [`Assign::launch`]. Centroid buffers hold `padded_k(k)` rows; `norms`
/// holds `+inf` on the padding rows.
pub struct AssignOperands<'a> {
    pub rows: &'a CudaSlice<u16>,
    pub ids: &'a CudaSlice<u32>,
    pub centroids: &'a CudaSlice<u16>,
    pub norms: &'a CudaSlice<f32>,
}

/// Outputs. `Top2`: `a` best score, `b` best label (u32 bits), `c` margin. `Dots`: `a` only.
pub struct AssignOutputs<'a> {
    pub a: &'a mut CudaSlice<f32>,
    pub b: &'a mut CudaSlice<u32>,
    pub c: &'a mut CudaSlice<f32>,
}

impl Assign {
    pub fn new(
        gpu: &Gpu,
        d: usize,
        epilogue: Epilogue,
        loads: Loads,
    ) -> Result<Assign, EmeansError> {
        if d == 0 {
            return Err(EmeansError::InvalidParameter {
                name: "d",
                reason: "must be >= 1".to_string(),
            });
        }
        let name = assign_ptx::name(d, epilogue, loads);
        let function = gpu.function(&assign_ptx::assign(d, epilogue, loads), &name)?;
        let shared_bytes = loads.shared_bytes() as u32;
        if shared_bytes > 48 * 1024 {
            function
                .set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_bytes as i32)
                .map_err(|e| driver_error("set max dynamic shared memory", e))?;
        }
        Ok(Assign {
            function,
            d,
            epilogue,
            loads,
            shared_bytes,
        })
    }

    /// Blocks of the 64-row variants; the Dots output holds `blocks(batch) * 64` rows for every
    /// variant.
    pub fn blocks(batch: usize) -> usize {
        batch.div_ceil(BLOCK_ROWS)
    }

    pub fn launch(
        &self,
        gpu: &Gpu,
        operands: &AssignOperands,
        outputs: &mut AssignOutputs,
        batch: usize,
        k: usize,
    ) -> Result<(), EmeansError> {
        let invalid =
            |name: &'static str, reason: String| EmeansError::InvalidParameter { name, reason };
        let k_pad = assign_ptx::padded_k(k);
        let d_pad = assign_ptx::padded_d(self.d);
        if batch == 0 || operands.ids.len() < batch {
            return Err(invalid(
                "batch",
                format!(
                    "ids hold {} entries for a batch of {batch}",
                    operands.ids.len()
                ),
            ));
        }
        if operands.centroids.len() < k_pad * d_pad || operands.norms.len() < k_pad {
            return Err(invalid(
                "k",
                format!("centroid buffers too small for k_pad = {k_pad}, d_pad = {d_pad}"),
            ));
        }
        let needed = match self.epilogue {
            Epilogue::Dots => Self::blocks(batch) * BLOCK_ROWS * k_pad,
            Epilogue::Top2 => batch,
        };
        if outputs.a.len() < needed {
            return Err(invalid(
                "output",
                format!("output holds {} floats, {needed} needed", outputs.a.len()),
            ));
        }
        let batch =
            u32::try_from(batch).map_err(|_| invalid("batch", "exceeds u32".to_string()))?;
        let k_pad = k_pad as u32;
        let config = LaunchConfig {
            grid_dim: (
                (batch as usize).div_ceil(self.loads.block_rows()) as u32,
                1,
                1,
            ),
            block_dim: (self.loads.threads() as u32, 1, 1),
            shared_mem_bytes: self.shared_bytes,
        };
        unsafe {
            gpu.stream
                .launch_builder(&self.function)
                .arg(operands.rows)
                .arg(operands.ids)
                .arg(operands.centroids)
                .arg(operands.norms)
                .arg(&mut *outputs.a)
                .arg(&mut *outputs.b)
                .arg(&mut *outputs.c)
                .arg(&batch)
                .arg(&k_pad)
                .launch(config)
        }
        .map(|_| ())
        .map_err(|e| driver_error("launch assign", e))
    }
}
