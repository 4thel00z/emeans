use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaStream, DriverError};
use cudarc::nvrtc::Ptx;

use crate::error::EmeansError;

/// One CUDA device with its default stream and the loaded PTX modules.
pub struct Gpu {
    pub context: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
}

pub fn driver_error(operation: &'static str, error: DriverError) -> EmeansError {
    EmeansError::Cuda {
        operation,
        message: format!("{error:?}"),
    }
}

impl Gpu {
    pub fn new(ordinal: usize) -> Result<Gpu, EmeansError> {
        let context = CudaContext::new(ordinal).map_err(|e| driver_error("context", e))?;
        // One stream, so cudarc's cross-stream event tracking is unneeded and would break graph capture.
        unsafe { context.disable_event_tracking() };
        let stream = context
            .new_stream()
            .map_err(|e| driver_error("stream", e))?;
        Ok(Gpu { context, stream })
    }

    /// JIT-load PTX text and return the named entry point.
    pub fn function(&self, ptx: &str, name: &str) -> Result<CudaFunction, EmeansError> {
        let module = self
            .context
            .load_module(Ptx::from_src(ptx))
            .map_err(|e| driver_error("load_module", e))?;
        module
            .load_function(name)
            .map_err(|e| driver_error("load_function", e))
    }

    pub fn synchronize(&self) -> Result<(), EmeansError> {
        self.stream
            .synchronize()
            .map_err(|e| driver_error("synchronize", e))
    }
}

impl Gpu {
    pub fn upload<T: cudarc::driver::DeviceRepr + Clone>(
        &self,
        host: &[T],
    ) -> Result<cudarc::driver::CudaSlice<T>, EmeansError> {
        let bytes = std::mem::size_of_val(host);
        self.stream
            .clone_htod(host)
            .map_err(|e| allocation_error("upload", bytes, e))
    }

    pub fn zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<cudarc::driver::CudaSlice<T>, EmeansError> {
        let bytes = len * std::mem::size_of::<T>();
        self.stream
            .alloc_zeros::<T>(len)
            .map_err(|e| allocation_error("alloc", bytes, e))
    }

    pub fn download<T: cudarc::driver::DeviceRepr + Clone, S: cudarc::driver::DevicePtr<T>>(
        &self,
        device: &S,
    ) -> Result<Vec<T>, EmeansError> {
        self.stream
            .clone_dtoh(device)
            .map_err(|e| driver_error("download", e))
    }
}

fn allocation_error(operation: &'static str, bytes: usize, error: DriverError) -> EmeansError {
    let message = format!("{error:?}");
    if message.contains("OUT_OF_MEMORY") {
        return EmeansError::CudaOutOfMemory {
            requested: bytes,
            message,
        };
    }
    EmeansError::Cuda { operation, message }
}
