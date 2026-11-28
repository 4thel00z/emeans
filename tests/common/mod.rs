#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]
use burn_tensor::{Device, Tensor};
use emeans_gpu::tensor_from_slice;
use ndarray::Array2;
use ndarray_npy::read_npy;
use serde_json::Value;

pub fn fixture(name: &str) -> String {
    let root = std::env::var("EMEANS_FIXTURES")
        .unwrap_or_else(|_| format!("{}/fixtures", env!("CARGO_MANIFEST_DIR")));
    format!("{root}/{name}")
}

pub fn device() -> Device {
    #[cfg(feature = "cuda")]
    return Device::cuda(0);
    #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
    return Device::wgpu(burn_tensor::DeviceKind::DefaultDevice);
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    Device::flex()
}

pub fn load_x(name: &str, device: &Device) -> (Tensor<2>, usize, usize) {
    let path = fixture(&format!("{name}_x.npy"));
    let x: Array2<f32> = read_npy(path).unwrap();
    let (n, d) = x.dim();
    let flat: Vec<f32> = x.iter().copied().collect();
    (tensor_from_slice(&flat, d, device).unwrap(), n, d)
}

pub fn runs() -> Vec<Value> {
    let path = fixture("runs.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

pub fn load_rows(name: &str) -> (Vec<f32>, usize, usize) {
    let path = fixture(&format!("{name}_x.npy"));
    let x: Array2<f32> = read_npy(path).unwrap();
    let (n, d) = x.dim();
    (x.iter().copied().collect(), n, d)
}
