#![cfg(feature = "cuda")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use burn_tensor::{Device, Tensor};
use cudarc::driver::{LaunchConfig, PushKernelArg};
use emeans_gpu::cuda::{ptx, Gpu};
use emeans_gpu::data::read_floats;

#[test]
fn ptx_scale_add_matches_burn() {
    let n = 100_003usize;
    let host: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
    let (a, b) = (2.5f32, -0.75f32);

    let gpu = Gpu::new(0).unwrap();
    let function = gpu.function(&ptx::scale_add(), "scale_add").unwrap();
    let x = gpu.upload(&host).unwrap();
    let mut y = gpu.zeros::<f32>(n).unwrap();
    let count = n as u32;
    let config = LaunchConfig {
        grid_dim: (count.div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        gpu.stream
            .launch_builder(&function)
            .arg(&x)
            .arg(&mut y)
            .arg(&a)
            .arg(&b)
            .arg(&count)
            .launch(config)
            .unwrap()
    };
    gpu.synchronize().unwrap();
    let ours = gpu.download(&y).unwrap();

    let device = Device::cuda(0);
    let reference = Tensor::<1>::from_floats(host.as_slice(), &device)
        .mul_scalar(a)
        .add_scalar(b);
    let reference = read_floats(reference).unwrap();
    for (got, want) in ours.iter().zip(&reference) {
        assert!(
            (got - want).abs() <= 1e-6 * (1.0 + want.abs()),
            "{got} vs {want}"
        );
    }
}
