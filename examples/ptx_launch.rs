//! Launch overhead of the PTX path (plain launches and a CUDA graph) against Burn tensor ops.
use std::time::Instant;

use burn_tensor::{Device, Tensor};
use cudarc::driver::{sys, LaunchConfig, PushKernelArg};
use emeans_gpu::cuda::{ptx, Gpu};

fn main() -> Result<(), emeans_gpu::EmeansError> {
    let gpu = Gpu::new(0)?;
    let function = gpu.function(&ptx::scale_add(), "scale_add")?;
    let x = gpu.upload(&[1.0f32; 256])?;
    let mut y = gpu.zeros::<f32>(256)?;
    let (a, b, n) = (2.0f32, 1.0f32, 256u32);
    let config = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let launch = |gpu: &Gpu,
                  y: &mut cudarc::driver::CudaSlice<f32>|
     -> Result<(), emeans_gpu::EmeansError> {
        unsafe {
            gpu.stream
                .launch_builder(&function)
                .arg(&x)
                .arg(y)
                .arg(&a)
                .arg(&b)
                .arg(&n)
                .launch(config)
        }
        .map(|_| ())
        .map_err(|e| emeans_gpu::EmeansError::Cuda {
            operation: "launch",
            message: format!("{e:?}"),
        })
    };
    for _ in 0..200 {
        launch(&gpu, &mut y)?;
    }
    gpu.synchronize()?;
    let count = 20_000;
    let start = Instant::now();
    for _ in 0..count {
        launch(&gpu, &mut y)?;
    }
    gpu.synchronize()?;
    println!(
        "ptx launch: {:.2} us per launch ({count} launches, tiny kernel)",
        start.elapsed().as_secs_f64() * 1e6 / count as f64
    );

    gpu.stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(|e| emeans_gpu::EmeansError::Cuda {
            operation: "capture",
            message: format!("{e:?}"),
        })?;
    let nodes = 1000;
    for _ in 0..nodes {
        launch(&gpu, &mut y)?;
    }
    let graph = gpu
        .stream
        .end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
        .map_err(|e| emeans_gpu::EmeansError::Cuda {
            operation: "end_capture",
            message: format!("{e:?}"),
        })?;
    if let Some(graph) = graph {
        graph.launch().map_err(|e| emeans_gpu::EmeansError::Cuda {
            operation: "graph",
            message: format!("{e:?}"),
        })?;
        gpu.synchronize()?;
        let reps = 50;
        let start = Instant::now();
        for _ in 0..reps {
            graph.launch().map_err(|e| emeans_gpu::EmeansError::Cuda {
                operation: "graph",
                message: format!("{e:?}"),
            })?;
        }
        gpu.synchronize()?;
        println!(
            "cuda graph: {:.2} us per kernel node ({nodes} nodes x {reps} replays)",
            start.elapsed().as_secs_f64() * 1e6 / (reps * nodes) as f64
        );
    }

    let device = Device::cuda(0);
    let mut t = Tensor::<1>::zeros([256], &device);
    for _ in 0..200 {
        t = t.mul_scalar(1.0001);
    }
    let _ = device.sync();
    let start = Instant::now();
    for _ in 0..count {
        t = t.mul_scalar(1.0001);
    }
    let _ = device.sync();
    println!(
        "burn op: {:.2} us per tiny tensor op",
        start.elapsed().as_secs_f64() * 1e6 / count as f64
    );
    Ok(())
}
