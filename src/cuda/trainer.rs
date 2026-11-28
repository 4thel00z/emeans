use std::f64::consts::PI;
use std::time::Instant;

use cudarc::driver::sys::{CUevent_flags, CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::{CudaEvent, CudaFunction, CudaGraph, CudaSlice, LaunchConfig, PushKernelArg};
use rand::seq::{index, SliceRandom};
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use rand_pcg::Pcg64Mcg;

use super::assign::{bf16_bits, bf16_value, to_bf16_padded, Assign, AssignOperands, AssignOutputs};
use super::assign_ptx::{padded_d, padded_k, Epilogue, Loads};
use super::device::{driver_error, Gpu};
use super::stats::{ClusterStats, StatsOperands};
use super::train_ptx as ptx;
use crate::config::{Emeans, Revival};
use crate::error::EmeansError;
use crate::revival::{mass_pairs, removal_pairs};
use crate::schedule::{
    epoch_seed, resolve_recipe, scheduled_alpha, Recipe, CHECK_UNUSED_EVERY, INIT_USAGE,
};

/// Result of [`Emeans::train_ptx`]; host copies of the device results.
pub struct PtxTrained {
    /// k x d final centroids, row major. Unit rows in spherical mode.
    pub centroids: Vec<f32>,
    /// Last-pass labels, -1 for rows the last pass did not visit.
    pub labels: Vec<i64>,
    pub objectives: Vec<f64>,
    pub n_splits: usize,
    pub recipe: Recipe,
    pub spherical: bool,
    /// Seconds spent compiling kernels and uploading data.
    pub setup_seconds: f64,
    /// Seconds of training, from the first step to the downloaded result.
    pub train_seconds: f64,
    pub phases: PtxPhases,
}

/// Where `train_seconds` went. `order`, `upload`, `capture`, `revive` and `tail` are host wall
/// seconds (`revive` includes waiting for the window that precedes it); `graph` is the device
/// time between the events around each replayed window.
#[derive(Clone, Debug, Default)]
pub struct PtxPhases {
    pub order: f64,
    pub upload: f64,
    pub capture: f64,
    pub graph: f64,
    pub revive: f64,
    pub revive_wait: f64,
    pub revive_download: f64,
    pub revive_apply: f64,
    pub tail: f64,
}

/// Device milliseconds per phase of one uncaptured step, averaged over the measured steps.
#[derive(Clone, Debug, Default)]
pub struct PtxStepProfile {
    pub phases: Vec<(&'static str, f64)>,
    pub steps: usize,
}

struct Kernels {
    prep: CudaFunction,
    assign: Assign,
    objective: CudaFunction,
    stats: ClusterStats,
    update: CudaFunction,
    gather: CudaFunction,
    advance: CudaFunction,
    split: CudaFunction,
    finalize: CudaFunction,
}

struct Buffers {
    x: CudaSlice<f32>,
    x_bf: CudaSlice<u16>,
    xnorm: CudaSlice<f32>,
    cent: CudaSlice<f32>,
    readout: CudaSlice<f32>,
    cent_bf: CudaSlice<u16>,
    norms: CudaSlice<f32>,
    usage: CudaSlice<f32>,
    ustat: CudaSlice<f32>,
    rcost: CudaSlice<f32>,
    axes: CudaSlice<f32>,
    axis_norm: CudaSlice<f32>,
    pass_sums: CudaSlice<f32>,
    pass_counts: CudaSlice<f32>,
    best: CudaSlice<f32>,
    label: CudaSlice<u32>,
    margin: CudaSlice<f32>,
    zero_margin: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    perm: CudaSlice<u32>,
    stats: CudaSlice<f32>,
    objective: CudaSlice<f64>,
    counters: CudaSlice<u32>,
    flags: CudaSlice<u32>,
    rates: CudaSlice<f32>,
    labels_out: CudaSlice<u32>,
    final_out: CudaSlice<f32>,
}

struct Run<'a> {
    cfg: &'a Emeans,
    gpu: Gpu,
    kernels: Kernels,
    buffers: Buffers,
    revival: Revival,
    n: usize,
    k: usize,
    d: usize,
    batch_max: usize,
    split_rng: Pcg64Mcg,
    n_splits: usize,
    last_epoch: bool,
    phases: PtxPhases,
    windows: Vec<(CudaEvent, CudaEvent)>,
}

/// Assignment variant. `EMEANS_PTX_LOADS` (plain, async, deep4, deep3k64, plaink64, async2k64, big2k64, big3k64, big64n, big64n3) overrides the
/// default for measurements.
fn assign_loads(k: usize) -> Loads {
    match std::env::var("EMEANS_PTX_LOADS").as_deref() {
        Ok("async") => Loads::Async,
        Ok("deep4") => Loads::Deep4,
        Ok("deep3k64") => Loads::Deep3K64,
        Ok("plaink64") => Loads::PlainK64,
        Ok("async2k64") => Loads::Async2K64,
        Ok("big2k64") => Loads::Big2K64,
        Ok("big3k64") => Loads::Big3K64,
        Ok("big64n") => Loads::Big64N,
        Ok("big64n3") => Loads::Big64N3,
        _ => default_loads(k),
    }
}

/// A100 and RTX 4090 tables: the 128 x 64 tile ties or wins up to k = 64, the 128 x 128 tile wins
/// above.
fn default_loads(k: usize) -> Loads {
    if k <= 64 {
        return Loads::Big64N;
    }
    Loads::Big2K64
}

fn shuffled_order(n: usize, seed: u64, epoch: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.shuffle(&mut Pcg64Mcg::seed_from_u64(epoch_seed(seed, epoch as u64)));
    order
}

fn launch_error(operation: &'static str, error: cudarc::driver::DriverError) -> EmeansError {
    driver_error(operation, error)
}

fn config(grid: usize, block: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (grid as u32, 1, 1),
        block_dim: (block as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn normalize_host(rows: &mut [f32], d: usize) {
    for row in rows.chunks_mut(d) {
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            row.iter_mut().for_each(|v| *v /= norm);
        }
    }
}

impl Emeans {
    /// Train on the host rows `x` (n x d, row major) with the PTX path: everything stays on the
    /// device, the assignment runs on bf16 tensor cores with f32 accumulation, statistics and
    /// centroids are f32. Requires the CUDA driver and an sm_80-or-newer device.
    pub fn train_ptx(&self, x: &[f32]) -> Result<PtxTrained, EmeansError> {
        let prepared = self.prepare_ptx(x)?;
        let Prepared {
            mut run,
            recipe,
            subset,
            total_rows,
            setup_seconds,
        } = prepared;
        let begin = std::time::Instant::now();
        let objectives = run.run_epochs(&recipe)?;
        let finish = std::time::Instant::now();
        let (centroids, labels) = run.finish(subset.as_deref(), total_rows)?;
        let train_seconds = begin.elapsed().as_secs_f64();
        run.phases.tail = finish.elapsed().as_secs_f64();
        run.phases.graph = run.window_seconds()?;
        Ok(PtxTrained {
            centroids,
            labels,
            objectives,
            n_splits: run.n_splits,
            recipe,
            spherical: self.spherical,
            setup_seconds,
            train_seconds,
            phases: run.phases.clone(),
        })
    }

    /// Device time per phase of `steps` uncaptured full-size steps after three warm-up steps.
    pub fn profile_ptx(&self, x: &[f32], steps: usize) -> Result<PtxStepProfile, EmeansError> {
        let Prepared { mut run, .. } = self.prepare_ptx(x)?;
        run.profile_steps(steps)
    }

    fn prepare_ptx(&self, x: &[f32]) -> Result<Prepared<'_>, EmeansError> {
        self.validate()?;
        let d = self.d;
        if x.len() % d != 0 {
            return Err(EmeansError::RaggedBuffer { len: x.len(), d });
        }
        if d > ptx::MAX_D {
            return Err(EmeansError::InvalidParameter {
                name: "d",
                reason: format!("the PTX path supports d <= {}", ptx::MAX_D),
            });
        }
        let total_rows = x.len() / d;
        if self.k > total_rows {
            return Err(EmeansError::TooManyClusters {
                k: self.k,
                n: total_rows,
            });
        }
        let mut rng = Pcg64Mcg::seed_from_u64(self.seed);
        let subset = self.training_subset(total_rows, &mut rng);
        let rows: Vec<f32> = match &subset {
            Some(keep) => keep
                .iter()
                .flat_map(|&r| x[r * d..(r + 1) * d].iter().copied())
                .collect(),
            None => x.to_vec(),
        };
        let n = rows.len() / d;
        let chosen: Vec<usize> = if n == self.k {
            (0..n).collect()
        } else {
            index::sample(&mut rng, n, self.k).into_vec()
        };
        let mut initial: Vec<f32> = chosen
            .iter()
            .flat_map(|&r| rows[r * d..(r + 1) * d].iter().copied())
            .collect();
        if self.spherical {
            normalize_host(&mut initial, d);
        }
        let recipe = resolve_recipe(
            n,
            self.k,
            self.nepochs,
            self.batch_law.resolve(d),
            self.batch_size,
            self.alpha0,
        );
        let start = std::time::Instant::now();
        let run = Run::new(self, &rows, &initial, &recipe)?;
        run.gpu.synchronize()?;
        let setup_seconds = start.elapsed().as_secs_f64();
        Ok(Prepared {
            run,
            recipe,
            subset,
            total_rows,
            setup_seconds,
        })
    }
}

struct Prepared<'a> {
    run: Run<'a>,
    recipe: Recipe,
    subset: Option<Vec<usize>>,
    total_rows: usize,
    setup_seconds: f64,
}

impl<'a> Run<'a> {
    fn new(
        cfg: &'a Emeans,
        rows: &[f32],
        initial: &[f32],
        recipe: &Recipe,
    ) -> Result<Run<'a>, EmeansError> {
        let (d, k) = (cfg.d, cfg.k);
        let n = rows.len() / d;
        let gpu = Gpu::new(0)?;
        let revival = cfg.revival();
        let removal = revival != Revival::Off;
        let (d_pad, k_pad) = (padded_d(d), padded_k(k));
        let batch_max = recipe.batch_size;
        let kernels = Kernels {
            prep: gpu.function(
                &ptx::prep_centroids(d, cfg.spherical, d_pad),
                &ptx::prep_name(d, cfg.spherical),
            )?,
            assign: Assign::new(&gpu, d, Epilogue::Top2, assign_loads(k))?,
            objective: gpu.function(
                &ptx::objective(cfg.spherical),
                &ptx::objective_name(cfg.spherical),
            )?,
            stats: ClusterStats::new(&gpu, d, removal)?,
            update: gpu.function(&ptx::update(d, removal), &ptx::update_name(d, removal))?,
            gather: gpu.function(&ptx::gather_ids(), "gather_ids")?,
            advance: gpu.function(&ptx::advance(), "advance_step")?,
            split: gpu.function(&ptx::apply_splits(d), &ptx::split_name(d))?,
            finalize: gpu.function(
                &ptx::finalize(d, cfg.spherical),
                &ptx::finalize_name(d, cfg.spherical),
            )?,
        };
        let mut split_rng = Pcg64Mcg::seed_from_u64(cfg.seed);
        let mut axes = vec![0.0f32; k * d];
        if removal {
            axes = (0..k * d)
                .map(|_| StandardNormal.sample(&mut split_rng))
                .collect();
            normalize_host(&mut axes, d);
        }
        let xnorm: Vec<f32> = rows
            .chunks(d)
            .map(|row| {
                row.iter()
                    .map(|&v| bf16_value(bf16_bits(v)).powi(2))
                    .sum::<f32>()
            })
            .collect();
        let rates: Vec<f32> = (0..recipe.total_steps + 1)
            .flat_map(|step| {
                let alpha = scheduled_alpha(recipe.alpha0, step, recipe.total_steps);
                [alpha as f32, (1.0 - alpha) as f32]
            })
            .collect();
        let width = if removal { 2 * d + 2 } else { d + 1 };
        let buffers = Buffers {
            x: gpu.upload(rows)?,
            x_bf: gpu.upload(&to_bf16_padded(rows, n, d, n))?,
            xnorm: gpu.upload(&xnorm)?,
            cent: gpu.upload(initial)?,
            readout: gpu.zeros(k * d)?,
            cent_bf: gpu.zeros(k_pad * d_pad)?,
            norms: gpu.zeros(k_pad)?,
            usage: gpu.upload(&vec![INIT_USAGE; k])?,
            ustat: gpu.zeros(k * d)?,
            rcost: gpu.zeros(k)?,
            axes: gpu.upload(&axes)?,
            axis_norm: gpu.zeros(k)?,
            pass_sums: gpu.zeros(k * d)?,
            pass_counts: gpu.zeros(k)?,
            best: gpu.zeros(batch_max)?,
            label: gpu.zeros(batch_max)?,
            margin: gpu.zeros(batch_max)?,
            zero_margin: gpu.zeros(batch_max)?,
            ids: gpu.zeros(batch_max)?,
            perm: gpu.zeros(n)?,
            stats: gpu.zeros(k * width)?,
            objective: gpu.zeros(1)?,
            counters: gpu.zeros(2)?,
            flags: gpu.zeros(2)?,
            rates: gpu.upload(&rates)?,
            labels_out: gpu.zeros(n)?,
            final_out: gpu.zeros(k * d)?,
        };
        Ok(Run {
            cfg,
            gpu,
            kernels,
            buffers,
            revival,
            n,
            k,
            d,
            batch_max,
            split_rng,
            n_splits: 0,
            last_epoch: false,
            phases: PtxPhases::default(),
            windows: Vec::new(),
        })
    }

    fn step(
        &mut self,
        batch: usize,
        mark: &mut dyn FnMut(&'static str),
    ) -> Result<(), EmeansError> {
        let (k, d, n_batch) = (self.k, self.d, batch as u32);
        let cfg = self.cfg;
        let stream = self.gpu.stream.clone();
        let k_pad = padded_k(k) as u32;
        let b = &mut self.buffers;
        let ks = &self.kernels;
        let stride = self.batch_max as u32;
        unsafe {
            stream
                .launch_builder(&ks.gather)
                .arg(&b.perm)
                .arg(&mut b.ids)
                .arg(&b.counters)
                .arg(&stride)
                .arg(&n_batch)
                .launch(config(batch.div_ceil(256), 256))
                .map_err(|e| launch_error("gather_ids", e))?;
            mark("gather");
            let kk = k as u32;
            stream
                .launch_builder(&ks.prep)
                .arg(&b.cent)
                .arg(&mut b.readout)
                .arg(&mut b.cent_bf)
                .arg(&mut b.norms)
                .arg(&kk)
                .launch(config(k_pad as usize, 256))
                .map_err(|e| launch_error("prep_centroids", e))?;
            mark("prep");
        }
        let operands = AssignOperands {
            rows: &b.x_bf,
            ids: &b.ids,
            centroids: &b.cent_bf,
            norms: &b.norms,
        };
        ks.assign.launch(
            &self.gpu,
            &operands,
            &mut AssignOutputs {
                a: &mut b.best,
                b: &mut b.label,
                c: &mut b.margin,
            },
            batch,
            k,
        )?;
        mark("assign");
        let readout = if cfg.spherical { &b.readout } else { &b.cent };
        let margin = if self.revival == Revival::Cost {
            &b.margin
        } else {
            &b.zero_margin
        };
        let stats_operands = StatsOperands {
            rows: &b.x,
            ids: &b.ids,
            labels: &b.label,
            centroids: readout,
            axes: &b.axes,
            margin,
        };
        unsafe {
            stream
                .launch_builder(&ks.objective)
                .arg(&b.best)
                .arg(&b.label)
                .arg(&b.ids)
                .arg(&b.xnorm)
                .arg(&mut b.labels_out)
                .arg(&mut b.objective)
                .arg(&b.flags)
                .arg(&n_batch)
                .launch(config(1, 1024))
                .map_err(|e| launch_error("objective", e))?;
            mark("objective");
        }
        ks.stats
            .launch(&self.gpu, &stats_operands, &mut b.stats, batch, k)?;
        mark("stats");
        unsafe {
            stream
                .launch_builder(&ks.update)
                .arg(&b.stats)
                .arg(&mut b.cent)
                .arg(&mut b.usage)
                .arg(&mut b.ustat)
                .arg(&mut b.rcost)
                .arg(&mut b.axes)
                .arg(&mut b.axis_norm)
                .arg(&mut b.pass_sums)
                .arg(&mut b.pass_counts)
                .arg(&b.rates)
                .arg(&b.counters)
                .arg(&b.flags)
                .launch(config(k, 256))
                .map_err(|e| launch_error("update", e))?;
            mark("update");
            stream
                .launch_builder(&ks.advance)
                .arg(&mut b.counters)
                .launch(config(1, 1))
                .map_err(|e| launch_error("advance", e))?;
            mark("advance");
        }
        let _ = d;
        Ok(())
    }

    fn revive(&mut self) -> Result<(), EmeansError> {
        if self.revival == Revival::Off {
            return Ok(());
        }
        let k = self.k;
        let started = Instant::now();
        self.gpu.synchronize()?;
        self.phases.revive_wait += started.elapsed().as_secs_f64();
        let started = Instant::now();
        let to_f64 = |v: Vec<f32>| -> Vec<f64> { v.into_iter().map(f64::from).collect() };
        let usage = to_f64(self.gpu.download(&self.buffers.usage)?);
        let norm = to_f64(self.gpu.download(&self.buffers.axis_norm)?);
        self.phases.revive_download += started.elapsed().as_secs_f64();
        let started = Instant::now();
        let pairs = match self.revival {
            Revival::Cost => {
                let cost = to_f64(self.gpu.download(&self.buffers.rcost)?);
                removal_pairs(&cost, &usage, &norm)
            }
            Revival::Mass(threshold) => mass_pairs(&usage, threshold, &mut self.split_rng),
            Revival::Off => return Ok(()),
        };
        let m = pairs.donors.len();
        if m == 0 {
            return Ok(());
        }
        let spread: Vec<f32> = pairs
            .donors
            .iter()
            .map(|&j| {
                let valid = norm[j] > 0.0 && usage[j] > 0.0 && norm[j].is_finite();
                match valid {
                    true => (2.0 * norm[j] / (PI * usage[j])).sqrt() as f32,
                    false => 0.0,
                }
            })
            .collect();
        let donors: Vec<u32> = pairs.donors.iter().map(|&j| j as u32).collect();
        let victims: Vec<u32> = pairs.victims.iter().map(|&j| j as u32).collect();
        let (donors, victims, spread) = (
            self.gpu.upload(&donors)?,
            self.gpu.upload(&victims)?,
            self.gpu.upload(&spread)?,
        );
        let zero_pass = u32::from(self.revival == Revival::Cost && self.last_epoch);
        let stream = self.gpu.stream.clone();
        let b = &mut self.buffers;
        unsafe {
            stream
                .launch_builder(&self.kernels.split)
                .arg(&mut b.cent)
                .arg(&mut b.usage)
                .arg(&mut b.ustat)
                .arg(&mut b.rcost)
                .arg(&mut b.axes)
                .arg(&mut b.pass_sums)
                .arg(&mut b.pass_counts)
                .arg(&donors)
                .arg(&victims)
                .arg(&spread)
                .arg(&zero_pass)
                .launch(config(m, 256))
                .map_err(|e| launch_error("apply_splits", e))?;
        }
        let _ = k;
        self.n_splits += m;
        self.phases.revive_apply += started.elapsed().as_secs_f64();
        Ok(())
    }

    fn timed_event(&self) -> Result<CudaEvent, EmeansError> {
        self.gpu
            .stream
            .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|e| launch_error("record event", e))
    }

    fn window_seconds(&self) -> Result<f64, EmeansError> {
        self.windows.iter().try_fold(0.0, |total, (from, to)| {
            from.elapsed_ms(to)
                .map(|ms| total + f64::from(ms) / 1e3)
                .map_err(|e| launch_error("elapsed", e))
        })
    }

    fn reset_counters(&mut self) -> Result<(), EmeansError> {
        self.gpu
            .stream
            .memcpy_htod(&[0u32, 0u32], &mut self.buffers.counters)
            .map_err(|e| launch_error("counters", e))
    }

    fn profile_steps(&mut self, steps: usize) -> Result<PtxStepProfile, EmeansError> {
        let identity: Vec<u32> = (0..self.n as u32).collect();
        let stream = self.gpu.stream.clone();
        let b = &mut self.buffers;
        stream
            .memcpy_htod(&identity, &mut b.perm)
            .map_err(|e| launch_error("perm upload", e))?;
        stream
            .memcpy_htod(&[0u32, 0u32], &mut b.flags)
            .map_err(|e| launch_error("flags", e))?;
        stream
            .memcpy_htod(&[0u32, 0u32], &mut b.counters)
            .map_err(|e| launch_error("counters", e))?;
        for _ in 0..3 {
            self.reset_counters()?;
            self.step(self.batch_max, &mut |_| {})?;
        }
        self.gpu.synchronize()?;
        let mut names: Vec<&'static str> = Vec::new();
        let mut totals: Vec<f64> = Vec::new();
        for _ in 0..steps {
            self.reset_counters()?;
            let mut events: Vec<CudaEvent> = vec![self.timed_event()?];
            let mut labels: Vec<&'static str> = Vec::new();
            let stream = self.gpu.stream.clone();
            self.step(self.batch_max, &mut |label| {
                if let Ok(event) = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT)) {
                    events.push(event);
                    labels.push(label);
                }
            })?;
            self.gpu.synchronize()?;
            names = labels;
            totals.resize(names.len(), 0.0);
            for (i, pair) in events.windows(2).enumerate() {
                let ms = pair[0]
                    .elapsed_ms(&pair[1])
                    .map_err(|e| launch_error("elapsed", e))?;
                totals[i] += f64::from(ms);
            }
        }
        Ok(PtxStepProfile {
            phases: names
                .into_iter()
                .zip(totals)
                .map(|(name, total)| (name, total / steps.max(1) as f64))
                .collect(),
            steps,
        })
    }

    fn capture(&mut self) -> Result<CudaGraph, EmeansError> {
        let stream = self.gpu.stream.clone();
        stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| launch_error("begin_capture", e))?;
        for _ in 0..CHECK_UNUSED_EVERY {
            self.step(self.batch_max, &mut |_| {})?;
        }
        let graph = stream
            .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
            .map_err(|e| launch_error("end_capture", e))?;
        graph.ok_or(EmeansError::Cuda {
            operation: "end_capture",
            message: "empty graph".to_string(),
        })
    }

    fn run_epochs(&mut self, recipe: &Recipe) -> Result<Vec<f64>, EmeansError> {
        let epochs = recipe.epoch_rows.len();
        let (n, seed) = (self.n, self.cfg.seed);
        let (sender, orders) = std::sync::mpsc::sync_channel::<Vec<u32>>(2);
        std::thread::scope(|scope| {
            scope.spawn(move || {
                for epoch in 0..epochs {
                    if sender.send(shuffled_order(n, seed, epoch)).is_err() {
                        return;
                    }
                }
            });
            self.run_epoch_loop(recipe, orders)
        })
    }

    fn run_epoch_loop(
        &mut self,
        recipe: &Recipe,
        orders: std::sync::mpsc::Receiver<Vec<u32>>,
    ) -> Result<Vec<f64>, EmeansError> {
        let epochs = recipe.epoch_rows.len();
        let mut objectives = Vec::with_capacity(epochs);
        let mut graph: Option<CudaGraph> = None;
        let mut step = 0usize;
        for (epoch, &rows) in recipe.epoch_rows.iter().enumerate() {
            self.last_epoch = epoch + 1 == epochs;
            let started = Instant::now();
            let order = orders
                .recv()
                .unwrap_or_else(|_| shuffled_order(self.n, self.cfg.seed, epoch));
            self.phases.order += started.elapsed().as_secs_f64();
            let started = Instant::now();
            let stream = self.gpu.stream.clone();
            let b = &mut self.buffers;
            stream
                .memcpy_htod(&order, &mut b.perm)
                .map_err(|e| launch_error("perm upload", e))?;
            let last = u32::from(self.last_epoch);
            stream
                .memcpy_htod(&[last, last], &mut b.flags)
                .map_err(|e| launch_error("flags", e))?;
            stream
                .memcpy_htod(&[step as u32, 0u32], &mut b.counters)
                .map_err(|e| launch_error("counters", e))?;
            stream
                .memset_zeros(&mut b.objective)
                .map_err(|e| launch_error("objective reset", e))?;
            self.phases.upload += started.elapsed().as_secs_f64();
            let full = rows / recipe.batch_size;
            let total = full + usize::from(rows % recipe.batch_size > 0);
            let mut done = 0usize;
            while done < total {
                if step % CHECK_UNUSED_EVERY == 0 && done + CHECK_UNUSED_EVERY <= full {
                    if graph.is_none() {
                        let started = Instant::now();
                        graph = Some(self.capture()?);
                        self.phases.capture += started.elapsed().as_secs_f64();
                    }
                    if let Some(g) = graph.as_ref() {
                        let from = self.timed_event()?;
                        g.launch().map_err(|e| launch_error("graph launch", e))?;
                        let to = self.timed_event()?;
                        self.windows.push((from, to));
                    }
                    done += CHECK_UNUSED_EVERY;
                    step += CHECK_UNUSED_EVERY;
                    let started = Instant::now();
                    self.revive()?;
                    self.phases.revive += started.elapsed().as_secs_f64();
                    continue;
                }
                let batch = if done < full {
                    recipe.batch_size
                } else {
                    rows % recipe.batch_size
                };
                self.step(batch, &mut |_| {})?;
                done += 1;
                step += 1;
                if step % CHECK_UNUSED_EVERY == 0 {
                    let started = Instant::now();
                    self.revive()?;
                    self.phases.revive += started.elapsed().as_secs_f64();
                }
            }
            let value = self.gpu.download(&self.buffers.objective)?;
            objectives.push(value.first().copied().unwrap_or(f64::NAN));
        }
        Ok(objectives)
    }

    fn finish(
        &mut self,
        subset: Option<&[usize]>,
        total_rows: usize,
    ) -> Result<(Vec<f32>, Vec<i64>), EmeansError> {
        let stream = self.gpu.stream.clone();
        let b = &mut self.buffers;
        unsafe {
            stream
                .launch_builder(&self.kernels.finalize)
                .arg(&b.cent)
                .arg(&b.pass_sums)
                .arg(&b.pass_counts)
                .arg(&mut b.final_out)
                .launch(config(self.k, 256))
                .map_err(|e| launch_error("finalize", e))?;
        }
        let centroids = self.gpu.download(&self.buffers.final_out)?;
        let raw = self.gpu.download(&self.buffers.labels_out)?;
        let sampled: Vec<i64> = raw.iter().map(|&v| i64::from(v) - 1).collect();
        let Some(keep) = subset else {
            return Ok((centroids, sampled));
        };
        let mut labels = vec![-1i64; total_rows];
        for (position, &row) in keep.iter().enumerate() {
            labels[row] = sampled[position];
        }
        Ok((centroids, labels))
    }
}
