//! The training loop, mirroring `bullet_trainer::run::train`.

use std::{collections::BTreeMap, fs::File, io::Write, sync::Arc, thread, time::Instant};

use bullet_compiler::tensor::{DType, TValue};
use bullet_gpu::runtime::{Device, mock::MockGpu};
use bullet_trainer::{
    model::{QuantTarget, SavedFormat},
    run::{DataLoader, DataLoadingError, HostPool, PreparedBatchHost, Step, TrainingSchedule, logger},
};

use crate::{
    exec::download,
    feed::{Encodings, Feed},
    optimiser::{InputArg, Optimiser, PendingStep},
    pjrt::{Buffer, Client},
    plan::SparsePlan,
};

pub type Result<T> = std::result::Result<T, String>;

/// Host batches use plain (page-aligned) host memory.
pub type HostBatch = PreparedBatchHost<MockGpu>;

pub fn host_pool() -> Arc<HostPool<MockGpu>> {
    HostPool::new(Device::<MockGpu>::new(0).expect("mock device"))
}

fn data_err(e: DataLoadingError) -> String {
    format!("{e:?}")
}

fn raw_i32<'a>(batch: &'a HostBatch, name: &str) -> Result<&'a [i32]> {
    let buf = batch.inputs.get(name).ok_or_else(|| format!("Batch is missing input {name}"))?;
    buf.as_slice::<i32>().ok_or_else(|| format!("Input {name} is not i32"))
}

/// Size of the hot set used for sparse inputs (`BULLET_TPU_HOT`, 0 disables hot/cold encoding).
///
/// 4096 measured faster than 8192 on TPU v5e (42.6 vs 47.7 ms per step of 131072 positions).
fn hot_size() -> usize {
    std::env::var("BULLET_TPU_HOT").ok().and_then(|x| x.parse().ok()).unwrap_or(4096)
}

/// Make sure the optimiser has hot/cold plans that fit `batch` and a compiled step for them.
///
/// Plans are created from the feature frequencies of the first batch seen; capacities grow
/// (with a recompile) whenever a batch needs more room, so no feature is ever dropped.
pub(crate) fn prepare_for_batch(optimiser: &mut Optimiser, batch: &HostBatch, batch_size: usize) -> Result<()> {
    if let Some(plans) = updated_plans(optimiser, batch)? {
        optimiser.set_plans(plans);
    }
    compile(optimiser, batch_size)
}

fn compile(optimiser: &mut Optimiser, batch_size: usize) -> Result<()> {
    let t = Instant::now();
    let compiled = optimiser.train_step_text().is_none();
    optimiser.prepare(batch_size)?;
    if compiled {
        println!("Compiled training step in {:.1}s", t.elapsed().as_secs_f32());
    }
    Ok(())
}

/// Whether sparse inputs whose positions each use a single block of features are encoded as
/// blocks (`BULLET_TPU_BLOCKS`, default on; 0 always uses hot/cold).
fn blocks_enabled() -> bool {
    std::env::var("BULLET_TPU_BLOCKS").map(|x| x != "0").unwrap_or(true)
}

/// Hot/cold plan for `name` from the feature frequencies of `batch`.
fn hot_cold_plan(batch: &HostBatch, name: &str, vocab: usize, nnz: usize) -> Result<SparsePlan> {
    let raw = raw_i32(batch, name)?;
    let mut freq = vec![0u64; vocab];
    SparsePlan::count(raw, nnz, &mut freq);
    Ok(SparsePlan::from_frequencies(&freq, nnz, hot_size()))
}

/// Requirements of every device's shard of `raw` combined (see [`SparsePlan::requirements`]).
fn shard_requirements(plan: &SparsePlan, raw: &[i32], replicas: usize) -> Option<Vec<usize>> {
    let shard = raw.len() / replicas;
    (1..replicas).fold(plan.requirements(&raw[..shard]), |worst, r| {
        crate::plan::combine(worst, plan.requirements(&raw[r * shard..(r + 1) * shard]))
    })
}

/// [`shard_requirements`] of each planned input of `batch` (in parallel).
fn requirements(
    plans: &BTreeMap<String, SparsePlan>,
    batch: &HostBatch,
    replicas: usize,
) -> Result<Vec<(String, Option<Vec<usize>>)>> {
    thread::scope(|s| {
        let handles = plans
            .iter()
            .map(|(name, plan)| {
                let raw = raw_i32(batch, name);
                s.spawn(move || Ok((name.clone(), shard_requirements(plan, raw?, replicas))))
            })
            .collect::<Vec<_>>();
        handles.into_iter().map(|h| h.join().unwrap()).collect::<Result<Vec<_>>>()
    })
}

/// New sparse plans if `batch` needs them (first batch, capacities exceeded, or a block plan
/// that cannot encode the batch, which is replaced by a hot/cold plan).
fn updated_plans(optimiser: &Optimiser, batch: &HostBatch) -> Result<Option<BTreeMap<String, SparsePlan>>> {
    let replicas = optimiser.device().replicas();
    let mut plans = optimiser.plans().clone();
    let inputs = optimiser.plannable_inputs()?;

    if plans.is_empty() && hot_size() > 0 {
        for (name, &(vocab, nnz)) in &inputs {
            if vocab < 1024 {
                continue;
            }
            let raw = raw_i32(batch, name)?;
            let blocks = if blocks_enabled() { SparsePlan::detect_blocks(raw, nnz, vocab) } else { None };
            let plan = match blocks {
                Some(size) => SparsePlan::blocked(vocab, nnz, size),
                None => hot_cold_plan(batch, name, vocab, nnz)?,
            };
            plans.insert(name.clone(), plan);
        }
    }

    let mut changed = Vec::new();
    for (name, req) in requirements(&plans, batch, replicas)? {
        let req = match req {
            Some(req) => req,
            None => {
                // a position uses features of several blocks: fall back to hot/cold
                let (vocab, nnz) = inputs[&name];
                let plan = hot_cold_plan(batch, &name, vocab, nnz)?;
                let req = shard_requirements(&plan, raw_i32(batch, &name)?, replicas);
                plans.insert(name.clone(), plan);
                req.expect("hot/cold plans encode any batch")
            }
        };
        let plan = plans.get_mut(&name).unwrap();
        if plan.grow(&req) || optimiser.plans().get(&name) != Some(plan) {
            changed.push(format!("{name}: {}", plan.describe()));
        }
    }

    if changed.is_empty() {
        return Ok(None);
    }

    if optimiser.plans().is_empty() {
        println!("Sparse input encoding ({} hot features for hot/cold inputs): {}", hot_size(), changed.join("; "));
    } else {
        println!("Changing sparse encodings and recompiling: {}", changed.join("; "));
    }
    Ok(Some(plans))
}

/// Encode every planned input of `batch` for every device (in parallel), or `None` if some
/// shard does not fit the plans' capacities.
fn encode_batch(plans: &BTreeMap<String, SparsePlan>, batch: &HostBatch, replicas: usize) -> Result<Option<Encodings>> {
    thread::scope(|s| {
        let mut handles = Vec::new();
        for (name, plan) in plans {
            let raw = raw_i32(batch, name)?;
            let shard = raw.len() / replicas;
            for r in 0..replicas {
                let slice = &raw[r * shard..(r + 1) * shard];
                handles.push(((name.clone(), r), s.spawn(move || plan.try_encode(slice))));
            }
        }
        Ok(handles.into_iter().map(|(k, h)| h.join().unwrap().map(|e| (k, e))).collect::<Option<Encodings>>())
    })
}

/// Upload `batch` split evenly across the devices, encoding planned sparse inputs unless their
/// encodings are given.
pub(crate) fn upload_batch(
    client: &Arc<Client>,
    optimiser: &Optimiser,
    batch: &HostBatch,
    encoded: Option<&Encodings>,
) -> Result<Vec<Vec<Buffer>>> {
    let replicas = optimiser.device().replicas();
    let order = optimiser.train_step().inputs.clone();
    let made;
    let encoded = match encoded {
        Some(e) => e,
        None => {
            made = encode_batch(optimiser.plans(), batch, replicas)?.ok_or("Batch does not fit the sparse plans")?;
            &made
        }
    };

    for arg in &order {
        if let InputArg::Raw(name, _) = arg {
            let len = batch.inputs.get(name).ok_or_else(|| format!("Batch is missing input {name}"))?.size();
            if !len.is_multiple_of(replicas) {
                return Err(format!("Input {name} of size {len} not divisible across {replicas} devices"));
            }
        }
    }

    // one thread per device, each uploading that device's arguments in order
    let out = thread::scope(|s| {
        let handles = (0..replicas)
            .map(|r| {
                let (order, encoded) = (&order, &encoded);
                s.spawn(move || -> Result<Vec<Buffer>> {
                    let mut list = Vec::new();
                    for arg in order {
                        match arg {
                            InputArg::Raw(name, dtype) => {
                                let buf = &batch.inputs[name];
                                let shard = buf.size() / replicas;
                                let range = r * shard..(r + 1) * shard;
                                list.push(match dtype {
                                    DType::F32 => client.buffer_from_host(&buf.as_slice::<f32>().unwrap()[range], r),
                                    DType::I32 => client.buffer_from_host(&buf.as_slice::<i32>().unwrap()[range], r),
                                    _ => Err(format!("Input {name} has unsupported type {dtype:?}")),
                                }?);
                            }
                            InputArg::Planned(name) => {
                                let e = &encoded[&(name.clone(), r)];
                                list.push(client.buffer_from_host(&e.hot, r)?);
                                list.push(client.buffer_from_host(&e.cold_pos, r)?);
                                list.push(client.buffer_from_host(&e.cold_id, r)?);
                            }
                        }
                    }
                    Ok(list)
                })
            })
            .collect::<Vec<_>>();
        handles.into_iter().map(|h| h.join().unwrap()).collect::<Result<Vec<_>>>()
    })?;
    Ok(out)
}

/// Train `optimiser` on batches from `dataloader`, like `bullet_trainer::run::train`.
#[allow(unused_assignments)]
pub fn train(
    optimiser: &mut Optimiser,
    schedule: TrainingSchedule,
    dataloader: impl DataLoader,
    mut batch_callback: impl FnMut(Step, f32),
    mut superbatch_callback: impl FnMut(&mut Optimiser, Step),
) -> Result<()> {
    let timer = Instant::now();
    let steps = schedule.steps;
    let device = optimiser.device();
    let client = device.client().clone();
    let replicas = device.replicas();

    if steps.batch_size == 0
        || steps.batches_per_superbatch == 0
        || steps.start_superbatch == 0
        || steps.start_superbatch > steps.end_superbatch
    {
        return Err("Invalid schedule".into());
    }

    if schedule.track_grad_norms {
        return Err("Tracking gradient norms is not supported on TPU".into());
    }

    logger::clear_colours();
    println!("{}", logger::ansi(format!("Training on {}", device.name()), "34;1"));

    // prepared batches queued ahead of the devices (bullet uses 32), `BULLET_TPU_PREFETCH` overrides
    let prefetch = std::env::var("BULLET_TPU_PREFETCH").ok().and_then(|x| x.parse().ok()).unwrap_or(32);
    // threads encoding batches ahead of time with the latest plans (the training loop re-encodes
    // a batch if the plans changed since)
    let feed =
        Feed::start(dataloader, Step::from(steps), steps.batch_size, replicas, prefetch, crate::feed::encode_threads());

    let lr = schedule.lr_schedule;
    let mut step = Step::from(steps);
    let mut superbatch_timer = Instant::now();
    let mut running_loss = 0.0;
    let mut prev_lr = None;

    // optional early stop for benchmarking (`BULLET_TPU_MAX_BATCHES`)
    let max_batches = std::env::var("BULLET_TPU_MAX_BATCHES").ok().and_then(|x| x.parse::<usize>().ok());
    // optional device profile of a few steps (`BULLET_TPU_PROFILE` = output path for the XSpace)
    const PROFILE_START: usize = 10;
    const PROFILE_STEPS: usize = 3;
    let profile_path = std::env::var("BULLET_TPU_PROFILE").ok();
    let mut profile: Option<crate::profiler::Session> = None;
    let mut times = StepTimes::default();
    let loop_start = Instant::now();

    let t = Instant::now();
    let mut next = feed.recv();
    times.first_batch = t.elapsed().as_secs_f64();
    if next.is_none() {
        feed.finish().map_err(data_err)?;
        return Err(data_err(DataLoadingError::NoBatchesReceived));
    }

    // Steps are pipelined: batch N+1 is prepared and launched while step N runs, and step N's
    // loss is then collected. As in bullet, `batch_callback` is therefore not given the optimiser,
    // and superbatch ends are synchronised so `superbatch_callback` sees exact weights.
    let mut pending: Option<(PendingStep, Step, f32)> = None;

    macro_rules! complete {
        ($p:expr) => {{
            let (p, done, lrate): (PendingStep, Step, f32) = $p;
            let t = Instant::now();
            let loss = p.finish()?;
            times.device += t.elapsed().as_secs_f64();
            let error = loss / steps.batch_size as f32;
            running_loss += error;

            if done.batch() == 0 {
                if let Some(prev) = prev_lr {
                    if lrate < prev {
                        println!("LR dropped to {}", logger::ansi(lrate, logger::num_cs()));
                    } else if lrate > prev {
                        println!("LR increased to {}", logger::ansi(lrate, logger::num_cs()));
                    }
                }
            }
            prev_lr = Some(lrate);

            if schedule.log_rate != 0 && done.batch().is_multiple_of(schedule.log_rate) {
                logger::report_superbatch_progress(done, &superbatch_timer, (done.batch() + 1) * steps.batch_size);
            }

            batch_callback(done, error);

            if done.batch() == done.batches_per_superbatch() - 1 {
                let error = running_loss / steps.batches_per_superbatch as f32;
                running_loss = 0.0;
                let total = timer.elapsed().as_secs_f32();
                logger::report_superbatch_finished(
                    done.superbatch(),
                    error,
                    superbatch_timer.elapsed().as_secs_f32(),
                    total,
                    steps.batch_size * steps.batches_per_superbatch,
                );
                logger::report_time_left(steps, done.superbatch(), total);
                superbatch_callback(optimiser, done);
                superbatch_timer = Instant::now();
            }
        }};
    }

    let mut plans_version = 0u64;
    let mut published = false;
    while let Some((batch, pre)) = next.take() {
        if step.finished() {
            return Err(data_err(DataLoadingError::TooManyBatchesReceived));
        }

        let lrate = lr(step);
        let t = Instant::now();
        // batches the loader encoded with the current plans need no checks; otherwise create or
        // grow the plans as needed and encode here
        let encoded = match pre.filter(|(v, _)| published && *v == plans_version) {
            Some((_, e)) => e,
            None => {
                if let Some(plans) = updated_plans(optimiser, &batch)? {
                    // the running step must not outlive the program it uses
                    if let Some(p) = pending.take() {
                        complete!(p);
                    }
                    optimiser.set_plans(plans);
                    plans_version += 1;
                    published = false;
                }
                if !published {
                    feed.publish(plans_version, optimiser.plans().clone());
                    published = true;
                }
                encode_batch(optimiser.plans(), &batch, replicas)?.ok_or("Batch does not fit the grown sparse plans")?
            }
        };
        times.plans += t.elapsed().as_secs_f64();
        compile(optimiser, steps.batch_size)?;

        if profile_path.is_some() && times.batches == PROFILE_START {
            if let Some(p) = pending.take() {
                complete!(p);
            }
            profile = Some(crate::profiler::Session::start(client.api())?);
        }

        let t = Instant::now();
        let inputs = upload_batch(&client, optimiser, &batch, Some(&encoded))?;
        drop(batch);
        // the upload copied the encodings, so their memory can encode a later batch
        feed.recycle(encoded);
        let lrs = (0..replicas).map(|r| client.buffer_from_host(&[lrate], r)).collect::<Result<Vec<_>>>()?;
        times.upload += t.elapsed().as_secs_f64();

        let launched = optimiser.launch_step(inputs, lrs)?;
        times.batches += 1;

        if let Some(p) = pending.take() {
            complete!(p);
        }

        if step.batch() == step.batches_per_superbatch() - 1 {
            complete!((launched, step, lrate));
        } else {
            pending = Some((launched, step, lrate));
        }

        if let (Some(path), true) = (&profile_path, times.batches == PROFILE_START + PROFILE_STEPS) {
            if let Some(p) = pending.take() {
                complete!(p);
            }
            if let Some(session) = profile.take() {
                let data = session.finish()?;
                std::fs::write(path, &data).map_err(|e| format!("Writing {path}: {e}"))?;
                println!("Wrote device profile of {PROFILE_STEPS} steps ({} bytes) to {path}", data.len());
            }
        }

        let t = Instant::now();
        next = feed.recv();
        times.wait += t.elapsed().as_secs_f64();

        step.step();

        if max_batches == Some(times.batches) {
            if let Some(p) = pending.take() {
                complete!(p);
            }
            times.report(steps.batch_size, loop_start.elapsed().as_secs_f64());
            println!("Stopping early after {} batches (BULLET_TPU_MAX_BATCHES)", times.batches);
            return Ok(());
        }
    }

    if let Some(p) = pending.take() {
        complete!(p);
    }

    times.report(steps.batch_size, loop_start.elapsed().as_secs_f64());
    feed.finish().map_err(data_err)?;

    if !step.finished() {
        return Err("Data loader ended before all scheduled batches completed".into());
    }

    let (h, m, s) = logger::seconds_to_hms(timer.elapsed().as_secs() as u32);
    println!("Total Training Time: {h}h {m}m {s}s");

    Ok(())
}

#[derive(Default)]
struct StepTimes {
    /// waiting for the first batch (data loader start-up, e.g. filling the shuffle buffer)
    first_batch: f64,
    wait: f64,
    plans: f64,
    upload: f64,
    device: f64,
    batches: usize,
}

impl StepTimes {
    fn report(&self, batch_size: usize, total: f64) {
        let pos = (self.batches * batch_size) as f64;
        let steady = total - self.first_batch;
        println!(
            "Throughput: {:.3} Mpos/s end-to-end after start-up ({} batches in {steady:.1}s, first batch after {:.1}s; \
             waiting for data {:.1}s, encoding {:.1}s, uploading {:.1}s, waiting for device {:.1}s)",
            pos / steady / 1e6,
            self.batches,
            self.first_batch,
            self.wait,
            self.plans,
            self.upload,
            self.device,
        );
    }
}

/// Same layout as `bullet_lib::value::save::save_to_checkpoint`.
pub fn save_to_checkpoint(optimiser: &Optimiser, saved_format: &[SavedFormat], path: &str) {
    std::fs::create_dir_all(path).unwrap_or(());

    let optimiser_path = format!("{path}/optimiser_state");
    std::fs::create_dir(optimiser_path.as_str()).unwrap_or(());
    optimiser.write_to_checkpoint(&optimiser_path).unwrap();

    let weights = optimiser.cpu_weights().unwrap();

    let raw = || -> std::io::Result<()> {
        let mut buf = Vec::new();
        for fmt in saved_format {
            if let Some(id) = &fmt.get_id() {
                let TValue::F32(w) = &weights.get(id).values else { panic!() };
                buf.extend_from_slice(&QuantTarget::Float.quantise(false, w)?);
            }
        }
        File::create(format!("{path}/raw.bin"))?.write_all(&buf)
    };

    if let Err(e) = raw() {
        println!("Failed to write raw network weights:");
        println!("{e}");
    }

    let quantised = || -> std::io::Result<()> {
        let buf = weights.to_quantised_buffer(saved_format, true)?;
        File::create(format!("{path}/quantised.bin"))?.write_all(&buf)
    };

    if let Err(e) = quantised() {
        println!("Failed to write quantised network weights:");
        println!("{e}");
    }
}

/// Run a single training step on one host batch, returning the mean loss.
pub fn train_on_batch(optimiser: &mut Optimiser, batch: &HostBatch, batch_size: usize, lr: f32) -> Result<f32> {
    let device = optimiser.device();
    let client = device.client().clone();
    let replicas = device.replicas();
    prepare_for_batch(optimiser, batch, batch_size)?;
    let inputs = upload_batch(&client, optimiser, batch, None)?;
    let lrs = (0..replicas).map(|r| client.buffer_from_host(&[lr], r)).collect::<Result<Vec<_>>>()?;
    let loss = optimiser.execute_step(&inputs, &lrs)?;
    let TValue::F32(loss) = download(&loss)? else { unreachable!() };
    Ok(loss[0] / batch_size as f32)
}
