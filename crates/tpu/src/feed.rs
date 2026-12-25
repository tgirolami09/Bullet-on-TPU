//! The host side of training: a data loader on its own thread, and a pool of threads that
//! hot/cold-encode its batches, which are handed out in order.
//!
//! Encoding used to run on the loader thread, between mapping one batch and the next; with its
//! own threads it overlaps mapping, and its cost per batch no longer limits the batch rate.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, mpsc},
    thread,
};

use bullet_trainer::run::{DataLoader, DataLoadingError, Step};

use crate::{
    plan::{Encoded, SparsePlan},
    train::{HostBatch, host_pool},
};

/// Hot/cold encodings of a batch's planned sparse inputs, by (input, device).
pub type Encodings = BTreeMap<(String, usize), Encoded>;

/// Sparse plans by input name.
pub type Plans = BTreeMap<String, SparsePlan>;

/// A batch, with its encodings if they were made with plans published to the feed (and the
/// version of those plans).
pub type LoadedBatch = (HostBatch, Option<(u64, Encodings)>);

/// Encoder threads used by `train`: `BULLET_TPU_ENCODE_THREADS`, or one per 16 logical CPUs
/// (at least 4, at most 16). One thread encodes about 2 M positions/s.
pub fn encode_threads() -> usize {
    let cpus = thread::available_parallelism().map(|x| x.get()).unwrap_or(4);
    std::env::var("BULLET_TPU_ENCODE_THREADS").ok().and_then(|x| x.parse().ok()).unwrap_or((cpus / 16).clamp(4, 16))
}

/// Plans published to the encoder threads.
#[derive(Default)]
struct SharedPlans {
    version: u64,
    plans: Option<Arc<Plans>>,
}

type EncodeJob = (HostBatch, Option<(u64, Arc<Plans>)>, mpsc::SyncSender<LoadedBatch>);

/// Batches from a data loader, encoded ahead of time with the latest published plans.
pub struct Feed {
    batches: Option<mpsc::Receiver<mpsc::Receiver<LoadedBatch>>>,
    shared: Arc<Mutex<SharedPlans>>,
    /// Encodings handed back with [`Feed::recycle`], whose memory the encoders reuse
    spare: Arc<Mutex<Vec<Encodings>>>,
    max_spare: usize,
    loader: Option<thread::JoinHandle<Result<(), DataLoadingError>>>,
    encoders: Vec<thread::JoinHandle<()>>,
}

impl Feed {
    /// Load batches from step `start` until [`Step::finished`], keeping up to `prefetch` of them
    /// ready, and encode each for `replicas` devices on one of `encoders` threads.
    pub fn start(
        dataloader: impl DataLoader,
        start: Step,
        batch_size: usize,
        replicas: usize,
        prefetch: usize,
        encoders: usize,
    ) -> Self {
        let shared = Arc::new(Mutex::new(SharedPlans::default()));
        let (order_tx, order_rx) = mpsc::sync_channel::<mpsc::Receiver<LoadedBatch>>(prefetch.max(1));
        let (job_tx, job_rx) = mpsc::sync_channel::<EncodeJob>(encoders.max(1));
        let job_rx = Arc::new(Mutex::new(job_rx));
        let spare = Arc::new(Mutex::new(Vec::new()));
        let max_spare = 2 * encoders.max(1) + 2;

        let encoders = (0..encoders.max(1))
            .map(|_| {
                let (job_rx, spare) = (job_rx.clone(), spare.clone());
                thread::spawn(move || {
                    loop {
                        let job = job_rx.lock().unwrap().recv();
                        let Ok((batch, plans, out)) = job else { break };
                        let encoded = plans.and_then(|(v, p)| {
                            let reuse = spare.lock().unwrap().pop().unwrap_or_default();
                            encode_serial_into(&p, &batch, replicas, reuse).map(|e| (v, e))
                        });
                        let _ = out.send((batch, encoded));
                    }
                })
            })
            .collect();

        let loader_shared = shared.clone();
        let loader = thread::spawn(move || {
            let pool = host_pool();
            let mut step = start;
            dataloader.map_batches(&pool, step, batch_size, |batch| {
                let snapshot = {
                    let s = loader_shared.lock().unwrap();
                    s.plans.clone().map(|p| (s.version, p))
                };

                // the result slot goes in the queue first, so batches come out in order
                let (out, result) = mpsc::sync_channel(1);
                if order_tx.send(result).is_err() || job_tx.send((batch, snapshot, out)).is_err() {
                    return true;
                }

                step.step();
                step.finished()
            })
        });

        Self { batches: Some(order_rx), shared, spare, max_spare, loader: Some(loader), encoders }
    }

    /// Hand back encodings that are no longer needed (once uploaded), so that later batches are
    /// encoded into their memory rather than into fresh allocations.
    pub fn recycle(&self, encodings: Encodings) {
        let mut spare = self.spare.lock().unwrap();
        if spare.len() < self.max_spare {
            spare.push(encodings);
        }
    }

    /// The next batch, or `None` once the loader has finished (or failed: see [`Self::finish`]).
    pub fn recv(&self) -> Option<LoadedBatch> {
        self.batches.as_ref()?.recv().ok()?.recv().ok()
    }

    /// Encode batches loaded from now on with `plans`, tagged with `version`.
    pub fn publish(&self, version: u64, plans: Plans) {
        *self.shared.lock().unwrap() = SharedPlans { version, plans: Some(Arc::new(plans)) };
    }

    /// Stop loading (if it has not finished), wait for the loader and encoder threads and return
    /// the loader's result. (Dropping the feed instead stops it without waiting.)
    pub fn finish(mut self) -> Result<(), DataLoadingError> {
        drop(self.batches.take());
        let result = match self.loader.take() {
            Some(loader) => loader.join().map_err(|_| DataLoadingError::Message("Data loader panicked".into()))?,
            None => Ok(()),
        };
        for encoder in self.encoders.drain(..) {
            encoder.join().map_err(|_| DataLoadingError::Message("Batch encoder panicked".into()))?;
        }
        result
    }
}

/// Every planned input of `batch`, encoded for every device on the calling thread, or `None` if
/// an input is missing or some shard does not fit its plan's capacities.
pub fn encode_serial(plans: &Plans, batch: &HostBatch, replicas: usize) -> Option<Encodings> {
    encode_serial_into(plans, batch, replicas, Encodings::new())
}

/// [`encode_serial`], reusing the memory of the encodings in `out` (whatever they held).
pub fn encode_serial_into(plans: &Plans, batch: &HostBatch, replicas: usize, mut out: Encodings) -> Option<Encodings> {
    out.retain(|(name, r), _| plans.contains_key(name) && *r < replicas);
    for (name, plan) in plans {
        let raw = batch.inputs.get(name)?.as_slice::<i32>()?;
        let shard = raw.len() / replicas;
        for r in 0..replicas {
            let encoded = out.entry((name.clone(), r)).or_insert_with(|| Encoded {
                hot: Vec::new(),
                cold_pos: Vec::new(),
                cold_id: Vec::new(),
            });
            if !plan.try_encode_into(&raw[r * shard..(r + 1) * shard], encoded) {
                return None;
            }
        }
    }
    Some(out)
}
