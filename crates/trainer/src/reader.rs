mod fixed_size;

pub use fixed_size::{FixedSizeData, FixedSizeDataReader};

use std::{
    collections::{BTreeSet, VecDeque},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
};

use bullet_compiler::tensor::DType;
use bullet_gpu::{buffer::PinnedBuffer, runtime::Gpu};

use crate::{
    model::{InputSlice, ModelInputsMapper},
    run::{DataLoader, DataLoadingError, HostPool, PreparedBatchHost, Step},
};

pub trait DataReader<T>: Clone + Send + Sync + 'static {
    fn read_chunks<F: FnMut(&[T]) -> bool>(&self, skip_count: usize, f: F);
}

/// Cuts the chunks of a [`DataReader`] into batches and maps them with a [`ModelInputsMapper`].
///
/// By default mapping is pipelined: `threads` persistent worker threads map pieces of up to
/// `window` batches at once and the batches are handed to the consumer in order, so workers
/// neither wait for the slowest piece of a batch nor for the consumer to take it.
pub struct ReadMapLoader<R, D> {
    reader: R,
    mapper: ModelInputsMapper<D>,
    threads: u8,
    window: usize,
    prefill: usize,
    pipelined: bool,
}

impl<R, D> ReadMapLoader<R, D> {
    pub fn new(reader: R, mapper: ModelInputsMapper<D>, threads: u8) -> Self {
        Self { reader, mapper, threads, window: 4, prefill: 0, pipelined: true }
    }

    /// Number of batches mapped concurrently (default 4).
    pub fn with_window(mut self, batches: usize) -> Self {
        self.window = batches.max(1);
        self
    }

    /// Allocate host buffers for this many batches up front, in parallel (default 0: buffers are
    /// allocated, and zeroed, one batch at a time as the pool runs out). A consumer that keeps
    /// `n` batches alive needs about `n + window` of them.
    pub fn with_prefill(mut self, batches: usize) -> Self {
        self.prefill = batches;
        self
    }

    /// `false` restores the unpipelined behaviour: each batch is mapped with `threads` threads
    /// spawned for it, and handed over before the next batch starts.
    pub fn with_pipelining(mut self, pipelined: bool) -> Self {
        self.pipelined = pipelined;
        self
    }
}

impl<R, D> DataLoader for ReadMapLoader<R, D>
where
    R: DataReader<D>,
    D: Clone + Send + Sync + 'static,
{
    fn map_batches<G: Gpu, F: FnMut(PreparedBatchHost<G>) -> bool>(
        self,
        pool: &Arc<HostPool<G>>,
        start: Step,
        batch_size: usize,
        mut f: F,
    ) -> Result<(), DataLoadingError> {
        let message = |e: G::Error| DataLoadingError::Message(format!("{e:?}"));

        if self.prefill > 0 {
            let specs = self.mapper.specs().iter().map(|&(dtype, size)| (dtype, size * batch_size)).collect::<Vec<_>>();
            pool.prefill(&specs, self.prefill, usize::from(self.threads.max(1))).map_err(message)?;
        }

        let mut step = start;
        let mut incomplete_buf = Vec::new();
        let mut error = None;

        self.reader.read_chunks(batch_size * start.total_batches(), |chunk| {
            // a batch started by the previous chunks, if this chunk completes it
            let mut first = None;
            let mut rest = chunk;
            if !incomplete_buf.is_empty() {
                let remainder = batch_size - incomplete_buf.len();
                if chunk.len() < remainder {
                    incomplete_buf.extend_from_slice(chunk);
                    return false;
                }
                incomplete_buf.extend_from_slice(&chunk[..remainder]);
                first = Some(std::mem::take(&mut incomplete_buf));
                rest = &chunk[remainder..];
            }

            let whole = rest.chunks_exact(batch_size);
            let tail = whole.remainder();

            let stop = {
                let batches = first.iter().map(Vec::as_slice).chain(whole);
                if self.pipelined {
                    map_pipelined(&self.mapper, self.threads, self.window, pool, batches, &mut step, &mut f, &mut error)
                } else {
                    map_sequential(&self.mapper, self.threads, pool, batches, &mut step, &mut f, &mut error)
                }
            };

            if let Some(mut buf) = first {
                buf.clear();
                incomplete_buf = buf;
            }
            incomplete_buf.extend_from_slice(tail);

            stop
        });

        error.map_or(Ok(()), Err)
    }
}

/// Map each batch with threads spawned for it, then hand it over. Returns true to stop.
fn map_sequential<'a, G: Gpu, D: Send + Sync + 'a, F: FnMut(PreparedBatchHost<G>) -> bool>(
    mapper: &ModelInputsMapper<D>,
    threads: u8,
    pool: &Arc<HostPool<G>>,
    batches: impl Iterator<Item = &'a [D]>,
    step: &mut Step,
    f: &mut F,
    error: &mut Option<DataLoadingError>,
) -> bool {
    for data in batches {
        let prepared = match mapper.map(pool, data, *step, threads) {
            Ok(prepared) => prepared,
            Err(e) => {
                *error = Some(DataLoadingError::Message(format!("{e:?}")));
                return true;
            }
        };
        step.step();

        if f(prepared) {
            return true;
        }
    }

    false
}

/// Where one piece of a batch is mapped to: a contiguous range of one input's host buffer.
struct RawOut {
    dtype: DType,
    ptr: *mut u8,
    len: usize,
}

/// A piece of a batch, mapped by one worker.
struct Job<'a, D> {
    seq: usize,
    data: &'a [D],
    step: Step,
    outs: Vec<RawOut>,
    remaining: Arc<AtomicUsize>,
}

// SAFETY: the pointers in `outs` are to disjoint ranges of host buffers that outlive every job
// (see `map_pipelined`), and only the worker running the job accesses them
unsafe impl<D: Sync> Send for Job<'_, D> {}

impl<D> Job<'_, D> {
    fn run(&self, mapper: &ModelInputsMapper<D>)
    where
        D: Send + Sync,
    {
        // SAFETY: see `Send` above; the ranges hold initialised values of the given dtype
        let slices = self
            .outs
            .iter()
            .map(|out| unsafe {
                match out.dtype {
                    DType::F32 => InputSlice::F32(std::slice::from_raw_parts_mut(out.ptr.cast(), out.len)),
                    DType::I32 => InputSlice::I32(std::slice::from_raw_parts_mut(out.ptr.cast(), out.len)),
                    DType::F16 | DType::Bf16 => unimplemented!(),
                }
            })
            .collect();

        mapper.map_into(self.data, self.step, slices);
    }
}

/// A batch whose pieces are being mapped.
struct InFlight<G: Gpu> {
    seq: usize,
    bufs: Vec<PinnedBuffer<G>>,
}

/// Map batches with `threads` persistent workers, up to `window` batches at a time, handing them
/// over in order. Returns true to stop.
#[allow(clippy::too_many_arguments)]
fn map_pipelined<'a, G: Gpu, D: Send + Sync + 'a, F: FnMut(PreparedBatchHost<G>) -> bool>(
    mapper: &ModelInputsMapper<D>,
    threads: u8,
    window: usize,
    pool: &Arc<HostPool<G>>,
    batches: impl Iterator<Item = &'a [D]>,
    step: &mut Step,
    f: &mut F,
    error: &mut Option<DataLoadingError>,
) -> bool {
    let workers = usize::from(threads.max(1));

    // Declared outside the scope so that, even if this thread panics, the buffers outlive the
    // workers writing into them (the scope joins its threads before the panic propagates).
    let mut inflight: VecDeque<InFlight<G>> = VecDeque::new();
    let panicked = AtomicBool::new(false);
    let (job_tx, job_rx) = mpsc::channel::<Job<'_, D>>();
    let (done_tx, done_rx) = mpsc::channel::<usize>();
    let job_rx = Mutex::new(job_rx);

    std::thread::scope(|s| {
        for _ in 0..workers {
            let (job_rx, done_tx, panicked) = (&job_rx, done_tx.clone(), &panicked);
            s.spawn(move || {
                loop {
                    let job = job_rx.lock().unwrap().recv();
                    let Ok(job) = job else { break };

                    if !panicked.load(Ordering::Relaxed) && catch_unwind(AssertUnwindSafe(|| job.run(mapper))).is_err()
                    {
                        panicked.store(true, Ordering::Relaxed);
                    }

                    if job.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                        let _ = done_tx.send(job.seq);
                    }
                }
            });
        }
        drop(done_tx);

        let mut done = BTreeSet::new();
        let mut stop = false;
        let mut seq = 0;

        // wait for the oldest batch in flight to be fully mapped and hand it over
        let mut deliver_front = |inflight: &mut VecDeque<InFlight<G>>, stop: &mut bool| {
            let front = inflight.front().unwrap().seq;
            while !done.remove(&front) {
                done.insert(done_rx.recv().unwrap());
            }
            let batch = inflight.pop_front().unwrap();

            if panicked.load(Ordering::Relaxed) {
                *stop = true;
            }

            if !*stop && f(mapper.prepared(pool, batch.bufs)) {
                *stop = true;
            }
        };

        for data in batches {
            while inflight.len() >= window && !stop {
                deliver_front(&mut inflight, &mut stop);
            }

            if stop {
                break;
            }

            let mut bufs = match mapper.take_buffers(pool, data.len()) {
                Ok(bufs) => bufs,
                Err(e) => {
                    *error = Some(DataLoadingError::Message(format!("{e:?}")));
                    stop = true;
                    break;
                }
            };

            // about two pieces per worker per batch (with other batches in flight, workers that
            // finish early take pieces of the next batch), but at least 1024 datapoints, so that
            // taking a piece off the shared queue stays cheap next to mapping it
            let piece = (data.len() / (2 * workers)).clamp(1024, 8192);
            let count = data.len().div_ceil(piece);
            let remaining = Arc::new(AtomicUsize::new(count));

            let bases = bufs
                .iter_mut()
                .zip(mapper.specs())
                .map(|(buf, &(dtype, size))| {
                    let base = match dtype {
                        DType::F32 => buf.as_mut_slice::<f32>().unwrap().as_mut_ptr().cast::<u8>(),
                        DType::I32 => buf.as_mut_slice::<i32>().unwrap().as_mut_ptr().cast::<u8>(),
                        DType::F16 | DType::Bf16 => unimplemented!(),
                    };
                    (dtype, base, size)
                })
                .collect::<Vec<_>>();

            for (k, data) in data.chunks(piece).enumerate() {
                let outs = bases
                    .iter()
                    .map(|&(dtype, base, size)| RawOut {
                        dtype,
                        // SAFETY: within the buffer, which holds `size` values per datapoint
                        ptr: unsafe { base.add(k * piece * size * dtype.bytes()) },
                        len: data.len() * size,
                    })
                    .collect();

                job_tx.send(Job { seq, data, step: *step, outs, remaining: remaining.clone() }).unwrap();
            }

            inflight.push_back(InFlight { seq, bufs });
            seq += 1;
            step.step();
        }

        // hand over (or, once stopped, just wait for) the batches still in flight
        while !inflight.is_empty() {
            deliver_front(&mut inflight, &mut stop);
        }

        drop(job_tx);

        if panicked.load(Ordering::Relaxed) {
            panic!("A data mapping thread panicked");
        }

        stop
    })
}

#[cfg(test)]
mod tests {
    use bullet_gpu::runtime::{Device, mock::MockGpu};

    use super::*;
    use crate::model::ModelInputs;

    #[derive(Clone)]
    struct Chunks(Arc<Vec<u32>>, usize);

    impl DataReader<u32> for Chunks {
        fn read_chunks<F: FnMut(&[u32]) -> bool>(&self, _: usize, mut f: F) {
            for chunk in self.0.chunks(self.1) {
                if f(chunk) {
                    return;
                }
            }
        }
    }

    /// Every batch's mapped values (sparse rows up to their terminator) and step.
    fn run(loader: ReadMapLoader<Chunks, u32>, batch_size: usize, stop_after: usize) -> Vec<(Vec<i32>, Vec<f32>)> {
        let pool = HostPool::new(Device::<MockGpu>::new(0).unwrap());
        let mut out = Vec::new();
        loader
            .map_batches(&pool, Step::new(1, 0, 10, 3), batch_size, |batch| {
                let sparse = batch.inputs["a"].as_slice::<i32>().unwrap();
                let rows = sparse.chunks_exact(3).flat_map(|r| r.iter().copied().take_while(|&x| x >= 0)).collect();
                out.push((rows, batch.inputs["t"].as_slice::<f32>().unwrap().to_vec()));
                out.len() == stop_after
            })
            .unwrap();
        out
    }

    #[test]
    fn pipelined_mapping_matches_sequential() {
        let inputs = ModelInputs::default().add_sparse("a", (1000, 1), 3).add_dense("t", (2, 1));
        let mapper = ModelInputsMapper::build(&inputs, |x: &u32, step: Step, (a, t): (&mut [i32], &mut [f32])| {
            a[0] = (*x % 1000) as i32;
            if x.is_multiple_of(3) {
                a[1] = -1;
            } else {
                a[1] = step.batch() as i32;
                a[2] = -1;
            }
            t[0] = *x as f32;
            t[1] = step.superbatch() as f32;
        });

        let data = Arc::new((0..50_000u32).collect::<Vec<_>>());
        for (batch_size, chunk) in [(4096, 50_000), (4096, 3000), (5000, 7777), (3000, 3000)] {
            let make = |threads| ReadMapLoader::new(Chunks(data.clone(), chunk), mapper.clone(), threads);
            let expected = run(make(3).with_pipelining(false), batch_size, usize::MAX);
            assert_eq!(expected.len(), 50_000 / batch_size);
            for threads in [1, 2, 7] {
                for window in [1, 2, 5] {
                    let actual = run(make(threads).with_window(window).with_prefill(2), batch_size, usize::MAX);
                    assert!(
                        actual == expected,
                        "batch {batch_size}, chunk {chunk}, {threads} threads, window {window}"
                    );
                }
            }

            // stopping early hands over no further batches
            let stopped = run(make(4).with_window(3), batch_size, 2);
            assert!(stopped[..] == expected[..2]);
        }
    }

    #[test]
    #[should_panic(expected = "A data mapping thread panicked")]
    fn mapping_panics_propagate() {
        let inputs = ModelInputs::default().add_dense("t", (1, 1));
        let mapper = ModelInputsMapper::build(&inputs, |x: &u32, _: Step, t: &mut [f32]| {
            assert!(*x != 12_345, "bad datapoint");
            t[0] = *x as f32;
        });
        let data = Arc::new((0..50_000u32).collect::<Vec<_>>());
        let pool = HostPool::new(Device::<MockGpu>::new(0).unwrap());
        let loader = ReadMapLoader::new(Chunks(data, 50_000), mapper, 4);
        let _ = loader.map_batches(&pool, Step::new(1, 0, 10, 3), 4096, |_| false);
    }
}
