//! TPUs, through XLA and the PJRT C API (which other XLA backends also provide, e.g. for CPUs).
//!
//! The main differences from a GPU:
//! - All of the chips of a machine act as a single device. Each holds a copy of everything, other
//!   than batches which are split between them, see [`Device::replicas`](super::Device::replicas).
//! - Kernels are StableHLO programs, see [`stablehlo`](crate::stablehlo). They are compiled when
//!   first launched, as batches might need encoding in a way that depends on their contents.
//! - Device memory is immutable, and can only be allocated by filling it. So a device pointer here
//!   refers to an [`Allocation`], the contents of which get replaced whenever it is written to. Work
//!   already queued carries on using the old contents, so there is never a need to wait for it.

mod pjrt;

use std::{
    collections::BTreeMap,
    ffi::{CStr, c_char, c_int, c_uint, c_void},
    path::PathBuf,
    ptr, slice,
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

use bullet_compiler::tensor::DType;

use crate::{
    runtime::{
        Dialect, Dim3,
        bindings::{DeviceProps, GemmConfig, GpuBindings},
        mock::MockGpu,
    },
    stablehlo::{
        self,
        builder::ElemTy,
        plan::{Encoded, SparsePlan},
        sparse::SparseOp,
    },
};

use pjrt::{Arg, Buffer, Client, Executable};

type Result<T> = std::result::Result<T, String>;

/// All of the TPU chips of this machine
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Tpu;

struct Runtime {
    client: Arc<Client>,
    replicas: usize,
    streams: Mutex<Vec<Weak<Queue>>>,
}

impl Runtime {
    /// The chips can only be opened once per process
    fn get() -> Result<&'static Self> {
        static RUNTIME: OnceLock<Result<Runtime>> = OnceLock::new();
        RUNTIME.get_or_init(Self::new).as_ref().map_err(String::clone)
    }

    fn new() -> Result<Self> {
        let client = Client::new(&find_plugin()?)?;
        let available = client.num_devices();
        let replicas = match std::env::var("BULLET_TPU_CHIPS") {
            Ok(chips) => chips.parse().map_err(|_| format!("Invalid BULLET_TPU_CHIPS: {chips}"))?,
            Err(_) => available,
        };

        if !(1..=available).contains(&replicas) {
            return Err(format!("Requested {replicas} TPU chips, but {available} are available!"));
        }

        Ok(Self { client, replicas, streams: Mutex::default() })
    }

    /// Run `f` for each replica, on their own threads if it's for enough `bytes` to be worthwhile
    fn for_replicas<T: Send>(&self, bytes: usize, f: impl Fn(usize) -> Result<T> + Sync) -> Result<Vec<T>> {
        if bytes < SMALL_COPY || self.replicas == 1 {
            return (0..self.replicas).map(f).collect();
        }

        thread::scope(|s| {
            let threads = (0..self.replicas)
                .map(|r| {
                    let f = &f;
                    s.spawn(move || f(r))
                })
                .collect::<Vec<_>>();
            threads.into_iter().map(|t| t.join().map_err(|_| "Upload panicked!".to_string())?).collect()
        })
    }
}

/// Copies smaller than this are not worth starting a thread for
const SMALL_COPY: usize = 1 << 16;

fn find_plugin() -> Result<PathBuf> {
    if let Ok(path) = std::env::var("TPU_LIBRARY_PATH") {
        return Ok(path.into());
    }

    let code = "import libtpu, os; print(os.path.join(os.path.dirname(libtpu.__file__), 'libtpu.so'))";
    let out = std::process::Command::new("python3").args(["-c", code]).output();
    let path = out.ok().filter(|out| out.status.success());
    let path = path.map(|out| PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()));
    path.filter(|path| path.exists()).ok_or_else(|| {
        "Could not find the TPU driver! Install the `libtpu` Python package or set TPU_LIBRARY_PATH.".to_string()
    })
}

/// Something queued on a stream
pub struct Work {
    kind: WorkKind,
    done: AtomicBool,
}

enum WorkKind {
    Device(pjrt::Event),
    Copy(Mutex<Option<JoinHandle<Result<()>>>>),
}

impl Work {
    fn new(kind: WorkKind) -> Arc<Self> {
        Arc::new(Self { kind, done: AtomicBool::new(false) })
    }

    fn wait(&self) -> Result<()> {
        match &self.kind {
            WorkKind::Device(event) => event.wait()?,
            WorkKind::Copy(thread) => {
                // anyone else waiting needs to do so until it has actually been joined
                let mut thread = thread.lock().unwrap();
                if let Some(thread) = thread.take() {
                    thread.join().map_err(|_| "Copy panicked!".to_string())??;
                }
            }
        }

        self.done.store(true, Ordering::Release);
        Ok(())
    }
}

/// Work that has been queued on a stream, and not yet been waited for
#[derive(Default)]
pub struct Queue(Mutex<Vec<Arc<Work>>>);

impl Queue {
    fn push(&self, kind: WorkKind) -> Arc<Work> {
        let work = Work::new(kind);
        self.0.lock().unwrap().push(work.clone());
        work
    }

    fn pending(&self) -> Vec<Arc<Work>> {
        let mut queue = self.0.lock().unwrap();
        queue.retain(|work| !work.done.load(Ordering::Acquire));
        queue.clone()
    }

    fn sync(&self) -> Result<()> {
        self.pending().iter().try_for_each(|work| work.wait())
    }
}

/// How something is stored in device memory
#[derive(Clone, PartialEq)]
enum Layout {
    /// Same on every chip
    Copies,
    /// Split between the chips
    Split,
    /// Sparse indices, split between the chips and encoded
    Encoded(Arc<SparsePlan>),
}

struct DeviceData {
    layout: Layout,
    dtype: DType,
    /// For each chip, a single buffer or the three that make up an encoding
    buffers: Vec<Vec<Buffer>>,
}

#[derive(Clone)]
enum Contents {
    Zeros,
    Host(Arc<[u8]>),
    Device(Arc<DeviceData>),
}

/// What device pointers point to
pub struct Allocation {
    bytes: usize,
    state: Mutex<State>,
}

struct State {
    contents: Contents,
    /// Copy that is going to set the contents
    pending: Option<Arc<Work>>,
    /// The last kernel (and which of its arguments) this was an input of, which is most likely also
    /// the next, so anything copied from the host can immediately be laid out how it needs
    user: Option<(Weak<Program>, usize)>,
}

impl Allocation {
    /// Get the current contents, once they have been set
    fn contents(&self) -> Result<Contents> {
        loop {
            let state = self.state.lock().unwrap();
            let Some(work) = state.pending.clone() else { return Ok(state.contents.clone()) };
            drop(state);

            let result = work.wait();
            let mut state = self.state.lock().unwrap();
            if state.pending.as_ref().is_some_and(|pending| Arc::ptr_eq(pending, &work)) {
                state.pending = None;
            }
            result?;
        }
    }

    fn set(&self, contents: Contents) {
        self.state.lock().unwrap().contents = contents;
    }

    /// Start copying to `dst`
    unsafe fn read(&self, dst: *mut u8, bytes: usize) -> Result<Vec<pjrt::Event>> {
        assert!(bytes <= self.bytes);

        match self.contents()? {
            Contents::Zeros => unsafe { dst.write_bytes(0, bytes) },
            Contents::Host(data) => unsafe { dst.copy_from_nonoverlapping(data.as_ptr(), bytes) },
            Contents::Device(_) if bytes != self.bytes => {
                let mut all = vec![0; self.bytes];
                unsafe {
                    self.read(all.as_mut_ptr(), self.bytes)?.iter().try_for_each(pjrt::Event::wait)?;
                    dst.copy_from_nonoverlapping(all.as_ptr(), bytes);
                }
            }
            Contents::Device(data) => {
                let parts = match data.layout {
                    Layout::Copies => 1,
                    Layout::Split => data.buffers.len(),
                    Layout::Encoded(_) => return Err("Cannot read back an encoded batch!".into()),
                };

                let part = bytes / parts;
                let copy = |i: usize| unsafe { data.buffers[i][0].copy_to_host(dst.add(i * part).cast(), part) };
                return (0..parts).map(copy).collect();
            }
        }

        Ok(Vec::new())
    }

    fn to_vec(&self) -> Result<Vec<u8>> {
        let mut data = vec![0; self.bytes];
        unsafe { self.read(data.as_mut_ptr(), self.bytes)?.iter().try_for_each(pjrt::Event::wait)? };
        Ok(data)
    }

    /// Change part of the contents, via the host
    fn modify(&self, f: impl FnOnce(&mut [u8])) -> Result<()> {
        let mut data = self.to_vec()?;
        f(&mut data);
        self.set(Contents::Host(data.into()));
        Ok(())
    }

    unsafe fn write(&self, src: *const u8, bytes: usize) -> Result<()> {
        let src = unsafe { slice::from_raw_parts(src, bytes) };

        if bytes != self.bytes {
            return self.modify(|data| data[..bytes].copy_from_slice(src));
        }

        let user = self.state.lock().unwrap().user.clone();
        let user = user.and_then(|(program, arg)| program.upgrade().map(|program| (program, arg)));
        self.set(match user {
            Some((program, arg)) => Contents::Device(program.upload(arg, src)?),
            None => Contents::Host(src.into()),
        });
        Ok(())
    }
}

/// Raw pointer that may be sent to another thread
#[derive(Clone, Copy)]
struct SendPtr(*const u8);
unsafe impl Send for SendPtr {}

impl SendPtr {
    fn get(self) -> *const u8 {
        self.0
    }
}

type CurrentPlan = Mutex<Option<Arc<SparsePlan>>>;

/// A kernel
pub struct Program {
    source: stablehlo::Program,
    /// Arguments that get encoded, with the most recent plan for doing so
    sparse: BTreeMap<usize, (SparseOp, CurrentPlan)>,
    compiled: Mutex<Vec<Compiled>>,
    /// Encodings no longer in use, as allocating memory for new ones is slow
    spare: Mutex<Vec<Encoded>>,
}

/// Versions of a program are different in how their inputs are encoded
struct Compiled {
    plans: Vec<Arc<SparsePlan>>,
    executable: Arc<Executable>,
}

fn dtype_of(elem: ElemTy) -> Result<DType> {
    [DType::F32, DType::F16, DType::Bf16, DType::I32]
        .into_iter()
        .find(|&dtype| stablehlo::elem(dtype) == elem)
        .ok_or_else(|| format!("Unsupported type: {elem}"))
}

impl Program {
    /// Sparse inputs with fewer features than this are not worth encoding, and neither is a single
    /// position, as that would mean compiling again for each that needs a different encoding
    const MIN_FEATURES: usize = 1024;

    fn new(source: &str) -> Result<Self> {
        let source = source.parse::<stablehlo::Program>()?;
        let mut sparse = source.sparse_inputs()?;
        sparse.retain(|_, op| op.cols >= Self::MIN_FEATURES && op.batch > 1);
        let sparse = sparse.into_iter().map(|(arg, op)| (arg, (op, Mutex::default()))).collect();
        Ok(Self { source, sparse, compiled: Mutex::default(), spare: Mutex::default() })
    }

    /// Copy to the device, in the layout wanted for this argument
    fn upload(&self, arg: usize, src: &[u8]) -> Result<Arc<DeviceData>> {
        let runtime = Runtime::get()?;
        let dtype = dtype_of(self.source.args[arg].ty.elem)?;

        if let Some((op, plan)) = self.sparse.get(&arg) {
            // SAFETY: bullet's host buffers of i32s are aligned as such
            let (prefix, indices, _) = unsafe { src.align_to::<i32>() };
            assert!(prefix.is_empty());
            return self.upload_encoded(indices, *op, plan);
        }

        let split = self.source.args[arg].batch && runtime.replicas > 1;
        let part = if split { src.len() / runtime.replicas } else { src.len() };
        let buffers = runtime.for_replicas(src.len(), |r| {
            let src = if split { &src[r * part..(r + 1) * part] } else { src };
            let buffer = unsafe { runtime.client.upload(src.as_ptr().cast(), dtype, part / dtype.bytes(), r)? };
            Ok(vec![buffer])
        })?;

        let layout = if split { Layout::Split } else { Layout::Copies };
        Ok(Arc::new(DeviceData { layout, dtype, buffers }))
    }

    fn upload_encoded(&self, indices: &[i32], op: SparseOp, current_plan: &CurrentPlan) -> Result<Arc<DeviceData>> {
        let runtime = Runtime::get()?;
        let shards = indices.chunks_exact(indices.len() / runtime.replicas).collect::<Vec<_>>();

        loop {
            let plan = current_plan.lock().unwrap().clone();

            if let Some(plan) = &plan {
                let buffers = runtime.for_replicas(usize::MAX, |r| {
                    let mut encoded = self.spare.lock().unwrap().pop().unwrap_or_default();
                    let fits = plan.try_encode_into(shards[r], &mut encoded);
                    let buffers = fits.then(|| {
                        [&encoded.hot, &encoded.cold_pos, &encoded.cold_id]
                            .into_iter()
                            .map(|x| unsafe { runtime.client.upload(x.as_ptr().cast(), DType::I32, x.len(), r) })
                            .collect::<Result<Vec<_>>>()
                    });
                    self.spare.lock().unwrap().push(encoded);
                    buffers.transpose()
                })?;

                if let Some(buffers) = buffers.into_iter().collect() {
                    let layout = Layout::Encoded(plan.clone());
                    return Ok(Arc::new(DeviceData { layout, dtype: DType::I32, buffers }));
                }
            }

            let mut current_plan = current_plan.lock().unwrap();
            // some other batch may have already changed it
            if *current_plan == plan {
                let plan = SparsePlan::for_batch(plan.as_deref(), &shards, op.cols, op.nnz);
                *current_plan = Some(Arc::new(plan));
            }
        }
    }

    /// Get an input on the device in the layout wanted for this argument
    fn input(self: &Arc<Self>, arg: usize, allocation: &Allocation) -> Result<Arc<DeviceData>> {
        let ProgramArg { dtype, split, sparse } = self.arg(arg)?;
        let contents = allocation.contents()?;
        allocation.state.lock().unwrap().user = Some((Arc::downgrade(self), arg));

        if let Contents::Device(data) = &contents {
            let usable = match &data.layout {
                Layout::Copies => !split && sparse.is_none(),
                Layout::Split => split && sparse.is_none(),
                Layout::Encoded(plan) => sparse.is_some_and(|op| (plan.vocab, plan.nnz) == (op.cols, op.nnz)),
            };

            if usable && data.dtype == dtype {
                return Ok(data.clone());
            }
        }

        let data = match contents {
            Contents::Host(data) if data.as_ptr().cast::<i32>().is_aligned() => self.upload(arg, &data)?,
            _ => {
                // aligned, unlike a `Vec<u8>` is guaranteed to be
                let mut data = vec![0i32; allocation.bytes.div_ceil(4)];
                let dst = data.as_mut_ptr().cast::<u8>();
                unsafe {
                    allocation.read(dst, allocation.bytes)?.iter().try_for_each(pjrt::Event::wait)?;
                    self.upload(arg, slice::from_raw_parts(dst, allocation.bytes))?
                }
            }
        };

        allocation.set(Contents::Device(data.clone()));
        Ok(data)
    }

    fn arg(&self, arg: usize) -> Result<ProgramArg> {
        let source = &self.source.args[arg];
        Ok(ProgramArg {
            dtype: dtype_of(source.ty.elem)?,
            split: source.batch && Runtime::get()?.replicas > 1,
            sparse: self.sparse.get(&arg).map(|x| x.0),
        })
    }

    fn executable(&self, plans: Vec<Arc<SparsePlan>>) -> Result<Arc<Executable>> {
        let mut compiled = self.compiled.lock().unwrap();
        if let Some(found) = compiled.iter().find(|x| x.plans == plans) {
            return Ok(found.executable.clone());
        }

        let runtime = Runtime::get()?;
        let by_arg = self.sparse.keys().copied().zip(plans.iter().map(|plan| plan.as_ref())).collect();
        let module = self.source.module(&by_arg, runtime.replicas)?;
        let executable = runtime.client.compile(&module, runtime.replicas, self.source.num_outputs())?;
        let executable = Arc::new(executable);

        // batches made with the previous plans may still be about to be used
        if compiled.len() == 4 {
            compiled.remove(0);
        }
        compiled.push(Compiled { plans, executable: executable.clone() });
        Ok(executable)
    }

    fn launch(self: &Arc<Self>, args: &[&Allocation], queue: &Queue) -> Result<()> {
        let mut inputs = BTreeMap::new();
        let mut plans = Vec::new();
        for (i, arg) in self.source.args.iter().enumerate() {
            let expected = arg.ty.size() * dtype_of(arg.ty.elem)?.bytes();
            let parts = if arg.batch { Runtime::get()?.replicas } else { 1 };
            if args[i].bytes != expected * parts {
                return Err(format!("Argument {i} has {} bytes, but expected {}!", args[i].bytes, expected * parts));
            }

            if arg.read {
                let input = self.input(i, args[i])?;
                if let Layout::Encoded(plan) = &input.layout {
                    plans.push(plan.clone());
                }
                inputs.insert(i, input);
            }
        }

        let executable = self.executable(plans)?;

        // the memory of anything that will be overwritten can be reused, unless used elsewhere
        let mut lists = (0..Runtime::get()?.replicas).map(|_| Vec::new()).collect::<Vec<_>>();
        let mut reused = BTreeMap::new();
        for (&i, input) in inputs.iter_mut().filter(|(i, _)| self.source.args[**i].written) {
            args[i].set(Contents::Zeros);
            if let Some(data) = Arc::get_mut(input) {
                reused.insert(i, std::mem::take(&mut data.buffers));
            }
        }

        for (i, input) in &inputs {
            match reused.remove(i) {
                Some(buffers) => {
                    for (list, buffers) in lists.iter_mut().zip(buffers) {
                        list.extend(buffers.into_iter().map(Arg::Donated));
                    }
                }
                None => {
                    for (list, buffers) in lists.iter_mut().zip(&input.buffers) {
                        list.extend(buffers.iter().map(Arg::Borrowed));
                    }
                }
            }
        }

        let (outputs, events) = executable.launch(lists)?;
        for event in events {
            queue.push(WorkKind::Device(event));
        }

        let mut outputs = outputs.into_iter().map(Vec::into_iter).collect::<Vec<_>>();
        for (i, arg) in self.source.args.iter().enumerate().filter(|(_, arg)| arg.written) {
            let buffers = outputs.iter_mut().map(|outputs| outputs.next().map(|x| vec![x])).collect::<Option<_>>();
            let buffers = buffers.ok_or("Missing outputs!")?;
            let data = DeviceData { layout: Layout::Copies, dtype: dtype_of(arg.ty.elem)?, buffers };
            args[i].set(Contents::Device(Arc::new(data)));
        }

        Ok(())
    }
}

/// What a kernel needs an argument to be
struct ProgramArg {
    dtype: DType,
    split: bool,
    sparse: Option<SparseOp>,
}

unsafe fn queue_of(stream: *const Queue) -> &'static Queue {
    unsafe { &*stream }
}

static NO_BLAS: &str = "XLA does matrix multiplication itself!";

#[allow(unused)]
impl GpuBindings for Tpu {
    type Err = String;
    type Dev = ();
    type Ptr = Pointer;
    type Ctx = ();
    type Stream = *const Queue;
    type Event = *const Mutex<Option<Vec<Arc<Work>>>>;
    type Graph = ();
    type BlasHandle = ();
    type Kernel = *const Program;
    type Module = *const Program;

    unsafe fn driver_init() -> Result<()> {
        Runtime::get().map(|_| ())
    }

    unsafe fn device_get(ordinal: c_int) -> Result<()> {
        Ok(())
    }

    unsafe fn device_count() -> Result<c_int> {
        Ok(1)
    }

    unsafe fn device_props(device: ()) -> Result<DeviceProps> {
        let Runtime { client, replicas, .. } = Runtime::get()?;
        Ok(DeviceProps {
            name: format!("{} x{replicas}", client.device_kind()?),
            warp_size: None,
            stream_mem_alloc: false,
            vec_atomics: false,
            graphs: false,
            arch: None,
            dialect: Dialect::StableHlo,
            is_rocm: false,
        })
    }

    unsafe fn device_replicas(device: ()) -> usize {
        Runtime::get().map_or(1, |runtime| runtime.replicas)
    }

    unsafe fn device_can_access_peer(device: (), peer: ()) -> Result<bool> {
        Ok(false)
    }

    unsafe fn context_create(device: ()) -> Result<()> {
        Ok(())
    }

    unsafe fn context_destroy(device: ()) -> Result<()> {
        Ok(())
    }

    unsafe fn context_set(ctx: ()) -> Result<()> {
        Ok(())
    }

    unsafe fn context_sync() -> Result<()> {
        let mut streams = Runtime::get()?.streams.lock().unwrap();
        streams.retain(|stream| stream.strong_count() > 0);
        let streams = streams.clone();
        streams.iter().filter_map(Weak::upgrade).try_for_each(|stream| stream.sync())
    }

    unsafe fn context_enable_peer_access(peer: ()) -> Result<()> {
        Err("Only one device!".into())
    }

    unsafe fn context_disable_peer_access(peer: ()) -> Result<()> {
        Err("Only one device!".into())
    }

    unsafe fn context_malloc(bytes: usize) -> Result<Pointer> {
        let state = State { contents: Contents::Zeros, pending: None, user: None };
        Ok(Pointer(Arc::into_raw(Arc::new(Allocation { bytes, state: Mutex::new(state) }))))
    }

    unsafe fn context_free(dev_ptr: Pointer) -> Result<()> {
        drop(unsafe { Arc::from_raw(dev_ptr.0) });
        Ok(())
    }

    unsafe fn context_memset(dev_ptr: Pointer, bytes: usize, value: u8) -> Result<()> {
        let allocation = unsafe { dev_ptr.get() };
        if bytes == allocation.bytes && value == 0 {
            allocation.contents()?;
            allocation.set(Contents::Zeros);
            return Ok(());
        }
        allocation.modify(|data| data[..bytes].fill(value))
    }

    unsafe fn context_memcpy_d2h(dst: *mut c_void, src: Pointer, bytes: usize) -> Result<()> {
        unsafe { src.get().read(dst.cast(), bytes)?.iter().try_for_each(pjrt::Event::wait) }
    }

    unsafe fn context_memcpy_h2d(dst: Pointer, src: *const c_void, bytes: usize) -> Result<()> {
        let allocation = unsafe { dst.get() };
        allocation.contents()?;
        unsafe { allocation.write(src.cast(), bytes) }
    }

    unsafe fn host_malloc(bytes: usize) -> Result<*mut c_void> {
        unsafe { MockGpu::host_malloc(bytes) }
    }

    unsafe fn host_free(ptr: *mut c_void, bytes: usize) -> Result<()> {
        unsafe { MockGpu::host_free(ptr, bytes) }
    }

    unsafe fn stream_create() -> Result<Self::Stream> {
        let queue = Arc::new(Queue::default());
        Runtime::get()?.streams.lock().unwrap().push(Arc::downgrade(&queue));
        Ok(Arc::into_raw(queue))
    }

    unsafe fn stream_destroy(stream: Self::Stream) -> Result<()> {
        drop(unsafe { Arc::from_raw(stream) });
        Ok(())
    }

    unsafe fn stream_sync(stream: Self::Stream) -> Result<()> {
        unsafe { queue_of(stream) }.sync()
    }

    unsafe fn stream_malloc(stream: Self::Stream, bytes: usize) -> Result<Pointer> {
        unsafe { Self::context_malloc(bytes) }
    }

    unsafe fn stream_free(stream: Self::Stream, dev_ptr: Pointer) -> Result<()> {
        unsafe { Self::context_free(dev_ptr) }
    }

    unsafe fn stream_memset(stream: Self::Stream, dev_ptr: Pointer, bytes: usize, value: u8) -> Result<()> {
        unsafe { Self::context_memset(dev_ptr, bytes, value) }
    }

    unsafe fn stream_memcpy_d2h(stream: Self::Stream, dst: *mut c_void, src: Pointer, bytes: usize) -> Result<()> {
        for event in unsafe { src.get().read(dst.cast(), bytes)? } {
            unsafe { queue_of(stream) }.push(WorkKind::Device(event));
        }
        Ok(())
    }

    unsafe fn stream_memcpy_h2d(stream: Self::Stream, dst: Pointer, src: *const c_void, bytes: usize) -> Result<()> {
        if bytes < SMALL_COPY || bytes != unsafe { dst.get() }.bytes {
            return unsafe { Self::context_memcpy_h2d(dst, src, bytes) };
        }

        let allocation = unsafe { dst.share() };
        allocation.contents()?;

        // `src` is valid until the stream is synced, which waits for this
        let (src, target) = (SendPtr(src.cast()), allocation.clone());
        let copy = thread::spawn(move || unsafe { target.write(src.get(), bytes) });
        let work = unsafe { queue_of(stream) }.push(WorkKind::Copy(Mutex::new(Some(copy))));
        allocation.state.lock().unwrap().pending = Some(work);
        Ok(())
    }

    unsafe fn stream_memcpy_d2d(
        stream: Self::Stream,
        dst: Pointer,
        dst_offset: usize,
        src: Pointer,
        src_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        let (dst, src) = unsafe { (dst.get(), src.get()) };
        if dst.bytes == bytes && src.bytes == bytes {
            dst.contents()?;
            dst.set(src.contents()?);
            return Ok(());
        }

        let src = src.to_vec()?;
        dst.modify(|dst| dst[dst_offset..dst_offset + bytes].copy_from_slice(&src[src_offset..src_offset + bytes]))
    }

    unsafe fn stream_memcpy_peer(
        stream: Self::Stream,
        dst: Pointer,
        dst_ctx: (),
        dst_offset: usize,
        src: Pointer,
        src_ctx: (),
        src_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        Err("Only one device!".into())
    }

    unsafe fn event_create() -> Result<Self::Event> {
        Ok(Box::into_raw(Box::default()))
    }

    unsafe fn event_destroy(event: Self::Event) -> Result<()> {
        drop(unsafe { Box::from_raw(event.cast_mut()) });
        Ok(())
    }

    unsafe fn event_record(event: Self::Event, stream: Self::Stream) -> Result<()> {
        *unsafe { &*event }.lock().unwrap() = Some(unsafe { queue_of(stream) }.pending());
        Ok(())
    }

    unsafe fn event_sync(event: Self::Event) -> Result<()> {
        let work = unsafe { &*event }.lock().unwrap().clone();
        work.ok_or("Synced an event that was never recorded!")?.iter().try_for_each(|work| work.wait())
    }

    /// Anything that uses the result of other work waits for it regardless
    unsafe fn stream_wait_event(stream: Self::Stream, event: Self::Event) -> Result<()> {
        Ok(())
    }

    unsafe fn kernel_load(kernel: Self::Kernel) -> Result<()> {
        Ok(())
    }

    unsafe fn kernel_destroy(kernel: Self::Kernel) -> Result<()> {
        Ok(())
    }

    unsafe fn kernel_launch(
        func: Self::Kernel,
        stream: Self::Stream,
        gdim: Dim3,
        bdim: Dim3,
        args: &mut [*mut c_void],
        smem: c_uint,
    ) -> Result<()> {
        unsafe {
            Arc::increment_strong_count(func);
            let program = Arc::from_raw(func);
            let args = args.iter().map(|arg| (*arg.cast::<Pointer>()).get()).collect::<Vec<_>>();
            program.launch(&args, queue_of(stream))
        }
    }

    unsafe fn module_create(code: *const c_void) -> Result<Self::Module> {
        let source = unsafe { CStr::from_ptr(code.cast()) }.to_str().map_err(|e| e.to_string())?;
        Ok(Arc::into_raw(Arc::new(Program::new(source)?)))
    }

    unsafe fn module_destroy(module: Self::Module) -> Result<()> {
        drop(unsafe { Arc::from_raw(module) });
        Ok(())
    }

    /// Each module is a single kernel
    unsafe fn module_get_kernel(module: Self::Module, kernel_name: &CStr) -> Result<Self::Kernel> {
        Ok(module)
    }

    unsafe fn program_compile(
        source_code: &CStr,
        num_options: c_int,
        options: *const *const c_char,
    ) -> Result<Vec<c_char>> {
        Ok(source_code.to_bytes_with_nul().iter().map(|&x| x as c_char).collect())
    }

    unsafe fn blas_create() -> Result<()> {
        Err(NO_BLAS.into())
    }

    unsafe fn blas_destroy(handle: ()) -> Result<()> {
        Err(NO_BLAS.into())
    }

    unsafe fn blas_set_stream(handle: (), stream: Self::Stream) -> Result<()> {
        Err(NO_BLAS.into())
    }

    unsafe fn blas_gemm(handle: (), config: GemmConfig, a: Pointer, b: Pointer, c: Pointer) -> Result<()> {
        Err(NO_BLAS.into())
    }

    unsafe fn blas_gemm_batched(
        handle: (),
        batch_size: c_int,
        config: GemmConfig,
        a: Pointer,
        b: Pointer,
        c: Pointer,
    ) -> Result<()> {
        Err(NO_BLAS.into())
    }
}

/// Device pointer
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Pointer(*const Allocation);

impl Default for Pointer {
    fn default() -> Self {
        Self(ptr::null())
    }
}

impl Pointer {
    unsafe fn get<'a>(self) -> &'a Allocation {
        unsafe { &*self.0 }
    }

    unsafe fn share(self) -> Arc<Allocation> {
        unsafe {
            Arc::increment_strong_count(self.0);
            Arc::from_raw(self.0)
        }
    }
}
