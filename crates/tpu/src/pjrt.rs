//! Minimal safe wrapper over the PJRT C API.
//!
//! Only the handful of entry points bullet needs are wrapped: creating a client from a plugin
//! (`libtpu.so` on TPU hosts, a CPU plugin for local testing), compiling StableHLO, moving
//! buffers between host and device and executing compiled programs on one or more devices.

use std::{
    ffi::c_void,
    mem::{offset_of, size_of},
    path::Path,
    ptr, slice,
    sync::Arc,
};

use bullet_compiler::tensor::{bf16, f16};

use crate::pjrt_sys::*;

pub type Result<T> = std::result::Result<T, String>;

macro_rules! args {
    ($ty:ty) => {{
        // SAFETY: all PJRT argument structs are plain C structs for which zero is a valid value
        let mut args: $ty = unsafe { std::mem::zeroed() };
        args.struct_size = size_of::<$ty>();
        args
    }};
}

macro_rules! call {
    ($api:expr, $func:ident, $args:expr) => {{
        let api: &Api = &$api;
        match api.func(offset_of!(PJRT_Api, $func), api.raw().$func, stringify!($func)) {
            // SAFETY: the function pointer comes from the plugin's API table and `$args` is a
            // correctly sized argument struct for it
            Ok(func) => api.check(unsafe { func($args) }),
            Err(e) => Err(e),
        }
    }};
}

/// A loaded PJRT plugin.
pub struct Api {
    _lib: libloading::Library,
    raw: *const PJRT_Api,
}

// SAFETY: the PJRT C API is required to be thread-safe
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

impl Api {
    /// Load a PJRT plugin shared library and initialise it.
    pub fn load(path: impl AsRef<Path>) -> Result<Arc<Self>> {
        let path = path.as_ref();

        // SAFETY: loading a PJRT plugin runs its initialisers, which is the intended use
        let lib = unsafe { libloading::Library::new(path) }.map_err(|e| format!("Loading {path:?}: {e}"))?;

        // SAFETY: `GetPjrtApi` has this signature in every PJRT plugin
        let raw = unsafe {
            let get: libloading::Symbol<unsafe extern "C" fn() -> *const PJRT_Api> =
                lib.get(b"GetPjrtApi\0").map_err(|e| format!("GetPjrtApi missing: {e}"))?;
            get()
        };

        if raw.is_null() {
            return Err("GetPjrtApi returned null".into());
        }

        let api = Arc::new(Self { _lib: lib, raw });

        let version = api.version();
        if version.0 != PJRT_API_MAJOR as i32 {
            return Err(format!("Unsupported PJRT major version {}", version.0));
        }

        if api.has(offset_of!(PJRT_Api, PJRT_Plugin_Initialize)) && api.raw().PJRT_Plugin_Initialize.is_some() {
            let mut args = args!(PJRT_Plugin_Initialize_Args);
            call!(api, PJRT_Plugin_Initialize, &mut args)?;
        }

        Ok(api)
    }

    fn raw(&self) -> &PJRT_Api {
        // SAFETY: the plugin keeps its API table alive for as long as the library is loaded
        unsafe { &*self.raw }
    }

    /// (major, minor) version of the plugin's C API.
    pub fn version(&self) -> (i32, i32) {
        let v = &self.raw().pjrt_api_version;
        (v.major_version, v.minor_version)
    }

    /// First entry of the plugin's extension list (null if it has none).
    pub(crate) fn extension_start(&self) -> *mut PJRT_Extension_Base {
        self.raw().extension_start
    }

    fn has(&self, offset: usize) -> bool {
        offset < self.raw().struct_size
    }

    fn func<F>(&self, offset: usize, func: Option<F>, name: &str) -> Result<F> {
        if !self.has(offset) {
            return Err(format!("{name} is not provided by this PJRT plugin (API too old)"));
        }

        func.ok_or_else(|| format!("{name} is not implemented by this PJRT plugin"))
    }

    fn check(&self, err: *mut PJRT_Error) -> Result<()> {
        if err.is_null() {
            return Ok(());
        }

        let mut args = args!(PJRT_Error_Message_Args);
        args.error = err;
        let msg = match self.raw().PJRT_Error_Message {
            Some(f) => unsafe {
                f(&mut args);
                let bytes = slice::from_raw_parts(args.message as *const u8, args.message_size);
                String::from_utf8_lossy(bytes).into_owned()
            },
            None => "unknown PJRT error".to_string(),
        };

        let mut destroy = args!(PJRT_Error_Destroy_Args);
        destroy.error = err;
        if let Some(f) = self.raw().PJRT_Error_Destroy {
            unsafe { f(&mut destroy) };
        }

        Err(msg)
    }

    fn await_event(&self, event: *mut PJRT_Event) -> Result<()> {
        if event.is_null() {
            return Ok(());
        }

        let mut args = args!(PJRT_Event_Await_Args);
        args.event = event;
        let res = call!(self, PJRT_Event_Await, &mut args);

        let mut destroy = args!(PJRT_Event_Destroy_Args);
        destroy.event = event;
        let _ = call!(self, PJRT_Event_Destroy, &mut destroy);

        res
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementType {
    F32,
    F16,
    Bf16,
    I32,
}

impl ElementType {
    fn raw(self) -> PJRT_Buffer_Type {
        match self {
            Self::F32 => PJRT_Buffer_Type::PJRT_Buffer_Type_F32,
            Self::F16 => PJRT_Buffer_Type::PJRT_Buffer_Type_F16,
            Self::Bf16 => PJRT_Buffer_Type::PJRT_Buffer_Type_BF16,
            Self::I32 => PJRT_Buffer_Type::PJRT_Buffer_Type_S32,
        }
    }

    pub fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }
}

/// Plain-old-data element types that can be transferred to and from devices.
pub trait Element: Copy + Default + Send + Sync + 'static {
    const TYPE: ElementType;
}

impl Element for f32 {
    const TYPE: ElementType = ElementType::F32;
}

impl Element for f16 {
    const TYPE: ElementType = ElementType::F16;
}

impl Element for bf16 {
    const TYPE: ElementType = ElementType::Bf16;
}

impl Element for i32 {
    const TYPE: ElementType = ElementType::I32;
}

#[derive(Clone, Copy)]
pub struct Device(*mut PJRT_Device);

// SAFETY: device handles are owned by the client and immutable
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

pub struct Client {
    api: Arc<Api>,
    raw: *mut PJRT_Client,
    devices: Vec<Device>,
}

// SAFETY: the PJRT C API is required to be thread-safe
unsafe impl Send for Client {}
unsafe impl Sync for Client {}

impl Drop for Client {
    fn drop(&mut self) {
        let mut args = args!(PJRT_Client_Destroy_Args);
        args.client = self.raw;
        let _ = call!(self.api, PJRT_Client_Destroy, &mut args);
    }
}

/// Options used when compiling a program.
#[derive(Clone, Debug)]
pub struct CompileOptions {
    /// Number of devices the program runs on, each with its own copy of every argument.
    pub num_replicas: usize,
    /// Number of results of the program's main function (per device).
    pub num_outputs: usize,
}

impl Client {
    pub fn new(api: Arc<Api>) -> Result<Arc<Self>> {
        let mut args = args!(PJRT_Client_Create_Args);
        call!(api, PJRT_Client_Create, &mut args)?;
        let raw = args.client;

        let mut dargs = args!(PJRT_Client_AddressableDevices_Args);
        dargs.client = raw;
        call!(api, PJRT_Client_AddressableDevices, &mut dargs)?;
        let devices = if dargs.num_addressable_devices == 0 {
            Vec::new()
        } else {
            // SAFETY: the plugin returns an array of `num_addressable_devices` device pointers
            unsafe { slice::from_raw_parts(dargs.addressable_devices, dargs.num_addressable_devices) }
                .iter()
                .map(|&d| Device(d))
                .collect()
        };

        let mut client = Self { api, raw, devices };
        let mut ids = Vec::new();
        for d in &client.devices {
            ids.push((client.device_id(*d)?, *d));
        }
        ids.sort_by_key(|x| x.0);
        client.devices = ids.into_iter().map(|x| x.1).collect();
        Ok(Arc::new(client))
    }

    fn description(&self, device: Device) -> Result<*mut PJRT_DeviceDescription> {
        let mut args = args!(PJRT_Device_GetDescription_Args);
        args.device = device.0;
        call!(self.api, PJRT_Device_GetDescription, &mut args)?;
        Ok(args.device_description)
    }

    /// Global id of a device (replica `i` of a program runs on the device with id `i`).
    pub fn device_id(&self, device: Device) -> Result<i32> {
        let mut args = args!(PJRT_DeviceDescription_Id_Args);
        args.device_description = self.description(device)?;
        call!(self.api, PJRT_DeviceDescription_Id, &mut args)?;
        Ok(args.id)
    }

    pub fn device_kind(&self, device: Device) -> Result<String> {
        let mut args = args!(PJRT_DeviceDescription_Kind_Args);
        args.device_description = self.description(device)?;
        call!(self.api, PJRT_DeviceDescription_Kind, &mut args)?;
        // SAFETY: the string lives as long as the device description
        let bytes = unsafe { slice::from_raw_parts(args.device_kind as *const u8, args.device_kind_size) };
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    pub fn api(&self) -> &Arc<Api> {
        &self.api
    }

    pub fn devices(&self) -> &[Device] {
        &self.devices
    }

    pub fn platform_name(&self) -> Result<String> {
        let mut args = args!(PJRT_Client_PlatformName_Args);
        args.client = self.raw;
        call!(self.api, PJRT_Client_PlatformName, &mut args)?;
        // SAFETY: the plugin returns a string with the lifetime of the client
        let bytes = unsafe { slice::from_raw_parts(args.platform_name as *const u8, args.platform_name_size) };
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    /// Compile a StableHLO module given in MLIR text format.
    pub fn compile(self: &Arc<Self>, mlir: &str, options: &CompileOptions) -> Result<Executable> {
        // Some plugins (libtpu's PJRT 0.69) read the code as a NUL-terminated string despite
        // `code_size`, so both strings carry a terminator that is not counted in their sizes.
        let format = b"mlir\0";
        let code = [mlir.as_bytes(), b"\0"].concat();
        let mut program = args!(PJRT_Program);
        program.code = code.as_ptr() as *mut _;
        program.code_size = mlir.len();
        program.format = format.as_ptr() as *const _;
        program.format_size = format.len() - 1;

        let opts = encode_compile_options(options);

        let mut args = args!(PJRT_Client_Compile_Args);
        args.client = self.raw;
        args.program = &program;
        args.compile_options = opts.as_ptr() as *const _;
        args.compile_options_size = opts.len();
        call!(self.api, PJRT_Client_Compile, &mut args)?;

        let mut exe = Executable {
            client: self.clone(),
            raw: args.executable,
            num_replicas: options.num_replicas,
            num_outputs: options.num_outputs,
            order: Vec::new(),
        };

        let mut dargs = args!(PJRT_LoadedExecutable_AddressableDevices_Args);
        dargs.executable = exe.raw;
        call!(self.api, PJRT_LoadedExecutable_AddressableDevices, &mut dargs)?;
        // SAFETY: array of `num_addressable_devices` device pointers owned by the executable
        let devices = unsafe { slice::from_raw_parts(dargs.addressable_devices, dargs.num_addressable_devices) };
        for &d in devices {
            let id = self.device_id(Device(d))? as usize;
            if id >= options.num_replicas || self.devices.get(id).map(|x| x.0) != Some(d) {
                return Err(format!("Unexpected device assignment: executable uses device id {id}"));
            }
            exe.order.push(id);
        }
        if exe.order.len() != options.num_replicas {
            return Err(format!("Executable runs on {} devices, expected {}", exe.order.len(), options.num_replicas));
        }

        Ok(exe)
    }

    /// Copy a host slice to a device, returning a 1-dimensional buffer.
    pub fn buffer_from_host<T: Element>(self: &Arc<Self>, data: &[T], device: usize) -> Result<Buffer> {
        self.buffer_from_host_shaped(data, &[data.len() as i64], device)
    }

    /// Copy a host slice to a device, with the given (row-major) dimensions.
    pub fn buffer_from_host_shaped<T: Element>(
        self: &Arc<Self>,
        data: &[T],
        dims: &[i64],
        device: usize,
    ) -> Result<Buffer> {
        assert_eq!(dims.iter().product::<i64>() as usize, data.len());
        let device = *self.devices.get(device).ok_or("Device index out of range")?;

        let mut args = args!(PJRT_Client_BufferFromHostBuffer_Args);
        args.client = self.raw;
        args.data = data.as_ptr() as *const c_void;
        args.type_ = T::TYPE.raw();
        args.dims = dims.as_ptr();
        args.num_dims = dims.len();
        args.host_buffer_semantics = PJRT_HostBufferSemantics::PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
        args.device = device.0;
        call!(self.api, PJRT_Client_BufferFromHostBuffer, &mut args)?;

        // the data is copied during the call; the event (if any) only needs releasing
        self.api.await_event(args.done_with_host_buffer)?;

        Ok(Buffer { client: self.clone(), raw: args.buffer, len: data.len(), ty: T::TYPE })
    }
}

pub struct Buffer {
    client: Arc<Client>,
    raw: *mut PJRT_Buffer,
    len: usize,
    ty: ElementType,
}

// SAFETY: the PJRT C API is required to be thread-safe
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Drop for Buffer {
    fn drop(&mut self) {
        let mut args = args!(PJRT_Buffer_Destroy_Args);
        args.buffer = self.raw;
        let _ = call!(self.client.api, PJRT_Buffer_Destroy, &mut args);
    }
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Buffer<{:?}; {}>", self.ty, self.len)
    }
}

impl Buffer {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn element_type(&self) -> ElementType {
        self.ty
    }

    /// Copy the buffer's contents into `out`, which must have exactly the buffer's length.
    pub fn to_host<T: Element>(&self, out: &mut [T]) -> Result<()> {
        if T::TYPE != self.ty || out.len() != self.len {
            return Err(format!("to_host mismatch: {:?} vs {:?}[{}]", self, T::TYPE, out.len()));
        }

        let mut args = args!(PJRT_Buffer_ToHostBuffer_Args);
        args.src = self.raw;
        args.dst = out.as_mut_ptr() as *mut c_void;
        args.dst_size = std::mem::size_of_val(out);
        call!(self.client.api, PJRT_Buffer_ToHostBuffer, &mut args)?;
        self.client.api.await_event(args.event)
    }

    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        let mut out = vec![T::default(); self.len];
        self.to_host(&mut out)?;
        Ok(out)
    }
}

/// Completion of an asynchronous operation.
pub struct Event {
    raw: *mut PJRT_Event,
    api: Arc<Api>,
}

// SAFETY: the PJRT C API is required to be thread-safe
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    /// Wait for completion (consumes the event).
    pub fn wait(mut self) -> Result<()> {
        let raw = std::mem::replace(&mut self.raw, ptr::null_mut());
        self.api.await_event(raw)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.api.await_event(self.raw);
        }
    }
}

pub struct Executable {
    client: Arc<Client>,
    raw: *mut PJRT_LoadedExecutable,
    num_replicas: usize,
    num_outputs: usize,
    /// Replica (device id) handled by each of the executable's devices, in execution order.
    order: Vec<usize>,
}

// SAFETY: the PJRT C API is required to be thread-safe
unsafe impl Send for Executable {}
unsafe impl Sync for Executable {}

impl Drop for Executable {
    fn drop(&mut self) {
        let mut args = args!(PJRT_LoadedExecutable_Destroy_Args);
        args.executable = self.raw;
        let _ = call!(self.client.api, PJRT_LoadedExecutable_Destroy, &mut args);
    }
}

/// An argument to [`Executable::execute`].
pub enum Arg<'a> {
    /// The buffer is only read.
    Borrowed(&'a Buffer),
    /// The buffer may be donated to (aliased with) an output and is consumed.
    Donated(Buffer),
}

impl Executable {
    pub fn num_replicas(&self) -> usize {
        self.num_replicas
    }

    /// Execute on all replicas, `args[replica][arg]`, returning `outputs[replica][output]`.
    ///
    /// Waits until the computation is complete.
    pub fn execute(&self, args: Vec<Vec<Arg<'_>>>) -> Result<Vec<Vec<Buffer>>> {
        let (outs, events) = self.execute_async(args)?;
        for event in events {
            event.wait()?;
        }
        Ok(outs)
    }

    /// Launch without waiting. Output buffers can be used immediately (PJRT orders dependent
    /// work); the returned events complete when each device has finished. Borrowed arguments
    /// must be kept alive until then.
    pub fn execute_async(&self, args: Vec<Vec<Arg<'_>>>) -> Result<(Vec<Vec<Buffer>>, Vec<Event>)> {
        let (outs, events) = self.execute_raw(args)?;
        let api = self.client.api.clone();
        Ok((outs, events.into_iter().map(|e| Event { raw: e, api: api.clone() }).collect()))
    }

    fn execute_raw(&self, args: Vec<Vec<Arg<'_>>>) -> Result<(Vec<Vec<Buffer>>, Vec<*mut PJRT_Event>)> {
        let num_devices = args.len();
        if num_devices != self.order.len() {
            return Err(format!("Expected {} argument lists, got {num_devices}", self.order.len()));
        }
        // argument lists are given by replica, PJRT wants them in executable device order
        let mut by_replica = args.into_iter().map(Some).collect::<Vec<_>>();
        let args = self.order.iter().map(|&r| by_replica[r].take().unwrap()).collect::<Vec<_>>();
        if num_devices != self.num_replicas {
            return Err(format!("Expected {} argument lists, got {num_devices}", self.num_replicas));
        }

        let num_args = args.first().map(Vec::len).unwrap_or(0);
        if args.iter().any(|a| a.len() != num_args) {
            return Err("Mismatched argument list lengths".into());
        }

        let mut non_donatable = Vec::new();
        for (i, arg) in args[0].iter().enumerate() {
            if let Arg::Borrowed(_) = arg {
                non_donatable.push(i as i64);
            }
        }

        let raw_args: Vec<Vec<*mut PJRT_Buffer>> = args
            .iter()
            .map(|list| {
                list.iter()
                    .map(|a| match a {
                        Arg::Borrowed(b) => b.raw,
                        Arg::Donated(b) => b.raw,
                    })
                    .collect()
            })
            .collect();
        let arg_ptrs: Vec<*const *mut PJRT_Buffer> = raw_args.iter().map(|l| l.as_ptr()).collect();

        let num_outputs = self.num_outputs;
        let mut raw_outs: Vec<Vec<*mut PJRT_Buffer>> = vec![vec![ptr::null_mut(); num_outputs]; num_devices];
        let out_ptrs: Vec<*mut *mut PJRT_Buffer> = raw_outs.iter_mut().map(|l| l.as_mut_ptr()).collect();
        let mut events: Vec<*mut PJRT_Event> = vec![ptr::null_mut(); num_devices];

        let mut options = args!(PJRT_ExecuteOptions);
        options.non_donatable_input_indices = non_donatable.as_ptr();
        options.num_non_donatable_input_indices = non_donatable.len();

        let mut eargs = args!(PJRT_LoadedExecutable_Execute_Args);
        eargs.executable = self.raw;
        eargs.options = &mut options;
        eargs.argument_lists = arg_ptrs.as_ptr();
        eargs.num_devices = num_devices;
        eargs.num_args = num_args;
        eargs.output_lists = out_ptrs.as_ptr();
        eargs.device_complete_events = events.as_mut_ptr();
        call!(self.client.api, PJRT_LoadedExecutable_Execute, &mut eargs)?;

        // donated buffers are now owned by the runtime (they have been deleted or aliased), but
        // the handles must still be destroyed
        drop(args);

        if raw_outs.iter().flatten().any(|b| b.is_null()) {
            return Err("PJRT returned fewer outputs than expected".into());
        }

        let mut outputs: Vec<Option<Vec<Buffer>>> = (0..num_devices).map(|_| None).collect();
        for (list, &r) in raw_outs.into_iter().zip(&self.order) {
            outputs[r] = Some(
                list.into_iter()
                    .map(|raw| {
                        let (len, ty) = self.client.buffer_info(raw);
                        Buffer { client: self.client.clone(), raw, len, ty }
                    })
                    .collect(),
            );
        }
        let outputs = outputs.into_iter().map(Option::unwrap).collect();

        Ok((outputs, events))
    }
}

impl Client {
    fn buffer_info(&self, raw: *mut PJRT_Buffer) -> (usize, ElementType) {
        let mut ety = args!(PJRT_Buffer_ElementType_Args);
        ety.buffer = raw;
        call!(self.api, PJRT_Buffer_ElementType, &mut ety).expect("PJRT_Buffer_ElementType");
        // read the raw discriminant to avoid materialising an unexpected enum value
        let tag = unsafe { *(&ety.type_ as *const PJRT_Buffer_Type as *const u32) };
        let ty = if tag == PJRT_Buffer_Type::PJRT_Buffer_Type_S32 as u32 {
            ElementType::I32
        } else if tag == PJRT_Buffer_Type::PJRT_Buffer_Type_F32 as u32 {
            ElementType::F32
        } else if tag == PJRT_Buffer_Type::PJRT_Buffer_Type_F16 as u32 {
            ElementType::F16
        } else if tag == PJRT_Buffer_Type::PJRT_Buffer_Type_BF16 as u32 {
            ElementType::Bf16
        } else {
            panic!("Unsupported output element type {tag}")
        };

        let mut dims = args!(PJRT_Buffer_Dimensions_Args);
        dims.buffer = raw;
        call!(self.api, PJRT_Buffer_Dimensions, &mut dims).expect("PJRT_Buffer_Dimensions");
        let len = if dims.num_dims == 0 {
            1
        } else {
            unsafe { slice::from_raw_parts(dims.dims, dims.num_dims) }.iter().product::<i64>() as usize
        };

        (len, ty)
    }
}

/// Hand-encoded `xla.CompileOptionsProto` (see `xla/pjrt/proto/compile_options.proto`).
fn encode_compile_options(options: &CompileOptions) -> Vec<u8> {
    // DeviceAssignmentProto { replica_count = 1; computation_count = 2;
    //                         repeated ComputationDevice computation_devices = 3 { repeated int64 replica_device_ids = 1 } }
    let mut computation_device = Vec::new();
    for i in 0..options.num_replicas {
        proto::varint_field(&mut computation_device, 1, i as u64);
    }

    let mut device_assignment = Vec::new();
    proto::varint_field(&mut device_assignment, 1, options.num_replicas as u64);
    proto::varint_field(&mut device_assignment, 2, 1);
    proto::bytes_field(&mut device_assignment, 3, &computation_device);

    // ExecutableBuildOptionsProto { device_ordinal = 1; num_replicas = 4; num_partitions = 5;
    //                               device_assignment = 9 }
    let mut build = Vec::new();
    proto::varint_field(&mut build, 1, u64::MAX); // -1: no fixed device ordinal
    proto::varint_field(&mut build, 4, options.num_replicas as u64);
    proto::varint_field(&mut build, 5, 1);
    proto::bytes_field(&mut build, 9, &device_assignment);

    // CompileOptionsProto { executable_build_options = 3 }
    let mut out = Vec::new();
    proto::bytes_field(&mut out, 3, &build);
    out
}

mod proto {
    pub fn varint(out: &mut Vec<u8>, mut x: u64) {
        while x >= 0x80 {
            out.push((x as u8) | 0x80);
            x >>= 7;
        }
        out.push(x as u8);
    }

    pub fn varint_field(out: &mut Vec<u8>, field: u64, x: u64) {
        varint(out, field << 3);
        varint(out, x);
    }

    pub fn bytes_field(out: &mut Vec<u8>, field: u64, bytes: &[u8]) {
        varint(out, (field << 3) | 2);
        varint(out, bytes.len() as u64);
        out.extend_from_slice(bytes);
    }
}
