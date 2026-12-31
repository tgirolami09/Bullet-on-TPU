//! The parts of XLA's PJRT C API (`xla/pjrt/c/pjrt_c_api.h`) needed to compile and run programs

use std::{
    ffi::{c_int, c_void},
    mem::size_of,
    path::Path,
    ptr, slice,
    sync::Arc,
};

use bullet_compiler::tensor::DType;

pub type Result<T> = std::result::Result<T, String>;

type Ptr = *mut c_void;

macro_rules! structs {
    ($($name:ident { $($field:ident: $ty:ty),* $(,)? })*) => {$(
        #[repr(C)]
        #[allow(dead_code)]
        struct $name { struct_size: usize, extension: Ptr, $($field: $ty),* }

        #[allow(dead_code)]
        impl $name {
            fn new() -> Self {
                // SAFETY: only made of integers and pointers, for which zero is valid
                Self { struct_size: size_of::<Self>(), ..unsafe { std::mem::zeroed() } }
            }
        }
    )*};
}

/// Argument structs of functions, with their index in the API's table of functions
macro_rules! functions {
    ($($index:literal $name:ident { $($field:ident: $ty:ty),* $(,)? })*) => {
        structs! { $($name { $($field: $ty),* })* }
        $(impl Function for $name {
            const INDEX: usize = $index;
            const NAME: &'static str = stringify!($name);
        })*
    };
}

trait Function {
    const INDEX: usize;
    const NAME: &'static str;
}

functions! {
    0 ErrorDestroy { error: Ptr }
    1 ErrorMessage { error: Ptr, message: *const u8, message_size: usize }
    3 PluginInitialize {}
    5 EventDestroy { event: Ptr }
    8 EventAwait { event: Ptr }
    10 ClientCreate {
        create_options: Ptr, num_options: usize, kv_get_callback: Ptr, kv_get_user_arg: Ptr, kv_put_callback: Ptr,
        kv_put_user_arg: Ptr, client: Ptr, kv_try_get_callback: Ptr, kv_try_get_user_arg: Ptr,
    }
    11 ClientDestroy { client: Ptr }
    16 ClientAddressableDevices { client: Ptr, devices: *const Ptr, num_devices: usize }
    20 ClientCompile {
        client: Ptr, program: *const Program, compile_options: *const u8, compile_options_size: usize, executable: Ptr,
    }
    22 ClientBufferFromHostBuffer {
        client: Ptr, data: *const c_void, dtype: c_int, dims: *const i64, num_dims: usize, byte_strides: *const i64,
        num_byte_strides: usize, host_buffer_semantics: c_int, device: Ptr, memory: Ptr, device_layout: Ptr,
        done_with_host_buffer: Ptr, buffer: Ptr,
    }
    23 DeviceDescriptionId { description: Ptr, id: c_int }
    26 DeviceDescriptionKind { description: Ptr, kind: *const u8, kind_size: usize }
    29 DeviceGetDescription { device: Ptr, description: Ptr }
    50 LoadedExecutableDestroy { executable: Ptr }
    52 LoadedExecutableAddressableDevices { executable: Ptr, devices: *const Ptr, num_devices: usize }
    55 LoadedExecutableExecute {
        executable: Ptr, options: *const ExecuteOptions, argument_lists: *const *const Ptr, num_devices: usize,
        num_args: usize, output_lists: *const *mut Ptr, device_complete_events: *mut Ptr, execute_device: Ptr,
    }
    58 BufferDestroy { buffer: Ptr }
    70 BufferToHostBuffer { src: Ptr, host_layout: Ptr, dst: Ptr, dst_size: usize, event: Ptr }
}

structs! {
    Program { code: *const u8, code_size: usize, format: *const u8, format_size: usize }
    ExecuteOptions {
        send_callbacks: Ptr, recv_callbacks: Ptr, num_send_ops: usize, num_recv_ops: usize, launch_id: c_int,
        non_donatable_input_indices: *const i64, num_non_donatable_input_indices: usize, context: Ptr,
        call_location: Ptr, num_tasks: usize, task_ids: Ptr, incarnation_ids: Ptr, multi_slice_config: Ptr,
        use_major_to_minor_data_layout_for_callbacks: bool, hlo_output_callbacks: Ptr, num_hlo_output_callbacks: usize,
        custom_options: Ptr, num_custom_options: usize,
    }
    Version { major: c_int, minor: c_int }
}

/// Followed by pointers to each function
#[repr(C)]
struct Header {
    struct_size: usize,
    extension: Ptr,
    version: Version,
}

/// A loaded PJRT plugin
struct Api {
    _lib: libloading::Library,
    raw: *const Header,
}

impl Api {
    fn load(path: &Path) -> Result<Self> {
        // SAFETY: every PJRT plugin has this function
        let (lib, raw) = unsafe {
            let lib = libloading::Library::new(path).map_err(|e| format!("Loading {path:?}: {e}"))?;
            let get = lib.get::<unsafe extern "C" fn() -> *const Header>(b"GetPjrtApi\0");
            let raw = get.map_err(|e| e.to_string())?();
            (lib, raw)
        };

        let api = Self { _lib: lib, raw };
        // SAFETY: the plugin's table lives for as long as the library is loaded
        let major = unsafe { (*raw).version.major };
        if major != 0 {
            return Err(format!("Unsupported PJRT version {major}!"));
        }
        api.call(&mut PluginInitialize::new())?;
        Ok(api)
    }

    fn call<F: Function>(&self, args: &mut F) -> Result<()> {
        // SAFETY: the table has as many functions as fit in its size, all of which take a pointer to
        // their arguments and return an error, other than the two for errors that return nothing
        unsafe {
            let functions = self.raw.add(1).cast::<Option<unsafe extern "C" fn(*mut F) -> Ptr>>();
            let len = ((*self.raw).struct_size - size_of::<Header>()) / size_of::<Ptr>();
            let func = if F::INDEX < len { *functions.add(F::INDEX) } else { None };
            let func = func.ok_or_else(|| format!("The TPU driver does not have {}!", F::NAME))?;
            let error = func(args);

            if error.is_null() || F::INDEX <= ErrorMessage::INDEX {
                return Ok(());
            }

            let mut message = ErrorMessage { error, ..ErrorMessage::new() };
            self.call(&mut message)?;
            let text = string(message.message, message.message_size);
            self.call(&mut ErrorDestroy { error, ..ErrorDestroy::new() })?;
            Err(text)
        }
    }
}

unsafe fn string(data: *const u8, size: usize) -> String {
    String::from_utf8_lossy(unsafe { slice::from_raw_parts(data, size) }).into_owned()
}

pub struct Client {
    api: Api,
    raw: Ptr,
    /// In order of their ids, as replica `i` of a program runs on the device with id `i`
    devices: Vec<Ptr>,
}

/// Owned pointers, which are destroyed when dropped
macro_rules! handle {
    ($name:ident, $destroy:ident, $field:ident) => {
        // SAFETY: PJRT is required to be thread-safe
        unsafe impl Send for $name {}
        unsafe impl Sync for $name {}

        impl Drop for $name {
            fn drop(&mut self) {
                if !self.raw.is_null() {
                    let _ = self.api().call(&mut $destroy { $field: self.raw, ..$destroy::new() });
                }
            }
        }
    };
}

handle!(Client, ClientDestroy, client);
handle!(Buffer, BufferDestroy, buffer);
handle!(Event, EventDestroy, event);
handle!(Executable, LoadedExecutableDestroy, executable);

impl Client {
    pub fn new(plugin: &Path) -> Result<Arc<Self>> {
        let api = Api::load(plugin)?;
        let mut create = ClientCreate::new();
        api.call(&mut create)?;

        let mut client = Self { api, raw: create.client, devices: Vec::new() };
        let mut found = ClientAddressableDevices { client: client.raw, ..ClientAddressableDevices::new() };
        client.api.call(&mut found)?;

        let mut devices = Vec::new();
        for i in 0..found.num_devices {
            // SAFETY: the client has an array of this many devices
            let device = unsafe { *found.devices.add(i) };
            devices.push((client.device_id(device)?, device));
        }
        devices.sort();
        client.devices = devices.into_iter().map(|x| x.1).collect();
        Ok(Arc::new(client))
    }

    fn api(&self) -> &Api {
        &self.api
    }

    pub fn num_devices(&self) -> usize {
        self.devices.len()
    }

    fn description(&self, device: Ptr) -> Result<Ptr> {
        let mut args = DeviceGetDescription { device, ..DeviceGetDescription::new() };
        self.api.call(&mut args)?;
        Ok(args.description)
    }

    fn device_id(&self, device: Ptr) -> Result<c_int> {
        let mut args = DeviceDescriptionId { description: self.description(device)?, ..DeviceDescriptionId::new() };
        self.api.call(&mut args)?;
        Ok(args.id)
    }

    pub fn device_kind(&self) -> Result<String> {
        let description = self.description(self.devices[0])?;
        let mut args = DeviceDescriptionKind { description, ..DeviceDescriptionKind::new() };
        self.api.call(&mut args)?;
        // SAFETY: the string lives as long as the client
        Ok(unsafe { string(args.kind, args.kind_size) })
    }

    /// Compile a StableHLO module to run on the first `replicas` devices
    pub fn compile(self: &Arc<Self>, module: &str, replicas: usize, num_outputs: usize) -> Result<Executable> {
        // some versions of libtpu ignore the sizes and look for a NUL instead
        let (code, format) = (format!("{module}\0"), "mlir\0");
        let program = Program {
            code: code.as_ptr(),
            code_size: module.len(),
            format: format.as_ptr(),
            format_size: format.len() - 1,
            ..Program::new()
        };

        let options = compile_options(replicas);
        let mut args = ClientCompile {
            client: self.raw,
            program: &program,
            compile_options: options.as_ptr(),
            compile_options_size: options.len(),
            ..ClientCompile::new()
        };
        self.api.call(&mut args)?;

        let mut executable =
            Executable { client: self.clone(), raw: args.executable, num_outputs, replicas: Vec::new() };
        let mut found = LoadedExecutableAddressableDevices {
            executable: executable.raw,
            ..LoadedExecutableAddressableDevices::new()
        };
        self.api.call(&mut found)?;

        for i in 0..found.num_devices {
            // SAFETY: the executable has an array of this many devices
            let device = unsafe { *found.devices.add(i) };
            let replica = self.devices[..replicas].iter().position(|&x| x == device);
            executable.replicas.push(replica.ok_or("Program was compiled for some other device!")?);
        }
        assert_eq!(executable.replicas.len(), replicas);
        Ok(executable)
    }

    /// Copy `size` values to a device, after which `data` is no longer needed.
    ///
    /// ### Safety
    ///
    /// `data` must be valid for reading `size` values of type `dtype`
    pub unsafe fn upload(
        self: &Arc<Self>,
        data: *const c_void,
        dtype: DType,
        size: usize,
        device: usize,
    ) -> Result<Buffer> {
        let dtype = match dtype {
            DType::I32 => 4,
            DType::F16 => 10,
            DType::F32 => 11,
            DType::Bf16 => 13,
        };

        // by default, `data` only has to be valid during the call
        let mut args = ClientBufferFromHostBuffer {
            client: self.raw,
            data,
            dtype,
            dims: &(size as i64),
            num_dims: 1,
            device: self.devices[device],
            ..ClientBufferFromHostBuffer::new()
        };
        self.api.call(&mut args)?;

        let buffer = Buffer { client: self.clone(), raw: args.buffer };
        Event { client: self.clone(), raw: args.done_with_host_buffer }.wait()?;
        Ok(buffer)
    }
}

pub struct Buffer {
    client: Arc<Client>,
    raw: Ptr,
}

impl Buffer {
    fn api(&self) -> &Api {
        &self.client.api
    }

    /// Start copying to `dst`.
    ///
    /// ### Safety
    ///
    /// `dst` must be valid for writing the whole buffer, which must be `bytes` long, until the
    /// returned event has completed
    pub unsafe fn copy_to_host(&self, dst: *mut c_void, bytes: usize) -> Result<Event> {
        let mut args = BufferToHostBuffer { src: self.raw, dst, dst_size: bytes, ..BufferToHostBuffer::new() };
        self.api().call(&mut args)?;
        Ok(Event { client: self.client.clone(), raw: args.event })
    }
}

/// Completion of an asynchronous operation
pub struct Event {
    client: Arc<Client>,
    raw: Ptr,
}

impl Event {
    fn api(&self) -> &Api {
        &self.client.api
    }

    pub fn wait(&self) -> Result<()> {
        if self.raw.is_null() {
            Ok(())
        } else {
            self.api().call(&mut EventAwait { event: self.raw, ..EventAwait::new() })
        }
    }
}

pub struct Executable {
    client: Arc<Client>,
    raw: Ptr,
    num_outputs: usize,
    /// The replica that each of the executable's devices runs
    replicas: Vec<usize>,
}

/// An argument to [`Executable::launch`]
pub enum Arg<'a> {
    Borrowed(&'a Buffer),
    /// Memory can be reused for an output
    Donated(Buffer),
}

impl Executable {
    fn api(&self) -> &Api {
        &self.client.api
    }

    /// Launch with the given arguments for each replica, returning the outputs of each and events
    /// for when they finish. There is no need to wait for them before using the outputs or dropping
    /// the arguments.
    pub fn launch(&self, args: Vec<Vec<Arg<'_>>>) -> Result<(Vec<Vec<Buffer>>, Vec<Event>)> {
        let num_args = args[0].len();
        assert!(args.len() == self.replicas.len() && args.iter().all(|x| x.len() == num_args));

        let borrowed = |i: &i64| matches!(args[0][*i as usize], Arg::Borrowed(_));
        let borrowed = (0..num_args as i64).filter(borrowed).collect::<Vec<_>>();
        let options = ExecuteOptions {
            non_donatable_input_indices: borrowed.as_ptr(),
            num_non_donatable_input_indices: borrowed.len(),
            ..ExecuteOptions::new()
        };

        let raw = |arg: &Arg| match arg {
            Arg::Borrowed(buffer) => buffer.raw,
            Arg::Donated(buffer) => buffer.raw,
        };
        let inputs = self.replicas.iter().map(|&r| args[r].iter().map(raw).collect::<Vec<_>>()).collect::<Vec<_>>();
        let inputs = inputs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>();
        let mut outputs = vec![vec![ptr::null_mut(); self.num_outputs]; args.len()];
        let output_lists = outputs.iter_mut().map(|x| x.as_mut_ptr()).collect::<Vec<_>>();
        let mut events = vec![ptr::null_mut(); args.len()];

        self.api().call(&mut LoadedExecutableExecute {
            executable: self.raw,
            options: &options,
            argument_lists: inputs.as_ptr(),
            num_devices: args.len(),
            num_args,
            output_lists: output_lists.as_ptr(),
            device_complete_events: events.as_mut_ptr(),
            ..LoadedExecutableExecute::new()
        })?;

        let buffers = |raw: Vec<Ptr>| raw.into_iter().map(|raw| Buffer { client: self.client.clone(), raw }).collect();
        let mut outputs = self.replicas.iter().zip(outputs).collect::<Vec<_>>();
        outputs.sort_by_key(|x| x.0);
        let outputs = outputs.into_iter().map(|x| buffers(x.1)).collect();
        let events = events.into_iter().map(|raw| Event { client: self.client.clone(), raw }).collect();
        Ok((outputs, events))
    }
}

/// An encoded `CompileOptionsProto` (see `xla/pjrt/proto/compile_options.proto`)
fn compile_options(replicas: usize) -> Vec<u8> {
    fn varint(mut x: u64) -> Vec<u8> {
        let mut out = Vec::new();
        while x >= 0x80 {
            out.push(x as u8 | 0x80);
            x >>= 7;
        }
        out.push(x as u8);
        out
    }

    let int = |field: u64, x: u64| [varint(field << 3), varint(x)].concat();
    let message = |field: u64, x: Vec<u8>| [varint(field << 3 | 2), varint(x.len() as u64), x].concat();

    let replicas = replicas as u64;
    let device_ids = (0..replicas).flat_map(|id| int(1, id)).collect();
    // replica_count, computation_count, computation_devices
    let device_assignment = [int(1, replicas), int(2, 1), message(3, device_ids)].concat();
    // device_ordinal (-1 for any), num_replicas, num_partitions, device_assignment
    let build_options = [int(1, u64::MAX), int(4, replicas), int(5, 1), message(9, device_assignment)].concat();
    message(3, build_options)
}
