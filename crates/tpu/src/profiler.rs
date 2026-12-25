//! Device profiling through the PJRT profiler extension (`xla/backends/profiler/plugin`).
//!
//! The collected data is a serialized `tensorflow.profiler.XSpace` protobuf;
//! `kaggle/xspace.py` summarises the time spent in each XLA op.

use std::{ffi::c_void, ptr, slice, sync::Arc};

use crate::{
    pjrt::{Api, Result},
    pjrt_sys::{PJRT_Extension_Base, PJRT_Extension_Type},
};

#[repr(C)]
struct ProfilerExtension {
    base: PJRT_Extension_Base,
    api: *const ProfilerApi,
}

type Error = c_void;
type Profiler = c_void;

#[repr(C)]
struct ErrorDestroyArgs {
    struct_size: usize,
    private: *mut c_void,
    error: *mut Error,
}

#[repr(C)]
struct ErrorMessageArgs {
    struct_size: usize,
    private: *mut c_void,
    error: *const Error,
    message: *const u8,
    message_size: usize,
}

#[repr(C)]
struct CreateArgs {
    struct_size: usize,
    options: *const u8,
    options_size: usize,
    profiler: *mut Profiler,
}

#[repr(C)]
struct ProfilerArgs {
    struct_size: usize,
    profiler: *mut Profiler,
}

#[repr(C)]
struct CollectDataArgs {
    struct_size: usize,
    profiler: *mut Profiler,
    buffer: *mut u8,
    buffer_size_in_bytes: usize,
}

#[repr(C)]
struct ProfilerApi {
    struct_size: usize,
    private: *mut c_void,
    error_destroy: Option<unsafe extern "C" fn(*mut ErrorDestroyArgs)>,
    error_message: Option<unsafe extern "C" fn(*mut ErrorMessageArgs)>,
    error_get_code: *const c_void,
    create: Option<unsafe extern "C" fn(*mut CreateArgs) -> *mut Error>,
    destroy: Option<unsafe extern "C" fn(*mut ProfilerArgs) -> *mut Error>,
    start: Option<unsafe extern "C" fn(*mut ProfilerArgs) -> *mut Error>,
    stop: Option<unsafe extern "C" fn(*mut ProfilerArgs) -> *mut Error>,
    collect_data: Option<unsafe extern "C" fn(*mut CollectDataArgs) -> *mut Error>,
}

/// A running device profile.
pub struct Session {
    _api: Arc<Api>,
    funcs: *const ProfilerApi,
    raw: *mut Profiler,
}

// SAFETY: the profiler is only driven from the thread that owns the session
unsafe impl Send for Session {}

impl Session {
    /// Start profiling (host and device activity).
    pub fn start(api: &Arc<Api>) -> Result<Self> {
        let funcs = find_extension(api)?;

        // tensorflow.ProfileOptions { include_dataset_ops = 1: false, host_tracer_level = 2: 2,
        //   device_tracer_level = 3: 1, version = 5: 1, enable_hlo_proto = 7: true }
        let options = [0x10, 2, 0x18, 1, 0x28, 1, 0x38, 1];
        let mut args = CreateArgs {
            struct_size: size_of::<CreateArgs>(),
            options: options.as_ptr(),
            options_size: options.len(),
            profiler: ptr::null_mut(),
        };
        // SAFETY: function table of a live plugin; correctly sized argument structs
        unsafe {
            check(funcs, ((*funcs).create.ok_or("profiler create missing")?)(&mut args))?;
            let session = Self { _api: api.clone(), funcs, raw: args.profiler };
            let mut sargs = ProfilerArgs { struct_size: size_of::<ProfilerArgs>(), profiler: session.raw };
            check(funcs, ((*funcs).start.ok_or("profiler start missing")?)(&mut sargs))?;
            Ok(session)
        }
    }

    /// Stop profiling and return the serialized `XSpace`.
    pub fn finish(self) -> Result<Vec<u8>> {
        // SAFETY: as in `start`; the collected buffer is owned by the profiler until destroyed
        unsafe {
            let mut sargs = ProfilerArgs { struct_size: size_of::<ProfilerArgs>(), profiler: self.raw };
            check(self.funcs, ((*self.funcs).stop.ok_or("profiler stop missing")?)(&mut sargs))?;
            let mut cargs = CollectDataArgs {
                struct_size: size_of::<CollectDataArgs>(),
                profiler: self.raw,
                buffer: ptr::null_mut(),
                buffer_size_in_bytes: 0,
            };
            check(self.funcs, ((*self.funcs).collect_data.ok_or("profiler collect_data missing")?)(&mut cargs))?;
            if cargs.buffer.is_null() {
                return Err("profiler returned no data".into());
            }
            // the plugin allocates one byte more than the serialized size
            let len = cargs.buffer_size_in_bytes.saturating_sub(1);
            Ok(slice::from_raw_parts(cargs.buffer, len).to_vec())
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let mut args = ProfilerArgs { struct_size: size_of::<ProfilerArgs>(), profiler: self.raw };
        // SAFETY: as in `start`
        unsafe {
            if let Some(f) = (*self.funcs).destroy {
                let _ = check(self.funcs, f(&mut args));
            }
        }
    }
}

fn find_extension(api: &Arc<Api>) -> Result<*const ProfilerApi> {
    let mut ext = api.extension_start();
    while !ext.is_null() {
        // SAFETY: the plugin's extension list is a linked list of live extension structs
        unsafe {
            // read the raw discriminant: the plugin may list extension types this header lacks
            let tag = *(&(*ext).type_ as *const PJRT_Extension_Type as *const u32);
            if tag == PJRT_Extension_Type::PJRT_Extension_Type_Profiler as u32 {
                let p = ext as *const ProfilerExtension;
                if (*p).api.is_null() {
                    break;
                }
                return Ok((*p).api);
            }
            ext = (*ext).next;
        }
    }
    Err("PJRT plugin has no profiler extension".into())
}

/// SAFETY: `funcs` must be a live profiler function table and `err` null or one of its errors.
unsafe fn check(funcs: *const ProfilerApi, err: *mut Error) -> Result<()> {
    if err.is_null() {
        return Ok(());
    }
    let mut margs = ErrorMessageArgs {
        struct_size: size_of::<ErrorMessageArgs>(),
        private: ptr::null_mut(),
        error: err,
        message: ptr::null(),
        message_size: 0,
    };
    let mut msg = "profiler error".to_string();
    unsafe {
        if let Some(f) = (*funcs).error_message {
            f(&mut margs);
            if !margs.message.is_null() {
                msg = String::from_utf8_lossy(slice::from_raw_parts(margs.message, margs.message_size)).into_owned();
            }
        }
        if let Some(f) = (*funcs).error_destroy {
            let mut dargs =
                ErrorDestroyArgs { struct_size: size_of::<ErrorDestroyArgs>(), private: ptr::null_mut(), error: err };
            f(&mut dargs);
        }
    }
    Err(msg)
}
