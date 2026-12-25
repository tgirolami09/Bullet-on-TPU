//! TPU training backend for bullet.
//!
//! Bullet's tensor IR is lowered to a StableHLO program, compiled by XLA through the PJRT C API
//! (`libtpu.so` on Cloud TPU hosts) and executed with data parallelism across all local chips.

pub mod device;
pub mod evaluator;
pub mod exec;
pub mod feed;
pub mod hlo;
pub mod lower;
pub mod optimiser;
pub mod pjrt;
pub mod plan;
pub mod profiler;
pub mod train;

pub use device::TpuDevice;
pub use evaluator::Evaluator;
pub use optimiser::{AdamWParams, Optimiser};
pub use train::{HostBatch, host_pool, save_to_checkpoint, train, train_on_batch};

#[allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code, clippy::all)]
mod pjrt_sys;
