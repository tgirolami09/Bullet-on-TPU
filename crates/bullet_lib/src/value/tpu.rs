//! Runs `ValueTrainer` on TPUs through `bullet-tpu`.
//!
//! `ValueTrainer::optimiser` holds the model in host memory. A training run copies it to the
//! devices, trains there, and copies it back.

use std::sync::{Arc, OnceLock};

use bullet_tpu::{Evaluator, HostBatch, TpuDevice, hlo::Precision};
use bullet_trainer::optimiser::{Optimiser, OptimiserState};

use crate::nn::ExecutionContext;

/// All local TPU chips. A process can only open them once.
fn device() -> Arc<TpuDevice> {
    static DEVICE: OnceLock<Arc<TpuDevice>> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            let mut device = TpuDevice::new().unwrap_or_else(|e| panic!("Could not open the TPU: {e}"));
            if std::env::var("BULLET_TPU_BF16").is_ok_and(|x| x != "0") {
                device.set_precision(Precision::Default);
            }
            device
        })
        .clone()
}

/// A directory for passing optimiser state through bullet's checkpoint format, removed afterwards.
fn with_temp_dir(f: impl FnOnce(&str)) {
    static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("bullet-tpu-{}-{count}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    f(dir.to_str().unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Copy the weights and per-weight parameters to the devices, with zeroed optimiser moments.
fn weights_to_device<O: OptimiserState<ExecutionContext>>(
    host: &Optimiser<ExecutionContext, O>,
) -> bullet_tpu::Optimiser {
    let weights = host.cpu_weights().unwrap().clone();
    let mut optimiser =
        bullet_tpu::Optimiser::new(host.definition().clone(), weights, device(), Default::default()).unwrap();
    for id in host.weights().keys() {
        let params = host.adamw_params(id).expect("The TPU backend only supports the AdamW optimiser");
        optimiser.set_params_for_weight(id, params);
    }
    optimiser
}

pub(super) fn to_device<O: OptimiserState<ExecutionContext>>(
    host: &Optimiser<ExecutionContext, O>,
) -> bullet_tpu::Optimiser {
    assert!(!host.has_additional_updates(), "The TPU backend does not support additional optimiser updates");
    let mut optimiser = weights_to_device(host);
    with_temp_dir(|dir| {
        host.write_to_checkpoint(dir).unwrap();
        optimiser.load_from_checkpoint(dir).unwrap();
    });
    optimiser
}

pub(super) fn to_host<O: OptimiserState<ExecutionContext>>(
    optimiser: &bullet_tpu::Optimiser,
    host: &mut Optimiser<ExecutionContext, O>,
) {
    with_temp_dir(|dir| {
        optimiser.write_to_checkpoint(dir).unwrap();
        host.load_from_checkpoint(dir).unwrap();
    });
}

/// The `output` of the model for a batch of one position.
pub(super) fn evaluate<O: OptimiserState<ExecutionContext>>(
    evaluator: &mut Option<Evaluator>,
    host: &Optimiser<ExecutionContext, O>,
    batch: &HostBatch,
) -> Vec<f32> {
    let evaluator = evaluator.get_or_insert_with(|| Evaluator::new(host.definition().clone()));
    evaluator.evaluate(&weights_to_device(host), batch, 1).unwrap().remove("output").unwrap()
}
