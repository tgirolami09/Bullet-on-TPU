//! `prune.rs` on TPUs: an example of training a custom `ModelDefinition` with `bullet-tpu`.
//!
//! Networks built with `ValueTrainerBuilder` do not need this: run them with `--features tpu`.
//!
//! Environment: `DATA` is the path of the viriformat data, `BULLET_TPU_BF16=1` uses single-pass
//! bf16 matrix multiplication (faster, less accurate).
mod inputs;
mod prune_common;

use bullet_lib::{
    trainer::schedule::{
        lr::{self, LrScheduler},
        wdl,
    },
    value::loader::ViriBinpackLoader,
};
use bullet_tpu::{AdamWParams, Evaluator, Optimiser, TpuDevice, hlo::Precision, host_pool, save_to_checkpoint, train};
use bullet_trainer::{
    model::ModelWeights,
    reader::ReadMapLoader,
    run::{TrainingSchedule, TrainingSteps},
};
use viriformat::dataformat::Filter;

const DATA_PATH: &str = "data/data9-10-12-13-14-17-18-interleaved.vf";
const NET_NAME: &str = "pp3";

const SAVE_RATE: usize = 50;
const SUPERBATCHES_STAGE0: usize = 500;
const SUPERBATCHES_STAGE1: usize = 100;

fn main() {
    let data_path = std::env::var("DATA").unwrap_or(DATA_PATH.to_string());
    let cpus = std::thread::available_parallelism().map_or(8, |x| x.get());
    // one mapping thread maps about 0.5-1 M positions/s
    let map_threads = (cpus / 4).clamp(8, 64) as u8;

    let mut device = TpuDevice::new().unwrap();
    if std::env::var("BULLET_TPU_BF16").is_ok_and(|x| x != "0") {
        device.set_precision(Precision::Default);
    }

    let net = prune_common::Prune::new();
    let defn = net.definition();
    let weights = ModelWeights::new(&defn, 12412421);
    let mut evaluator = Evaluator::new(net.definition());
    let mut optimiser = Optimiser::new(defn, weights, device, AdamWParams::default()).unwrap();
    for name in ["l0/fac", "l0/psqt", "l0/pp/w", "l1/w"] {
        optimiser.set_params_for_weight(name, prune_common::adamw_params(name));
    }

    let saved_format = prune_common::saved_format();
    let reader = ViriBinpackLoader::new(&data_path, 8192, 16, Filter { min_ply: 8, ..Default::default() });

    let mut run = |stage, end_superbatch, lr_schedule, mapper| {
        train(
            &mut optimiser,
            TrainingSchedule {
                steps: TrainingSteps {
                    batch_size: 16_384 * 8,
                    batches_per_superbatch: 6104 / 8,
                    start_superbatch: 1,
                    end_superbatch,
                },
                lr_schedule,
                log_rate: 128,
                track_grad_norms: false,
            },
            ReadMapLoader::new(reader.clone(), mapper, map_threads),
            |_, _| {},
            |optimiser, step| {
                let superbatch = step.superbatch();
                if superbatch.is_multiple_of(SAVE_RATE) || superbatch == step.final_superbatch() {
                    let name = format!("{NET_NAME}-stage{stage}-{superbatch}");
                    save_to_checkpoint(optimiser, &saved_format, &format!("checkpoints/{name}"));
                    println!("Saved [{name}]");
                }
            },
        )
        .unwrap();
    };

    run(
        0,
        SUPERBATCHES_STAGE0,
        lr::LinearDecayLR { initial_lr: 1e-3, final_lr: 1e-6, final_superbatch: SUPERBATCHES_STAGE0 }.boxed(),
        net.mapper(wdl::LinearWDL { start: 0.3, end: 0.7 }),
    );
    run(
        1,
        SUPERBATCHES_STAGE1,
        lr::LinearDecayLR { initial_lr: 1e-5, final_lr: 1e-7, final_superbatch: SUPERBATCHES_STAGE1 }.boxed(),
        net.mapper(wdl::ConstantWDL { value: 1.0 }),
    );

    let mapper = net.mapper(wdl::ConstantWDL { value: 0.0 });
    let pool = host_pool();
    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ] {
        let pos = format!("{fen} | 0 | 0.0").parse().unwrap();
        let inputs = mapper.map(&pool, &[pos], Default::default(), 1).unwrap();
        let output = evaluator.evaluate(&optimiser, &inputs, 1).unwrap();
        println!("FEN: {fen}");
        println!("EVAL: {}", 400.0 * output["output"][0]);
    }
}
