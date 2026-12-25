//! `ValueTrainer` on the TPU backend, with the PJRT plugin given by `BULLET_PJRT_PLUGIN`.
#![cfg(feature = "tpu")]

use bullet_lib::{
    game::{inputs::ChessBucketsMirrored, outputs::MaterialCount},
    nn::optimiser::{AdamW, AdamWParams},
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};

const FEN: &str = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[test]
fn value_trainer_trains_saves_and_evaluates() {
    if std::env::var("BULLET_PJRT_PLUGIN").is_err() {
        eprintln!("BULLET_PJRT_PLUGIN not set, skipping");
        return;
    }

    let build = || {
        ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(ChessBucketsMirrored::new([0; 32]))
            .output_buckets(MaterialCount::<8>)
            .save_format(&[
                SavedFormat::id("l0w"),
                SavedFormat::id("l0b"),
                SavedFormat::id("l1w"),
                SavedFormat::id("l1b"),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm, ntm, buckets| {
                let l0 = builder.new_affine("l0", 768, 32);
                let l1 = builder.new_affine("l1", 64, 8);
                l1.forward(l0.forward(stm).screlu().concat(l0.forward(ntm).screlu())).select(buckets)
            })
    };

    let out = std::env::temp_dir().join(format!("bullet-tpu-test-{}", std::process::id()));
    let out: &'static str = Box::leak(out.to_str().unwrap().to_string().into_boxed_str());
    let schedule = TrainingSchedule {
        net_id: "test".to_string(),
        eval_scale: 400.0,
        steps: TrainingSteps { batch_size: 4096, batches_per_superbatch: 64, start_superbatch: 1, end_superbatch: 3 },
        wdl_scheduler: wdl::ConstantWDL { value: 0.2 },
        lr_scheduler: lr::ConstantLR { value: 0.001 },
        save_rate: 1,
    };
    let settings = LocalSettings { threads: 2, test_set: None, output_directory: out, batch_queue_size: 32 };
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/tests/batch.bf");

    let mut trainer = build();
    let clip = AdamWParams { max_weight: 0.05, min_weight: -0.05, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l1w", clip);
    trainer.run(&schedule, &settings, &DirectSequentialDataLoader::new(&[data]));

    let log = std::fs::read_to_string(format!("{out}/test-3/log.txt")).unwrap();
    let losses = log.lines().map(|l| l.split(',').nth(2).unwrap().parse::<f32>().unwrap()).collect::<Vec<_>>();
    assert!(losses[losses.len() - 1] < 0.8 * losses[0], "loss did not fall: {losses:?}");

    // the parameters set through bullet's API reached the device, and the weights came back
    let weights = trainer.optimiser.cpu_weights().unwrap().get("l1w").values.f32().to_vec();
    let max = weights.iter().fold(0.0f32, |a, w| a.max(w.abs()));
    assert!(max > 0.049 && max <= 0.05, "l1w not clipped to 0.05: {max}");

    // a checkpoint restores the same network in a new trainer
    let eval = trainer.eval(FEN);
    let mut restored = build();
    assert_ne!(restored.eval(FEN), eval);
    restored.load_from_checkpoint(&format!("{out}/test-3"));
    assert_eq!(restored.eval(FEN), eval);

    std::fs::remove_dir_all(out).unwrap();
}
