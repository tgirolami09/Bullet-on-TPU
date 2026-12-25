//! The `prune` network (as in `prune.rs`), shared by the TPU example and the `bullet-tpu` tests.
//!
//! NOTE: keep `build_definition` in sync with `prune.rs` when changing the architecture.
#![allow(dead_code)]

use bullet_lib::game::{
    formats::bulletformat::ChessBoard,
    inputs::{ChessBucketsMirrored, SparseInputType},
    outputs::MaterialCount,
};
use bullet_trainer::{
    model::{InitSettings, ModelDefinition, ModelInputs, ModelInputsMapper, SavedFormat},
    optimiser::adam::AdamWParams,
};

use super::inputs;

pub const L1: usize = 640;
pub const L2: usize = 16;
pub const L3: usize = 32;

pub const OUTPUT_BUCKETS: usize = 8;

pub const Q0: i16 = 255;
pub const Q1: i16 = 128;

pub const FT_SHIFT: usize = 8;
pub const FT_SHIFT_SCALE: f32 = Q0 as f32 / ((1 << FT_SHIFT) as f32);
pub const I8_RANGE: f32 = i8::MAX as f32 / (Q1 as f32);
pub const L1_RANGE: f32 = I8_RANGE * FT_SHIFT_SCALE * FT_SHIFT_SCALE;
pub const PP_RANGE: f32 = i8::MAX as f32 / (Q0 as f32);

#[rustfmt::skip]
pub const BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 5, 6, 7,
    8, 8, 9, 9,
    10, 10, 11, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];

pub struct Prune {
    pub inputs: ModelInputs<inputs::InputTy>,
    pub pp: inputs::PawnPawnInputs,
    pub psqt: ChessBucketsMirrored,
    pub output_buckets: MaterialCount<OUTPUT_BUCKETS>,
}

impl Prune {
    pub fn new() -> Self {
        let pp = inputs::PawnPawnInputs::new(inputs::three_file_band_mask());
        let psqt = ChessBucketsMirrored::new(BUCKET_LAYOUT);
        let inputs = ModelInputs::default()
            .add_sparse("stm/pp", (pp.num_inputs(), 1), pp.max_active())
            .add_sparse("ntm/pp", (pp.num_inputs(), 1), pp.max_active())
            .add_sparse("stm/psqt", (psqt.num_inputs(), 1), psqt.max_active())
            .add_sparse("ntm/psqt", (psqt.num_inputs(), 1), psqt.max_active())
            .add_sparse("buckets", (OUTPUT_BUCKETS, 1), 1)
            .add_dense("targets", (1, 1));
        Self { inputs, pp, psqt, output_buckets: MaterialCount::<OUTPUT_BUCKETS> }
    }

    pub fn definition(&self) -> ModelDefinition {
        let pp = &self.pp;
        let psqt = &self.psqt;
        ModelDefinition::build(
            &self.inputs,
            |builder, (((((stm_pp, ntm_pp), stm_psqt), ntm_psqt), output_buckets), target)| {
                let l0_pp = builder.new_affine("l0/pp/", pp.num_inputs(), L1);

                let l0f = builder.new_weights("l0/fac", (L1, 768), InitSettings::Zeroed);
                let psqt_init = InitSettings::Normal { mean: 0.0, stdev: (2.0 / 32f32).sqrt() };
                let mut l0_psqt = builder.new_weights("l0/psqt", (L1, psqt.num_inputs()), psqt_init);
                l0_psqt = l0_psqt + l0f.repeat(psqt.num_inputs() / 768);

                let l1 = builder.new_affine("l1/", L1, OUTPUT_BUCKETS * L2);
                let l2 = builder.new_affine("l2/", L2 * 2, OUTPUT_BUCKETS * L3);
                let l3 = builder.new_affine("l3/", L3, OUTPUT_BUCKETS);

                let ft = |pp, psqt, start, end| {
                    (l0_pp.slice(start, end).forward(pp) + l0_psqt.slice_rows(start, end).matmul(psqt)).crelu()
                };
                let stm_hidden = ft(stm_pp, stm_psqt, 0, L1 / 2) * ft(stm_pp, stm_psqt, L1 / 2, L1);
                let ntm_hidden = ft(ntm_pp, ntm_psqt, 0, L1 / 2) * ft(ntm_pp, ntm_psqt, L1 / 2, L1);
                let l0_out = stm_hidden.concat(ntm_hidden);

                let l1_out = l1.forward(l0_out).select(output_buckets);
                let hl2 = l1_out.concat(l1_out.abs_pow(2.0)).crelu();

                let l2_out = l2.forward(hl2).select(output_buckets);
                let hl3 = l2_out.crelu();

                let l3_out = l3.forward(hl3).select(output_buckets);

                let loss = l3_out.sigmoid().squared_error(target);

                (Some(loss.reduce_sum_batch()), vec![("output".to_string(), l3_out)])
            },
        )
    }

    pub fn mapper(&self, wdl: impl bullet_lib::wdl::WdlScheduler) -> ModelInputsMapper<ChessBoard> {
        inputs::make_inputs_mapper((&self.inputs, &self.pp, self.psqt, self.output_buckets), wdl)
    }
}

/// Per-weight AdamW parameters used by `prune.rs`.
pub fn adamw_params(name: &str) -> AdamWParams {
    match name {
        "l0/fac" | "l0/psqt" => AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() },
        "l0/pp/w" => AdamWParams { max_weight: PP_RANGE, min_weight: -PP_RANGE, ..Default::default() },
        "l1/w" => AdamWParams { max_weight: L1_RANGE, min_weight: -L1_RANGE, ..Default::default() },
        _ => AdamWParams::default(),
    }
}

pub fn saved_format() -> Vec<SavedFormat> {
    ["l0/fac", "l0/psqt", "l0/pp/w", "l0/pp/b", "l1/w", "l1/b", "l2/w", "l2/b", "l3/w", "l3/b"]
        .into_iter()
        .map(SavedFormat::id)
        .collect()
}
