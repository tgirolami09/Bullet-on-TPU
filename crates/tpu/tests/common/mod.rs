//! The `prune` network, shared with the examples.
#![allow(dead_code)]

#[path = "../../../../examples/advanced/inputs.rs"]
pub mod inputs;
#[path = "../../../../examples/advanced/prune_common.rs"]
pub mod prune_common;

use bullet_trainer::model::{ModelDefinition, ModelInputs};

pub fn prune_inputs()
-> (ModelInputs<inputs::InputTy>, inputs::PawnPawnInputs, bullet_lib::game::inputs::ChessBucketsMirrored) {
    let p = prune_common::Prune::new();
    (p.inputs, p.pp, p.psqt)
}

pub fn prune_definition() -> ModelDefinition {
    prune_common::Prune::new().definition()
}
