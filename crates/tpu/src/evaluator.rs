//! Forward-only evaluation of a model with weights held by an [`Optimiser`].

use std::collections::BTreeMap;

use bullet_compiler::ir::NodeId;
use bullet_trainer::model::ModelDefinition;

use crate::{
    exec::{download, ir_inputs, ir_outputs},
    hlo::{self, FnBuilder, Param},
    lower::{self, flat_ty},
    optimiser::Optimiser,
    pjrt::{Arg, CompileOptions, Executable},
    train::HostBatch,
};

pub type Result<T> = std::result::Result<T, String>;

fn err(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

enum Leaf {
    Weight(String),
    Input(String),
}

struct Program {
    exe: Executable,
    leaves: Vec<Leaf>,
    outputs: Vec<String>,
}

/// Evaluates the named outputs of a model on device 0.
pub struct Evaluator {
    definition: ModelDefinition,
    programs: BTreeMap<usize, Program>,
}

impl Evaluator {
    pub fn new(definition: ModelDefinition) -> Self {
        Self { definition, programs: BTreeMap::new() }
    }

    fn compile(&self, opt: &Optimiser, batch: usize) -> Result<Program> {
        let defn = &self.definition;
        let func = defn.lower_forward(batch).map_err(err)?;
        let ir = func.ir();
        let map = func.map();

        let mut names: BTreeMap<NodeId, Leaf> = BTreeMap::new();
        for (mid, (name, _)) in defn.ir().weights() {
            names.insert(*map.get(mid).unwrap(), Leaf::Weight(name.clone()));
        }
        for (mid, name) in defn.ir().inputs() {
            names.insert(*map.get(mid).unwrap(), Leaf::Input(name.clone()));
        }

        let mut b = FnBuilder::new(opt.device().precision());
        let mut params = Vec::new();
        let mut vals = BTreeMap::new();
        let mut leaves = Vec::new();
        for id in ir_inputs(ir)? {
            let ty = flat_ty(ir.get_node(id).map_err(err)?.ty());
            vals.insert(id, hlo::arg(params.len(), ty.clone()));
            params.push(Param { ty, alias_output: None });
            leaves.push(names.remove(&id).ok_or("Unknown leaf in forward graph")?);
        }

        let vals = lower::lower_ir(&mut b, ir, &vals)?;

        let mut outputs = Vec::new();
        let mut outs = Vec::new();
        let ids = ir_outputs(ir);
        for (mid, name) in defn.outputs() {
            let tid = *map.get(mid).unwrap();
            if !ids.contains(&tid) {
                return Err(format!("Output {name} missing from forward graph"));
            }
            outputs.push(name.clone());
            outs.push(vals[&tid].clone());
        }

        let text = hlo::module("bullet_forward", &params, &outs, b, 1);
        let exe = opt.device().client().compile(&text, &CompileOptions { num_replicas: 1, num_outputs: outs.len() })?;
        Ok(Program { exe, leaves, outputs })
    }

    /// Evaluate `batch` with the optimiser's current weights.
    pub fn evaluate(
        &mut self,
        opt: &Optimiser,
        batch: &HostBatch,
        batch_size: usize,
    ) -> Result<BTreeMap<String, Vec<f32>>> {
        if !self.programs.contains_key(&batch_size) {
            let prog = self.compile(opt, batch_size)?;
            self.programs.insert(batch_size, prog);
        }
        let prog = &self.programs[&batch_size];
        let client = opt.device().client().clone();

        let mut owned = Vec::new();
        for leaf in &prog.leaves {
            if let Leaf::Input(name) = leaf {
                let buf = batch.inputs.get(name).ok_or_else(|| format!("Missing input {name}"))?;
                let b = match buf.dtype() {
                    bullet_compiler::tensor::DType::F32 => client.buffer_from_host(buf.as_slice::<f32>().unwrap(), 0),
                    bullet_compiler::tensor::DType::I32 => client.buffer_from_host(buf.as_slice::<i32>().unwrap(), 0),
                    dtype => Err(format!("Input {name} has unsupported type {dtype:?}")),
                }?;
                owned.push(b);
            }
        }

        let mut it = owned.iter();
        let args = prog
            .leaves
            .iter()
            .map(|leaf| match leaf {
                Leaf::Weight(name) => Arg::Borrowed(opt.weight_buffer(name, 0)),
                Leaf::Input(_) => Arg::Borrowed(it.next().unwrap()),
            })
            .collect();

        let outs = prog.exe.execute(vec![args])?;
        let mut res = BTreeMap::new();
        for (name, buf) in prog.outputs.iter().zip(&outs[0]) {
            res.insert(name.clone(), download(buf)?.f32().to_vec());
        }
        Ok(res)
    }
}
