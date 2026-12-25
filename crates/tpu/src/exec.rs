//! Compiling and running a whole [`TensorIR`] as a single PJRT program.

use std::{collections::BTreeMap, sync::Arc};

use bullet_compiler::{
    ir::NodeId,
    tensor::{TValue, TensorIR},
};

use crate::{
    hlo::{self, ElemTy, FnBuilder, Param, Precision, Ty, Val},
    lower::{self, Planned, Plans, flat_ty},
    pjrt::{Arg, Buffer, Client, CompileOptions, Executable},
    plan::SparsePlan,
};

pub type Result<T> = std::result::Result<T, String>;

fn err(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Leaf (input) nodes of `ir`, in ascending id order.
pub fn ir_inputs(ir: &TensorIR) -> Result<Vec<NodeId>> {
    let mut ids = Vec::new();
    for node in ir.ir().nodes() {
        if ir.is_input(node.id()).map_err(err)? {
            ids.push(node.id());
        }
    }
    Ok(ids)
}

/// Registered output nodes of `ir`, in ascending id order.
pub fn ir_outputs(ir: &TensorIR) -> Vec<NodeId> {
    ir.ir().nodes().map(|n| n.id()).filter(|&id| ir.is_output(id)).collect()
}

/// A [`TensorIR`] compiled for a single device.
pub struct IrProgram {
    exe: Executable,
    client: Arc<Client>,
    inputs: Vec<NodeId>,
    outputs: Vec<NodeId>,
    plans: BTreeMap<NodeId, SparsePlan>,
    text: String,
}

/// Function parameters for a sparse input in hot/cold form, and its placeholder value.
///
/// Every parameter is 1-dimensional: TPU buffers of higher rank use a tiled memory layout, so a
/// flat host upload must never be bound to a multi-dimensional parameter (it is either rejected
/// or, when the padded sizes happen to agree, silently read in the wrong order). The hot indices
/// are reshaped to `[positions, k_hot]` inside the program.
pub fn planned_params(
    b: &mut FnBuilder,
    params: &mut Vec<Param>,
    id: NodeId,
    ty: Ty,
    plan: &SparsePlan,
    positions: usize,
) -> (Val, Planned) {
    let mut add = |len: usize| {
        let ty = Ty::new([len], ElemTy::I32);
        params.push(Param { ty: ty.clone(), alias_output: None });
        hlo::arg(params.len() - 1, ty)
    };
    let [l0, l1, l2] = plan.param_lens(positions);
    let hot = add(l0);
    let cold_pos = add(l1);
    let cold_id = add(l2);
    let hot = b.reshape(&hot, &plan.first_dims(positions));
    let placeholder = Val { name: format!("%planned{}", id.inner()), ty };
    let blocks = plan.blocks.as_ref().map(|bl| (bl.size, bl.caps.clone()));
    (placeholder, Planned { hot, cold_pos, cold_id, hot_ids: plan.hot_ids.clone(), blocks })
}

impl IrProgram {
    pub fn compile(client: &Arc<Client>, ir: &TensorIR, precision: Precision) -> Result<Self> {
        Self::compile_planned(client, ir, precision, BTreeMap::new())
    }

    /// Compile with some sparse input leaves given in hot/cold form (`positions` rows each).
    pub fn compile_planned(
        client: &Arc<Client>,
        ir: &TensorIR,
        precision: Precision,
        plans: BTreeMap<NodeId, SparsePlan>,
    ) -> Result<Self> {
        let inputs = ir_inputs(ir)?;
        let outputs = ir_outputs(ir);

        let mut b = FnBuilder::new(precision);
        let mut params = Vec::new();
        let mut vals = BTreeMap::new();
        let mut planned = Plans::new();
        for &id in &inputs {
            let ty = flat_ty(ir.get_node(id).map_err(err)?.ty());
            if let Some(plan) = plans.get(&id) {
                let positions = ty.size() / plan.nnz;
                let (placeholder, p) = planned_params(&mut b, &mut params, id, ty, plan, positions);
                planned.insert(placeholder.name.clone(), p);
                vals.insert(id, placeholder);
            } else {
                params.push(Param { ty: ty.clone(), alias_output: None });
                vals.insert(id, hlo::arg(params.len() - 1, ty));
            }
        }

        let vals = lower::lower_ir_planned(&mut b, ir, &vals, &planned)?;
        let outs = outputs.iter().map(|id| vals[id].clone()).collect::<Vec<_>>();
        let text = hlo::module("bullet_ir", &params, &outs, b, 1);
        let exe = client
            .compile(&text, &CompileOptions { num_replicas: 1, num_outputs: outs.len() })
            .map_err(|e| format!("{e}\n{text}"))?;

        Ok(Self { exe, client: client.clone(), inputs, outputs, plans, text })
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn inputs(&self) -> &[NodeId] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[NodeId] {
        &self.outputs
    }

    fn upload_inputs(&self, inputs: &BTreeMap<NodeId, TValue>) -> Result<Vec<Buffer>> {
        let mut bufs = Vec::new();
        for id in &self.inputs {
            let value = inputs.get(id).ok_or(format!("Missing input {id:?}"))?;
            match (self.plans.get(id), value) {
                (Some(plan), TValue::I32(raw)) => {
                    let e = plan.encode(raw);
                    bufs.push(self.client.buffer_from_host(&e.hot, 0)?);
                    bufs.push(self.client.buffer_from_host(&e.cold_pos, 0)?);
                    bufs.push(self.client.buffer_from_host(&e.cold_id, 0)?);
                }
                (Some(_), _) => return Err("Planned input must be i32".into()),
                (None, v) => bufs.push(upload(&self.client, v, 0)?),
            }
        }
        Ok(bufs)
    }

    /// Run with host inputs, returning host outputs.
    pub fn run_host(&self, inputs: &BTreeMap<NodeId, TValue>) -> Result<BTreeMap<NodeId, TValue>> {
        let bufs = self.upload_inputs(inputs)?;
        let outs = self.exe.execute(vec![bufs.iter().map(Arg::Borrowed).collect()])?;
        let mut res = BTreeMap::new();
        for (id, buf) in self.outputs.iter().zip(&outs[0]) {
            res.insert(*id, download(buf)?);
        }
        Ok(res)
    }
}

pub fn upload(client: &Arc<Client>, value: &TValue, device: usize) -> Result<Buffer> {
    match value {
        TValue::F32(x) => client.buffer_from_host(x, device),
        TValue::F16(x) => client.buffer_from_host(x, device),
        TValue::Bf16(x) => client.buffer_from_host(x, device),
        TValue::I32(x) => client.buffer_from_host(x, device),
    }
}

pub fn download(buf: &Buffer) -> Result<TValue> {
    Ok(match buf.element_type() {
        crate::pjrt::ElementType::F32 => TValue::F32(buf.to_vec()?),
        crate::pjrt::ElementType::F16 => TValue::F16(buf.to_vec()?),
        crate::pjrt::ElementType::Bf16 => TValue::Bf16(buf.to_vec()?),
        crate::pjrt::ElementType::I32 => TValue::I32(buf.to_vec()?),
    })
}
