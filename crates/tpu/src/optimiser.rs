//! AdamW optimiser state held on the devices, fused with the backward pass into one program.

use std::{collections::BTreeMap, fs::File, io::Write, sync::Arc};

use bullet_compiler::{
    ir::NodeId,
    tensor::{DType, TValue},
};
use bullet_trainer::model::{ModelDefinition, ModelWeights, utils as wutils};

pub use bullet_trainer::optimiser::adam::AdamWParams;

use bullet_compiler::tensor::operation::{SparseMatmul, SparseMatmulBwd, SparseMatmulBwdMulti};

use crate::{
    device::TpuDevice,
    exec::{download, ir_inputs, planned_params, upload},
    hlo::{self, ElemTy, FnBuilder, Param, Ty, Val},
    lower::Plans,
    lower::{self, flat_ty},
    pjrt::{Arg, Buffer, CompileOptions, Event, Executable},
    plan::SparsePlan,
};

pub type Result<T> = std::result::Result<T, String>;

fn err(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Per-replica device state: `[w, m, v]` for every weight, in name order.
type ReplicaState = Vec<[Buffer; 3]>;

/// AdamW optimiser for a model whose weights live on a [`TpuDevice`].
///
/// Mirrors `bullet_trainer::optimiser::Optimiser<_, AdamW<_>>`, including per-weight
/// parameters and the checkpoint format.
pub struct Optimiser {
    device: Arc<TpuDevice>,
    definition: ModelDefinition,
    names: Vec<String>,
    params: BTreeMap<String, AdamWParams>,
    template: ModelWeights,
    state: Vec<ReplicaState>,
    step: Option<TrainStep>,
    plans: BTreeMap<String, SparsePlan>,
}

impl Optimiser {
    pub fn new(
        definition: ModelDefinition,
        weights: ModelWeights,
        device: Arc<TpuDevice>,
        params: AdamWParams,
    ) -> Result<Self> {
        check_params(&params)?;
        let names = weights.iter().map(|(id, _)| id.clone()).collect::<Vec<_>>();
        let params = names.iter().map(|id| (id.clone(), params)).collect();
        let mut opt = Self {
            device,
            definition,
            names,
            params,
            template: weights.clone(),
            state: Vec::new(),
            step: None,
            plans: BTreeMap::new(),
        };
        opt.upload_all(&weights, None)?;
        Ok(opt)
    }

    pub fn device(&self) -> Arc<TpuDevice> {
        self.device.clone()
    }

    pub fn definition(&self) -> &ModelDefinition {
        &self.definition
    }

    pub fn weight_names(&self) -> &[String] {
        &self.names
    }

    pub fn set_params_for_weight(&mut self, id: &str, params: AdamWParams) {
        check_params(&params).unwrap();
        *self.params.get_mut(id).unwrap_or_else(|| panic!("No weight named {id}")) = params;
        self.step = None;
    }

    pub fn set_params(&mut self, params: AdamWParams) {
        for id in self.names.clone() {
            self.set_params_for_weight(&id, params);
        }
    }

    pub fn params(&self, id: &str) -> AdamWParams {
        self.params[id]
    }

    /// Device buffer of a weight on the given replica.
    pub fn weight_buffer(&self, id: &str, replica: usize) -> &Buffer {
        let i = self.index(id);
        &self.state[replica][i][0]
    }

    fn index(&self, id: &str) -> usize {
        self.names.iter().position(|n| n == id).unwrap_or_else(|| panic!("No weight named {id}"))
    }

    fn upload_all(&mut self, weights: &ModelWeights, moments: Option<(&ModelWeights, &ModelWeights)>) -> Result<()> {
        let client = self.device.client().clone();
        let mut state = Vec::new();
        for replica in 0..self.device.replicas() {
            let mut rs = Vec::new();
            for id in &self.names {
                let w = &weights.get(id).values;
                let zeros = TValue::zeros(DType::F32, w.size());
                let (m, v) = match moments {
                    Some((m, v)) => (&m.get(id).values, &v.get(id).values),
                    None => (&zeros, &zeros),
                };
                rs.push([upload(&client, w, replica)?, upload(&client, m, replica)?, upload(&client, v, replica)?]);
            }
            state.push(rs);
        }
        self.state = state;
        Ok(())
    }

    fn download_slot(&self, slot: usize) -> Result<ModelWeights> {
        let mut out = self.template.clone();
        for (i, id) in self.names.iter().enumerate() {
            let value = download(&self.state[0][i][slot])?;
            assert!(out.set(id, value));
        }
        Ok(out)
    }

    /// Copy the current weights back to the host.
    pub fn cpu_weights(&self) -> Result<ModelWeights> {
        self.download_slot(0)
    }

    /// Replace the weights (optimiser moments are kept).
    pub fn load_weights(&mut self, weights: &ModelWeights) -> Result<()> {
        let m = self.download_slot(1)?;
        let v = self.download_slot(2)?;
        self.upload_all(weights, Some((&m, &v)))
    }

    pub fn reset_state(&mut self) -> Result<()> {
        let w = self.cpu_weights()?;
        self.upload_all(&w, None)
    }

    /// Same files as `bullet_trainer`'s `Optimiser::write_to_checkpoint` with AdamW.
    pub fn write_to_checkpoint(&self, path: &str) -> Result<()> {
        let mut file = File::create(format!("{path}/weights.bin")).map_err(err)?;
        self.cpu_weights()?.write_into(&mut file).map_err(err)?;

        for (slot, name) in [(1, "momentum"), (2, "velocity")] {
            let values = self.download_slot(slot)?;
            let mut buf = Vec::new();
            for (id, value) in values.iter() {
                buf.extend_from_slice(&wutils::write_to_byte_buffer(&value.values, id).map_err(err)?);
            }
            File::create(format!("{path}/{name}.bin")).map_err(err)?.write_all(&buf).map_err(err)?;
        }

        Ok(())
    }

    pub fn load_from_checkpoint(&mut self, path: &str) -> Result<()> {
        let mut w = self.template.clone();
        w.load_from(File::open(format!("{path}/weights.bin")).map_err(err)?).map_err(err)?;
        let mut m = self.template.clone();
        m.load_from(File::open(format!("{path}/momentum.bin")).map_err(err)?).map_err(err)?;
        let mut v = self.template.clone();
        v.load_from(File::open(format!("{path}/velocity.bin")).map_err(err)?).map_err(err)?;
        self.upload_all(&w, Some((&m, &v)))
    }

    /// Compile (or reuse) the fused training step for the given global batch size.
    /// Hot/cold plans of the sparse inputs (empty until set, see [`crate::train`]).
    pub fn plans(&self) -> &BTreeMap<String, SparsePlan> {
        &self.plans
    }

    pub fn set_plans(&mut self, plans: BTreeMap<String, SparsePlan>) {
        if plans != self.plans {
            self.plans = plans;
            self.step = None;
        }
    }

    /// Sparse inputs that can use a hot/cold plan: name -> (vocabulary, slots per position).
    ///
    /// These are the inputs only consumed by sparse matmuls.
    pub fn plannable_inputs(&self) -> Result<BTreeMap<String, (usize, usize)>> {
        let (func, ..) = self.definition.lower_backward(&Default::default(), 1, false, false).map_err(err)?;
        let ir = func.ir();
        let mut names = BTreeMap::new();
        for (mid, name) in self.definition.ir().inputs() {
            names.insert(*func.map().get(mid).unwrap(), name.clone());
        }

        let mut info: BTreeMap<NodeId, (usize, usize)> = BTreeMap::new();
        let mut other = std::collections::BTreeSet::new();
        for op in ir.ordered_operations().map_err(err)? {
            let data = op.data();
            let sparse = if let Some(s) = data.downcast::<SparseMatmul>() {
                Some(vec![(op.inputs()[1], *s)])
            } else if let Some(s) = data.downcast::<SparseMatmulBwd>() {
                Some(vec![(op.inputs()[1], s.0)])
            } else {
                data.downcast::<SparseMatmulBwdMulti>()
                    .map(|m| m.inner().iter().enumerate().map(|(i, s)| (op.inputs()[2 * i + 1], s.0)).collect())
            };
            match sparse {
                Some(list) => {
                    for (id, s) in list {
                        info.insert(id, (s.cols().get(), s.nnz().get()));
                    }
                }
                None => other.extend(op.inputs().iter().copied()),
            }
        }

        Ok(info
            .into_iter()
            .filter(|(id, _)| !other.contains(id))
            .filter_map(|(id, v)| names.get(&id).map(|n| (n.clone(), v)))
            .collect())
    }

    pub(crate) fn prepare(&mut self, batch_size: usize) -> Result<()> {
        if self.step.as_ref().map(|s| s.batch_size) != Some(batch_size) {
            self.step = Some(TrainStep::new(self, batch_size)?);
        }
        Ok(())
    }

    /// StableHLO text of the compiled training step, if one has been compiled.
    pub fn train_step_text(&self) -> Option<&str> {
        self.step.as_ref().map(|s| s.text.as_str())
    }

    pub(crate) fn train_step(&self) -> &TrainStep {
        self.step.as_ref().expect("prepare not called")
    }

    /// Launch one fused step without waiting for it (see [`PendingStep`]).
    pub(crate) fn launch_step(&mut self, inputs: Vec<Vec<Buffer>>, lr: Vec<Buffer>) -> Result<PendingStep> {
        let step = self.step.as_ref().expect("prepare not called");
        let state = std::mem::take(&mut self.state);
        let nw = self.names.len();

        let args = state
            .into_iter()
            .zip(inputs.iter().zip(&lr))
            .map(|(rs, (data, lr))| {
                let mut list = Vec::new();
                for [w, m, v] in rs {
                    list.push(Arg::Donated(w));
                    list.push(Arg::Donated(m));
                    list.push(Arg::Donated(v));
                }
                list.extend(data.iter().map(Arg::Borrowed));
                list.push(Arg::Borrowed(lr));
                list
            })
            .collect();

        let (outs, events) = step.exe.execute_async(args)?;

        let mut loss = None;
        for (replica, list) in outs.into_iter().enumerate() {
            let mut it = list.into_iter();
            let mut rs = Vec::with_capacity(nw);
            for _ in 0..nw {
                let w = it.next().ok_or("missing output")?;
                let m = it.next().ok_or("missing output")?;
                let v = it.next().ok_or("missing output")?;
                rs.push([w, m, v]);
            }
            let l = it.next().ok_or("missing loss output")?;
            if replica == 0 {
                loss = Some(l);
            }
            self.state.push(rs);
        }

        Ok(PendingStep { loss: loss.ok_or("no outputs")?, events, _inputs: inputs, _lr: lr })
    }

    /// Run one fused step: gradients of the summed loss, all-reduce, AdamW update.
    ///
    /// `inputs[replica]` holds that replica's shard of every data input (in
    /// [`TrainStep::input_names`] order) and `lr[replica]` the learning rate. Returns the
    /// (device) loss buffer, summed over the whole batch.
    pub(crate) fn execute_step(&mut self, inputs: &[Vec<Buffer>], lr: &[Buffer]) -> Result<Buffer> {
        let step = self.step.as_ref().expect("prepare not called");
        let state = std::mem::take(&mut self.state);
        let nw = self.names.len();

        let args = state
            .into_iter()
            .zip(inputs.iter().zip(lr))
            .map(|(rs, (data, lr))| {
                let mut list = Vec::new();
                for [w, m, v] in rs {
                    list.push(Arg::Donated(w));
                    list.push(Arg::Donated(m));
                    list.push(Arg::Donated(v));
                }
                list.extend(data.iter().map(Arg::Borrowed));
                list.push(Arg::Borrowed(lr));
                list
            })
            .collect();

        let outs = step.exe.execute(args)?;

        let mut loss = None;
        for (replica, list) in outs.into_iter().enumerate() {
            let mut it = list.into_iter();
            let mut rs = Vec::with_capacity(nw);
            for _ in 0..nw {
                let w = it.next().ok_or("missing output")?;
                let m = it.next().ok_or("missing output")?;
                let v = it.next().ok_or("missing output")?;
                rs.push([w, m, v]);
            }
            let l = it.next().ok_or("missing loss output")?;
            if replica == 0 {
                loss = Some(l);
            }
            self.state.push(rs);
        }

        loss.ok_or_else(|| "no outputs".into())
    }
}

/// A launched training step; its inputs are kept alive until it has finished.
pub(crate) struct PendingStep {
    loss: Buffer,
    events: Vec<Event>,
    _inputs: Vec<Vec<Buffer>>,
    _lr: Vec<Buffer>,
}

impl PendingStep {
    /// Wait for the step and return its summed loss.
    pub fn finish(self) -> Result<f32> {
        for e in self.events {
            e.wait()?;
        }
        let TValue::F32(loss) = download(&self.loss)? else { unreachable!() };
        Ok(loss[0])
    }
}

fn check_params(p: &AdamWParams) -> Result<()> {
    if p.max_weight < p.min_weight {
        return Err(format!("Invalid clipping: {} >= {}", p.min_weight, p.max_weight));
    }
    Ok(())
}

/// The compiled training step.
/// A data input argument of the training step.
#[derive(Clone, Debug)]
pub(crate) enum InputArg {
    /// Raw input: name and type.
    Raw(String, DType),
    /// Sparse input in hot/cold form (three arguments: hot, cold positions, cold ids).
    Planned(String),
}

pub(crate) struct TrainStep {
    pub batch_size: usize,
    /// Data inputs in argument order.
    pub inputs: Vec<InputArg>,
    exe: Executable,
    pub text: String,
}

impl TrainStep {
    fn new(opt: &Optimiser, batch_size: usize) -> Result<Self> {
        let replicas = opt.device.replicas();
        if !batch_size.is_multiple_of(replicas) {
            return Err(format!("Batch size {batch_size} is not divisible by {replicas} devices"));
        }
        let local_batch = batch_size / replicas;

        let defn = &opt.definition;
        let (func, gmap, _) = defn.lower_backward(&Default::default(), local_batch, false, false).map_err(err)?;
        let ir = func.ir();
        let map = func.map();

        let mut b = FnBuilder::new(opt.device.precision());
        let mut params = Vec::new();
        let mut leaves: BTreeMap<NodeId, Val> = BTreeMap::new();

        // weights, momenta and velocities, aliased to the matching outputs
        let mut weight_ids = BTreeMap::new();
        for (mid, (name, _)) in defn.ir().weights() {
            weight_ids.insert(name.clone(), *mid);
        }

        let mut wvals = Vec::new();
        for (i, name) in opt.names.iter().enumerate() {
            let mid = weight_ids[name];
            let tid = *map.get(&mid).ok_or("weight not in backward graph")?;
            let ty = flat_ty(ir.get_node(tid).map_err(err)?.ty());
            let mut slots = Vec::new();
            for k in 0..3 {
                let idx = params.len();
                params.push(Param { ty: ty.clone(), alias_output: Some(3 * i + k) });
                slots.push(hlo::arg(idx, ty.clone()));
            }
            leaves.insert(tid, slots[0].clone());
            wvals.push((name.clone(), mid, slots));
        }

        // data inputs, in name order
        let mut input_ids = BTreeMap::new();
        for (mid, name) in defn.ir().inputs() {
            input_ids.insert(name.clone(), *mid);
        }

        let plannable = opt.plannable_inputs()?;
        let mut planned = Plans::new();
        let mut inputs = Vec::new();
        for (name, mid) in &input_ids {
            let tid = *map.get(mid).ok_or("input not in backward graph")?;
            let tty = ir.get_node(tid).map_err(err)?.ty();
            let ty = flat_ty(tty);
            match opt.plans.get(name).filter(|_| plannable.contains_key(name)) {
                Some(plan) => {
                    let (placeholder, p) = planned_params(&mut b, &mut params, tid, ty, plan, local_batch);
                    planned.insert(placeholder.name.clone(), p);
                    leaves.insert(tid, placeholder);
                    inputs.push(InputArg::Planned(name.clone()));
                }
                None => {
                    let idx = params.len();
                    params.push(Param { ty: ty.clone(), alias_output: None });
                    leaves.insert(tid, hlo::arg(idx, ty));
                    inputs.push(InputArg::Raw(name.clone(), tty.dtype()));
                }
            }
        }

        for id in ir_inputs(ir)? {
            if !leaves.contains_key(&id) {
                return Err(format!("Unmapped leaf {id:?} in backward graph"));
            }
        }

        let lr_idx = params.len();
        let scalar1 = Ty::new([1], ElemTy::F32);
        params.push(Param { ty: scalar1.clone(), alias_output: None });
        let lr = hlo::arg(lr_idx, scalar1);

        let vals = lower::lower_ir_planned(&mut b, ir, &leaves, &planned)?;

        let loss_id = *map.get(&defn.loss().ok_or("Loss node not defined!")?).unwrap();
        let loss = b.all_reduce_sum(&vals[&loss_id], replicas);

        let adj = 1.0 / batch_size as f32;
        let mut outputs = Vec::new();
        for (name, mid, slots) in &wvals {
            let gid = gmap[mid];
            let g = b.all_reduce_sum(&vals[&gid], replicas);
            let (w, m, v) = adamw(&mut b, &slots[0], &slots[1], &slots[2], &g, &lr, adj, &opt.params[name]);
            outputs.extend([w, m, v]);
        }
        outputs.push(loss);

        let text = hlo::module("bullet_train_step", &params, &outputs, b, replicas);
        let exe = opt
            .device
            .client()
            .compile(&text, &CompileOptions { num_replicas: replicas, num_outputs: outputs.len() })
            .map_err(|e| format!("Compiling training step: {e}"))?;

        Ok(Self { batch_size, inputs, exe, text })
    }
}

/// bullet's AdamW kernel (`bullet_trainer::optimiser::adam`), elementwise.
#[allow(clippy::too_many_arguments)]
fn adamw(
    b: &mut FnBuilder,
    w: &Val,
    m: &Val,
    v: &Val,
    g: &Val,
    lr: &Val,
    adj: f32,
    p: &AdamWParams,
) -> (Val, Val, Val) {
    let n = w.dims().to_vec();
    let rate = b.reshape(lr, &[]);
    let rate = b.broadcast_in_dim(&rate, &n, &[]);

    let adj = b.splat_f32(adj, &n);
    let grad = b.mul(&adj, g);

    // weight * (1 - decay * rate)
    let decay = b.splat_f32(p.decay, &n);
    let one = b.splat_f32(1.0, &n);
    let dr = b.mul(&decay, &rate);
    let f = b.sub(&one, &dr);
    let weight = b.mul(w, &f);

    // momentum = beta1 * momentum + (1 - beta1) * grad
    let b1 = b.splat_f32(p.beta1, &n);
    let nb1 = b.splat_f32(1.0 - p.beta1, &n);
    let x = b.mul(&b1, m);
    let y = b.mul(&nb1, &grad);
    let momentum = b.add(&x, &y);

    // velocity = beta2 * velocity + (1 - beta2) * grad * grad
    let b2 = b.splat_f32(p.beta2, &n);
    let nb2 = b.splat_f32(1.0 - p.beta2, &n);
    let x = b.mul(&b2, v);
    let y = b.mul(&nb2, &grad);
    let y = b.mul(&y, &grad);
    let velocity = b.add(&x, &y);

    // step = momentum * (sqrt(velocity) + 1e-8)^-1
    let s = b.unary("stablehlo.sqrt", &velocity);
    let eps = b.splat_f32(1e-8, &n);
    let s = b.add(&s, &eps);
    let r = b.div(&one, &s);
    let step = b.mul(&momentum, &r);

    // weight = clamp(weight - rate * step)
    let rs = b.mul(&rate, &step);
    let weight = b.sub(&weight, &rs);
    let lo = b.splat_f32(p.min_weight, &n);
    let hi = b.splat_f32(p.max_weight, &n);
    let weight = b.max(&weight, &lo);
    let weight = b.min(&weight, &hi);

    (weight, momentum, velocity)
}
