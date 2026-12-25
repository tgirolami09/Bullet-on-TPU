//! A few fused training steps (backward + all-reduce + AdamW) against a host reference built
//! from bullet's interpreter and bullet's AdamW formula.

mod common;

use std::collections::BTreeMap;

use bullet_compiler::tensor::{DType, TValue};
use bullet_gpu::buffer::PinnedBuffer;
use bullet_tpu::{AdamWParams, Optimiser, TpuDevice, hlo::Precision, host_pool, train_on_batch};
use bullet_trainer::{model::ModelWeights, run::PreparedBatchHost};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn unit(&mut self) -> f32 {
        (self.next() % 1_000_001) as f32 / 1_000_000.0
    }
}

fn batch_values(rng: &mut Rng, batch: usize) -> BTreeMap<String, TValue> {
    let (inputs, pp, psqt) = common::prune_inputs();
    let _ = inputs;
    use bullet_lib::game::inputs::SparseInputType;
    let mut out = BTreeMap::new();
    for (name, nnz, cols) in [
        ("stm/pp", pp.max_active(), pp.num_inputs()),
        ("ntm/pp", pp.max_active(), pp.num_inputs()),
        ("stm/psqt", psqt.max_active(), psqt.num_inputs()),
        ("ntm/psqt", psqt.max_active(), psqt.num_inputs()),
    ] {
        let mut v = Vec::new();
        for _ in 0..batch {
            let active = 1 + rng.below(nnz / 3);
            for i in 0..nnz {
                v.push(if i == active { -1 } else { rng.below(cols) as i32 });
            }
        }
        out.insert(name.to_string(), TValue::I32(v));
    }
    out.insert("buckets".into(), TValue::I32((0..batch).map(|_| rng.below(8) as i32).collect()));
    out.insert("targets".into(), TValue::F32((0..batch).map(|_| rng.unit()).collect()));
    out
}

fn params_for(name: &str) -> AdamWParams {
    match name {
        "l0/fac" | "l0/psqt" => AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() },
        "l0/pp/w" => AdamWParams { max_weight: 0.01, min_weight: -0.01, ..Default::default() },
        _ => AdamWParams::default(),
    }
}

/// Host reference: interpreter gradients + bullet's AdamW.
struct Reference {
    w: ModelWeights,
    m: BTreeMap<String, Vec<f32>>,
    v: BTreeMap<String, Vec<f32>>,
}

impl Reference {
    fn step(&mut self, batch: &BTreeMap<String, TValue>, batch_size: usize, lr: f32) -> f32 {
        let defn = common::prune_definition();
        let (func, gmap, _) = defn.lower_backward(&Default::default(), batch_size, false, false).unwrap();
        let mut inputs = BTreeMap::new();
        for (mid, (name, _)) in defn.ir().weights() {
            inputs.insert(*func.map().get(mid).unwrap(), self.w.get(name).values.clone());
        }
        for (mid, name) in defn.ir().inputs() {
            inputs.insert(*func.map().get(mid).unwrap(), batch[name].clone());
        }
        let out = func.ir().evaluate(inputs).unwrap().unwrap();
        let loss = out[func.map().get(&defn.loss().unwrap()).unwrap()].f32()[0];

        let adj = 1.0 / batch_size as f32;
        for (mid, (name, _)) in defn.ir().weights() {
            let g = out[&gmap[mid]].f32();
            let p = params_for(name);
            let mut w = self.w.get(name).values.f32().to_vec();
            let m = self.m.entry(name.clone()).or_insert_with(|| vec![0.0; w.len()]);
            let v = self.v.entry(name.clone()).or_insert_with(|| vec![0.0; w.len()]);
            for i in 0..w.len() {
                let grad = adj * g[i];
                let mut weight = w[i] * (1.0 - p.decay * lr);
                m[i] = p.beta1 * m[i] + (1.0 - p.beta1) * grad;
                v[i] = p.beta2 * v[i] + (1.0 - p.beta2) * grad * grad;
                let step = m[i] * (1.0 / (v[i].sqrt() + 1e-8));
                weight = (weight - lr * step).max(p.min_weight).min(p.max_weight);
                w[i] = weight;
            }
            self.w.set(name, TValue::F32(w));
        }

        loss / batch_size as f32
    }
}

fn run(replicas: usize, precision: Precision) {
    let Ok(path) = std::env::var("BULLET_PJRT_PLUGIN") else { return };
    let device = match TpuDevice::with_plugin(path, Some(replicas), precision) {
        Ok(d) => d,
        Err(e) if e.contains("are available") => return println!("skipped: {e}"),
        Err(e) => panic!("{e}"),
    };
    let defn = common::prune_definition();
    let weights = ModelWeights::new(&defn, 12412421);

    let mut opt = Optimiser::new(defn, weights.clone(), device, AdamWParams::default()).unwrap();
    for name in opt.weight_names().to_vec() {
        opt.set_params_for_weight(&name, params_for(&name));
    }

    let initial = weights.clone();
    let mut reference = Reference { w: weights, m: BTreeMap::new(), v: BTreeMap::new() };
    let pool = host_pool();
    let mut rng = Rng(42);
    let batch_size = 64;

    for step in 0..3 {
        let values = batch_values(&mut rng, batch_size);
        let host =
            values.iter().map(|(k, v)| (k.clone(), PinnedBuffer::from_host(&pool.device(), v).unwrap())).collect();
        let batch = PreparedBatchHost::new(pool.clone(), host);
        let lr = 1e-3;
        let loss = train_on_batch(&mut opt, &batch, batch_size, lr).unwrap();
        let expected = reference.step(&values, batch_size, lr);
        println!("replicas {replicas} step {step}: loss {loss} reference {expected}");
        assert!((loss - expected).abs() <= 1e-5 * expected.abs().max(1.0));
    }

    let actual = opt.cpu_weights().unwrap();
    // AdamW normalises each gradient by its own magnitude, so rounding differences in near-zero
    // gradients become differences in the update itself: compare against the total possible
    // movement (lr per step). On a TPU, f32 matmuls (and High precision even more) round
    // differently from the host reference, so the allowed fraction depends on the precision.
    let movement = 3.0 * 1e-3;
    let allowed = match precision {
        Precision::High | Precision::Default => 0.1,
        Precision::Highest => 0.01,
    };
    let mut failed = Vec::new();
    for (name, value) in reference.w.iter() {
        let e = value.values.f32();
        let a = actual.get(name).values.f32();
        let scale = e.iter().fold(0f32, |m, x| m.max(x.abs()));
        let worst = e.iter().zip(a).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let changed = e.iter().zip(initial.get(name).values.f32()).filter(|(x, y)| x != y).count();
        println!(
            "{name:>10}: max |err| {worst:e} = {:.2}% of the possible movement (max |w| {scale:e}, {changed} changed)",
            100.0 * worst / movement
        );
        if worst > allowed * movement {
            failed.push(name.clone());
        }
    }
    assert!(failed.is_empty(), "weights out of tolerance: {failed:?}");
    let _ = DType::F32;
}

#[test]
fn single_device() {
    run(1, Precision::Highest);
}

#[test]
fn four_devices() {
    run(4, Precision::Highest);
}

/// The production configuration on a TPU v5e-8 (skipped where fewer devices are available).
#[test]
fn eight_devices_high_precision() {
    run(8, Precision::High);
}
