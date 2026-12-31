//! Trains a network on TPU, comparing against bullet's interpreter and optimisers written out
//! below. The network is one that uses every way of encoding sparse inputs.
#![cfg(feature = "tpu")]

use std::{collections::BTreeMap, sync::Arc};

use bullet_compiler::tensor::TValue;
use bullet_gpu::runtime::{Gpu, tpu::Tpu};
use bullet_trainer::{
    model::{InitSettings, ModelDefinition, ModelInputs, ModelWeights},
    optimiser::{
        Optimiser, OptimiserState,
        adam::{AdamW, AdamWParams},
        radam::{RAdam, RAdamParams},
        ranger::{Ranger, RangerParams},
    },
    run::{
        DataLoader, DataLoadingError, DefaultDevice, HostPool, PreparedBatchHost, Step, TrainingEvent,
        TrainingSchedule, TrainingSteps, train_with_observer,
    },
};

const BATCH_SIZE: usize = 64;
const STEPS: usize = 8;
const LR: f32 = 1e-3;

const PAIRS: usize = 5000;
const SQUARES: usize = 1536;
const ACTIVE: usize = 24;

fn definition() -> ModelDefinition {
    let inputs = ModelInputs::default()
        .add_sparse("stm/pairs", (PAIRS, 1), ACTIVE)
        .add_sparse("ntm/pairs", (PAIRS, 1), ACTIVE)
        .add_sparse("stm/squares", (SQUARES, 1), ACTIVE)
        .add_sparse("ntm/squares", (SQUARES, 1), ACTIVE)
        .add_sparse("buckets", (4, 1), 1)
        .add_dense("targets", (1, 1));

    ModelDefinition::build(
        &inputs,
        |builder, (((((stm_pairs, ntm_pairs), stm_squares), ntm_squares), buckets), target)| {
            let pairs = builder.new_affine("pairs/", PAIRS, 16);
            let shared = builder.new_weights("shared", (16, 768), InitSettings::Zeroed);
            let init = InitSettings::Normal { mean: 0.0, stdev: 0.25 };
            let squares = builder.new_weights("squares", (16, SQUARES), init);
            let squares = squares + shared.repeat(SQUARES / 768);
            let l1 = builder.new_affine("l1/", 16, 4 * 8);
            let l2 = builder.new_affine("l2/", 16, 4);

            let hidden = |p, s, a, b| (pairs.slice(a, b).forward(p) + squares.slice_rows(a, b).matmul(s)).crelu();
            let stm = hidden(stm_pairs, stm_squares, 0, 8) * hidden(stm_pairs, stm_squares, 8, 16);
            let ntm = hidden(ntm_pairs, ntm_squares, 0, 8) * hidden(ntm_pairs, ntm_squares, 8, 16);
            let l1_out = l1.forward(stm.concat(ntm)).select(buckets);
            let l2_out = l2.forward(l1_out.concat(l1_out.abs_pow(2.0)).crelu()).select(buckets);

            let loss = l2_out.sigmoid().squared_error(target);
            (Some(loss.reduce_sum_batch()), vec![("output".to_string(), l2_out)])
        },
    )
}

type Batch = BTreeMap<String, TValue>;

fn batches() -> Vec<Batch> {
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut below = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };

    let mut batch = |step: usize| {
        let mut batch = Batch::new();

        for (name, features) in
            [("stm/pairs", PAIRS), ("ntm/pairs", PAIRS), ("stm/squares", SQUARES), ("ntm/squares", SQUARES)]
        {
            let mut indices = Vec::new();
            for _ in 0..BATCH_SIZE {
                // later batches need more room than the ones before
                let active = below(2 + step * (ACTIVE - 1) / STEPS);
                // all in the same half, other than in one of the later batches
                let half = (features == SQUARES && step != 5).then(|| below(2));

                for i in 0..ACTIVE {
                    // anything after the first invalid index should be ignored
                    indices.push(match half {
                        _ if i == active => [-1, features as i32 + 3][below(2)],
                        Some(half) => (half * features / 2 + below(features / 2)) as i32,
                        None => below(features) as i32,
                    });
                }
            }
            batch.insert(name.into(), TValue::I32(indices));
        }

        batch.insert("buckets".into(), TValue::I32((0..BATCH_SIZE).map(|_| below(4) as i32).collect()));
        batch.insert("targets".into(), TValue::F32((0..BATCH_SIZE).map(|_| below(1001) as f32 / 1000.0).collect()));
        batch
    };

    (0..STEPS).map(&mut batch).collect()
}

struct Loader(Vec<Batch>);

impl DataLoader for Loader {
    fn map_batches<G: Gpu, F: FnMut(PreparedBatchHost<G>) -> bool>(
        self,
        pool: &Arc<HostPool<G>>,
        _: Step,
        _: usize,
        mut f: F,
    ) -> Result<(), DataLoadingError> {
        for batch in self.0 {
            let mut inputs = BTreeMap::new();
            for (name, value) in batch {
                let mut buf = pool.take(value.dtype(), value.size()).unwrap();
                match &value {
                    TValue::I32(value) => buf.as_mut_slice().unwrap().copy_from_slice(value),
                    TValue::F32(value) => buf.as_mut_slice().unwrap().copy_from_slice(value),
                    _ => unreachable!(),
                }
                inputs.insert(name, buf);
            }

            if f(PreparedBatchHost::new(pool.clone(), inputs)) {
                break;
            }
        }

        Ok(())
    }
}

/// State of each parameter in a tensor
#[derive(Clone, Copy, Default)]
struct Param {
    weight: f32,
    momentum: f32,
    velocity: f32,
    slow: f32,
}

type Update = fn(step: i32, grad: f32, param: &mut Param);

fn adamw(_: i32, grad: f32, x: &mut Param) {
    x.momentum = 0.9 * x.momentum + 0.1 * grad;
    x.velocity = 0.999 * x.velocity + (1.0 - 0.999) * grad * grad;
    let weight = x.weight * (1.0 - 0.01 * LR) - LR * x.momentum / (x.velocity.sqrt() + 1e-8);
    x.weight = weight.clamp(-1.98, 1.98);
}

fn radam_with(beta1: f32, decay: f32, step: i32, grad: f32, x: &mut Param) {
    x.momentum = beta1 * x.momentum + (1.0 - beta1) * grad;
    x.velocity = 0.999 * x.velocity + (1.0 - 0.999) * grad * grad;

    let (beta1_t, beta2_t) = (beta1.powi(step), 0.999f32.powi(step));
    let n_max = 2.0 / (1.0 - 0.999f32) - 1.0;
    let n = n_max - 2.0 * step as f32 * beta2_t / (1.0 - beta2_t);
    if n > 5.0 {
        let scale = (1.0 - beta2_t) * (n - 4.0) / (n_max - 4.0) * (n - 2.0) / n * n_max / (n_max - 2.0);
        let rate = LR * scale.sqrt() / (1.0 - beta1_t);
        x.weight = x.weight * (1.0 - decay * rate) - rate * x.momentum / (x.velocity.sqrt() + 1e-8);
    } else {
        let rate = LR / (1.0 - beta1_t);
        x.weight = x.weight * (1.0 - decay * rate) - rate * x.momentum;
    }
}

fn radam(step: i32, grad: f32, x: &mut Param) {
    radam_with(0.9, 0.0, step, grad, x);
}

fn ranger(step: i32, grad: f32, x: &mut Param) {
    if step == 1 {
        x.slow = x.weight;
    }
    radam_with(0.99, 0.01, step, grad, x);
    x.weight = x.weight.clamp(-1.98, 1.98);
    if step % 6 == 0 {
        x.weight = 0.5 * (x.weight + x.slow);
        x.slow = x.weight;
    }
}

fn check<O: OptimiserState<Tpu>>(params: O::Params, update: Update) {
    let device = DefaultDevice::new(0).unwrap();
    println!("{}", device.props().name());

    let defn = definition();
    let mut weights = ModelWeights::new(&defn, 42);
    let mut state = BTreeMap::new();
    for (name, value) in weights.iter() {
        let values = value.values.f32().iter();
        state.insert(name.clone(), values.map(|&weight| Param { weight, ..Default::default() }).collect::<Vec<_>>());
    }

    let mut optimiser = Optimiser::<_, O>::new(definition(), weights.clone(), device, params).unwrap();
    let mut actual = Vec::new();
    let steps = TrainingSteps {
        batch_size: BATCH_SIZE,
        batches_per_superbatch: STEPS / 2,
        start_superbatch: 1,
        end_superbatch: 2,
    };
    let schedule = TrainingSchedule { steps, log_rate: 1, lr_schedule: Box::new(|_| LR), track_grad_norms: true };
    train_with_observer(&mut optimiser, schedule, Loader(batches()), |_, _| {}, |_, _| {}, &mut |event| {
        if let TrainingEvent::BatchCompleted { loss, grad_norm, .. } = event {
            actual.push((*loss, grad_norm.clone().unwrap()));
        }
    })
    .unwrap();

    let (func, grads, _) = defn.lower_backward(&Default::default(), BATCH_SIZE, false, false).unwrap();
    let nodes = func.map();
    assert_eq!(actual.len(), STEPS);

    for (step, (batch, (loss, norms))) in batches().into_iter().zip(actual).enumerate() {
        let mut inputs = BTreeMap::new();
        for (id, (name, _)) in defn.ir().weights() {
            inputs.insert(nodes[id], weights.get(name).values.clone());
        }
        for (id, name) in defn.ir().inputs() {
            inputs.insert(nodes[id], batch[name].clone());
        }

        let out = func.ir().evaluate(inputs).unwrap().unwrap();
        let expected = out[&nodes[&defn.loss().unwrap()]].f32()[0] / BATCH_SIZE as f32;
        println!("step {step}: loss {loss}, expected {expected}");
        assert!((loss - expected).abs() < 1e-5);

        for (id, (name, _)) in defn.ir().weights() {
            let grad = out[&grads[id]].f32().iter().map(|g| g / BATCH_SIZE as f32).collect::<Vec<_>>();
            let norm = grad.iter().map(|g| g * g).sum::<f32>().sqrt();
            assert!((norms[name] - norm).abs() < 1e-3 * norm.max(1e-3), "{name}: {} vs {norm}", norms[name]);

            let state = state.get_mut(name).unwrap();
            state.iter_mut().zip(grad).for_each(|(x, g)| update(step as i32 + 1, g, x));
            weights.set(name, TValue::F32(state.iter().map(|x| x.weight).collect()));
        }
    }

    // gradients that are nearly zero have a large relative error, which optimisers amplify, so
    // compare with how far weights can have moved
    let actual = optimiser.cpu_weights().unwrap();
    for (name, expected) in weights.iter() {
        let (a, e) = (actual.get(name).values.f32(), expected.values.f32());
        let error = a.iter().zip(e).map(|(a, e)| (a - e).abs()).fold(0.0, f32::max);
        println!("{name}: {:.3}% error", 100.0 * error / (LR * STEPS as f32));
        assert!(error < 0.05 * LR * STEPS as f32, "{name}: {error}");
    }
}

#[test]
fn trains_with_adamw() {
    check::<AdamW<_>>(AdamWParams::default(), adamw);
}

#[test]
fn trains_with_radam() {
    check::<RAdam<_>>(RAdamParams::default(), radam);
}

#[test]
fn trains_with_ranger() {
    check::<Ranger<_>>(RangerParams::default(), ranger);
}
