//! Lowers the full `prune` backward graph and compares loss and every gradient against bullet's
//! reference interpreter.

mod common;

use std::{collections::BTreeMap, sync::Arc};

use bullet_compiler::tensor::{DType, TValue};
use bullet_tpu::{exec, hlo::Precision, pjrt};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn f32(&mut self, scale: f32) -> f32 {
        ((self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0) * scale
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn client() -> Option<Arc<pjrt::Client>> {
    let path = std::env::var("BULLET_PJRT_PLUGIN").ok()?;
    Some(pjrt::Client::new(pjrt::Api::load(path).unwrap()).unwrap())
}

#[test]
fn prune_backward_matches_interpreter() {
    run(false);
}

#[test]
fn prune_backward_planned_matches_interpreter() {
    run(true);
}

#[test]
fn prune_backward_blocks_matches_interpreter() {
    run_with(true, true);
}

fn run(planned: bool) {
    run_with(planned, false)
}

/// `blocks`: the 12288-feature inputs use features of a single 768-feature block per position
/// (as king-bucketed inputs do) and are encoded as block plans.
fn run_with(planned: bool, blocks: bool) {
    let Some(client) = client() else { return };
    let batch = 32;
    let defn = common::prune_definition();
    let (func, gmap, _) = defn.lower_backward(&Default::default(), batch, false, false).unwrap();
    let ir = func.ir();

    // name the leaves so realistic data can be generated for each of them
    let mut names = BTreeMap::new();
    for (mid, name) in defn.ir().inputs() {
        names.insert(*func.map().get(mid).unwrap(), name.clone());
    }
    for (mid, (name, _)) in defn.ir().weights() {
        names.insert(*func.map().get(mid).unwrap(), name.clone());
    }

    let mut rng = Rng(0xdead_beef_1234_5678);
    let mut inputs = BTreeMap::new();
    for id in exec::ir_inputs(ir).unwrap() {
        let ty = ir.get_node(id).unwrap().ty();
        let n = ty.size().get();
        let name = names.get(&id).map(String::as_str).unwrap_or("?");
        let value = match (ty.dtype(), name) {
            (DType::I32, "buckets") => TValue::I32((0..n).map(|_| rng.below(8) as i32).collect()),
            (DType::I32, _) => {
                let nnz = n / batch;
                let cols = if name.ends_with("pp") { 64368 } else { 12288 };
                let blocked = blocks && name.ends_with("psqt");
                let mut v = Vec::new();
                for p in 0..batch {
                    let active = nnz / 4 + rng.below(nnz / 2);
                    // a skewed block per position, one position with no active feature
                    let block = rng.below(4).min(rng.below(16));
                    for i in 0..nnz {
                        v.push(if i == active || (blocked && p == 3 && i == 0) {
                            -1
                        } else if blocked {
                            (block * 768 + rng.below(768)) as i32
                        } else {
                            rng.below(cols) as i32
                        });
                    }
                }
                TValue::I32(v)
            }
            (DType::F32, "targets") => TValue::F32((0..n).map(|_| 0.5 + rng.f32(0.5)).collect()),
            (DType::F32, _) => TValue::F32((0..n).map(|_| rng.f32(0.05)).collect()),
            (dtype, _) => panic!("Unexpected {dtype:?} input"),
        };
        inputs.insert(id, value);
    }

    let t = std::time::Instant::now();
    let expected = ir.evaluate(inputs.clone()).unwrap().unwrap();
    println!("interpreter: {:?}", t.elapsed());

    let t = std::time::Instant::now();
    let mut plans = BTreeMap::new();
    if planned {
        for (&id, value) in &inputs {
            let name = names.get(&id).map(String::as_str).unwrap_or("?");
            if let (TValue::I32(raw), true) = (value, name.ends_with("pp") || name.ends_with("psqt")) {
                let nnz = raw.len() / batch;
                let vocab = if name.ends_with("pp") { 64368 } else { 12288 };
                let mut plan = if blocks && name.ends_with("psqt") {
                    let size = bullet_tpu::plan::SparsePlan::detect_blocks(raw, nnz, vocab);
                    assert_eq!(size, Some(768), "{name}");
                    bullet_tpu::plan::SparsePlan::blocked(vocab, nnz, 768)
                } else {
                    let mut freq = vec![0u64; vocab];
                    bullet_tpu::plan::SparsePlan::count(raw, nnz, &mut freq);
                    bullet_tpu::plan::SparsePlan::from_frequencies(&freq, nnz, 256)
                };
                let req = plan.requirements(raw).unwrap();
                plan.grow(&req);
                println!("{name}: {}", plan.describe());
                plans.insert(id, plan);
            }
        }
    }
    let prog = exec::IrProgram::compile_planned(&client, ir, Precision::High, plans).unwrap();
    println!("compile: {:?}", t.elapsed());
    let t = std::time::Instant::now();
    let actual = prog.run_host(&inputs).unwrap();
    println!("run: {:?}", t.elapsed());

    let mut gnames = BTreeMap::new();
    for (mid, gid) in &gmap {
        gnames.insert(*gid, defn.ir().weights()[mid].0.clone());
    }

    for (id, e) in &expected {
        let (TValue::F32(e), TValue::F32(a)) = (e, &actual[id]) else { panic!() };
        let scale = e.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
        let worst = e.iter().zip(a).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / scale;
        let name = gnames.get(id).cloned().unwrap_or_else(|| "loss".to_string());
        println!("{name:>10}: max |err| / max |value| = {worst:e} (max |value| {scale:e})");
        assert!(worst < 1e-4, "{name} mismatch");
    }
}
