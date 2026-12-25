//! Checks the StableHLO lowering of every supported op against bullet's reference interpreter
//! (`TensorIR::evaluate`), using the PJRT plugin given by `BULLET_PJRT_PLUGIN`.

// comparisons are negated so that NaN counts as a mismatch
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::{collections::BTreeMap, sync::Arc};

use bullet_compiler::tensor::{
    DType, DValue, IRBuilder, TNode, TValue, TensorIR, bf16, f16,
    operation::{
        CABinary, Matmul, MatrixLayout, Select, SelectPad, SparseMatmul, SparseMatmulBwd, SparseMatmulBwdMulti, Unary,
    },
};
use bullet_tpu::{exec, hlo::Precision, pjrt};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn f32(&mut self) -> f32 {
        (self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn client() -> Option<Arc<pjrt::Client>> {
    let path = std::env::var("BULLET_PJRT_PLUGIN").ok()?;
    let api = pjrt::Api::load(path).unwrap();
    Some(pjrt::Client::new(api).unwrap())
}

fn random_inputs(
    ir: &TensorIR,
    rng: &mut Rng,
    ints: &BTreeMap<bullet_compiler::ir::NodeId, Vec<i32>>,
) -> BTreeMap<bullet_compiler::ir::NodeId, TValue> {
    let mut inputs = BTreeMap::new();
    for id in exec::ir_inputs(ir).unwrap() {
        let ty = ir.get_node(id).unwrap().ty();
        let v = match ty.dtype() {
            DType::F32 => TValue::F32((0..ty.size().get()).map(|_| rng.f32()).collect()),
            DType::F16 => TValue::F16((0..ty.size().get()).map(|_| f16::from_f32(rng.f32())).collect()),
            DType::Bf16 => TValue::Bf16((0..ty.size().get()).map(|_| bf16::from_f32(rng.f32())).collect()),
            DType::I32 => TValue::I32(ints.get(&id).cloned().expect("integer inputs must be given")),
        };
        inputs.insert(id, v);
    }
    inputs
}

/// Compares one output, printing its worst element; returns a description of any failure.
fn compare(name: &str, expected: &TValue, actual: &TValue, tol: f32) -> Option<String> {
    match (expected, actual) {
        (TValue::F32(e), TValue::F32(a)) => {
            assert_eq!(e.len(), a.len(), "{name}: length");
            let (mut worst, mut at) = (0.0f32, 0);
            for (i, (x, y)) in e.iter().zip(a).enumerate() {
                if x.is_nan() && y.is_nan() {
                    continue;
                }
                let err = (x - y).abs() / x.abs().max(1.0);
                if !(err <= worst) {
                    (worst, at) = (err, i);
                }
            }
            println!("{name}: max rel err {worst:e} at [{at}] (expected {}, got {})", e[at], a[at]);
            (!(worst <= tol)).then(|| format!("{name}[{at}]: expected {}, got {}", e[at], a[at]))
        }
        (TValue::I32(e), TValue::I32(a)) => {
            let bad = e.iter().zip(a).position(|(x, y)| x != y);
            println!("{name}: {}", if bad.is_some() { "integer mismatch" } else { "exact" });
            bad.map(|i| format!("{name}[{i}]: expected {}, got {}", e[i], a[i]))
        }
        (TValue::F16(_), TValue::F16(_)) | (TValue::Bf16(_), TValue::Bf16(_)) => {
            let bad = (0..expected.size()).find(|&i| expected.read(i) != actual.read(i));
            println!("{name}: {}", if bad.is_some() { "half precision mismatch" } else { "exact" });
            bad.map(|i| format!("{name}[{i}]: expected {}, got {}", expected.read(i), actual.read(i)))
        }
        _ => Some(format!("{name}: dtype mismatch")),
    }
}

fn check_with(
    client: &Arc<pjrt::Client>,
    name: &str,
    ir: &TensorIR,
    inputs: &BTreeMap<bullet_compiler::ir::NodeId, TValue>,
    tol: f32,
) {
    let expected = ir.evaluate(inputs.clone()).unwrap().unwrap();
    let prog = exec::IrProgram::compile(client, ir, Precision::Highest).unwrap();
    let actual = prog.run_host(inputs).unwrap();
    let failures = expected
        .iter()
        .filter_map(|(id, e)| compare(&format!("{name}/{id:?}"), e, &actual[id], tol))
        .collect::<Vec<_>>();
    assert!(failures.is_empty(), "{} outputs out of tolerance:\n{}", failures.len(), failures.join("\n"));
}

fn check(client: &Arc<pjrt::Client>, name: &str, ir: TensorIR, tol: f32) {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let inputs = random_inputs(&ir, &mut rng, &BTreeMap::new());
    check_with(client, name, &ir, &inputs, tol);
}

#[test]
fn pointwise() {
    let Some(client) = client() else { return };

    let b = IRBuilder::default();
    let x = b.add_input(64, DType::F32);
    let y = b.add_input(64, DType::F32);
    let mut outs: Vec<TNode> = vec![
        x.binary(y, CABinary::Add).unwrap(),
        x.binary(y, CABinary::Mul).unwrap(),
        x.binary(y, CABinary::Min).unwrap(),
        x.binary(y, CABinary::Max).unwrap(),
    ];
    for op in [
        Unary::Sin,
        Unary::Cos,
        Unary::Tan,
        Unary::Sinh,
        Unary::Cosh,
        Unary::Tanh,
        Unary::Exp,
        Unary::Sgn,
        Unary::Abs,
        Unary::Reciprocal,
        Unary::IsPositive,
        Unary::IsZero,
        Unary::IsNonNegative,
        Unary::Round,
        Unary::Truncate,
        Unary::Identity,
        Unary::Cast(DType::I32),
    ] {
        outs.push(x.unary(op).unwrap());
    }
    let ax = x.unary(Unary::Abs).unwrap();
    outs.push(ax.unary(Unary::Sqrt).unwrap());
    outs.push(ax.unary(Unary::Log).unwrap());
    outs.push(ax.pow(y).unwrap());
    let ir = b.build(&outs);
    // TPU transcendentals (tanh, log, ...) are accurate to a few 1e-5
    check(&client, "pointwise", ir, 1e-4);

    // signum / indicator edge cases
    let b = IRBuilder::default();
    let x = b.add_input(6, DType::F32);
    let outs = [Unary::Sgn, Unary::IsPositive, Unary::IsZero, Unary::IsNonNegative, Unary::Round, Unary::Truncate]
        .map(|op| x.unary(op).unwrap());
    let ir = b.build(outs);
    let id = exec::ir_inputs(&ir).unwrap()[0];
    let inputs = BTreeMap::from([(id, TValue::F32(vec![0.0, -0.0, 2.5, -2.5, 1e-30, -7.0]))]);
    check_with(&client, "edge", &ir, &inputs, 0.0);
}

#[test]
fn shapes() {
    let Some(client) = client() else { return };

    let b = IRBuilder::default();
    let x = b.add_input(2 * 3 * 4, DType::F32);
    let outs = vec![
        x.broadcast([2, 12], 1, 5).unwrap(),
        x.broadcast([24], 0, 3).unwrap(),
        x.slice([2, 3, 4], 1, 1, 3).unwrap(),
        x.slice([6, 4], 1, 0, 2).unwrap(),
        x.pad([2, 3, 4], 1, 2, 1, DValue::F32(0.5)).unwrap(),
        x.reduce_sum([2, 3, 4], 1).unwrap(),
        x.reduce_max([2, 3, 4], 0).unwrap(),
        x.reduce_min([2, 3, 4], 2).unwrap(),
    ];
    let ir = b.build(&outs);
    check(&client, "shapes", ir, 1e-6);
}

/// Casts, constants and indexing ops on `f16` and `bf16`, the ones bullet supports for them.
#[test]
fn half_precision() {
    let Some(client) = client() else { return };

    let (batch, inner, divisor) = (6usize, 4usize, 2usize);
    for (dtype, fill) in
        [(DType::F16, DValue::F16(f16::from_f32(0.5))), (DType::Bf16, DValue::Bf16(bf16::from_f32(0.5)))]
    {
        let b = IRBuilder::default();
        let x = b.add_input(batch * inner, DType::F32);
        let h = b.add_input(batch * inner, dtype);
        let idx = b.add_input(batch, DType::I32);
        let sel = Select { dtype, batch: batch.into(), inner: inner.into(), divisor: divisor.into() };
        let pad = SelectPad { dtype, batch: batch.into(), inner: (inner * divisor).into(), divisor: divisor.into() };
        let outs = vec![
            x.unary(Unary::Cast(dtype)).unwrap(),
            h.unary(Unary::Cast(DType::F32)).unwrap(),
            b.scalar(fill, 5),
            h.broadcast([2, 12], 1, 5).unwrap(),
            h.slice([2, 3, 4], 1, 1, 3).unwrap(),
            h.pad([2, 3, 4], 1, 2, 1, fill).unwrap(),
            b.add_op([h, idx], sel).unwrap()[0],
            b.add_op([h, idx], pad).unwrap()[0],
        ];
        let ir = b.build(&outs);

        let mut rng = Rng(9);
        let ints = BTreeMap::from([(idx.node(), (0..batch).map(|_| rng.below(divisor) as i32).collect())]);
        let inputs = random_inputs(&ir, &mut rng, &ints);
        check_with(&client, &format!("{dtype:?}"), &ir, &inputs, 0.0);
    }
}

#[test]
fn select() {
    let Some(client) = client() else { return };

    let (batch, inner, divisor) = (7usize, 24usize, 4usize);
    let b = IRBuilder::default();
    let x = b.add_input(batch * inner, DType::F32);
    let g = b.add_input(batch * inner / divisor, DType::F32);
    let idx = b.add_input(batch, DType::I32);
    let sel = Select { dtype: DType::F32, batch: batch.into(), inner: inner.into(), divisor: divisor.into() };
    let pad = SelectPad { dtype: DType::F32, batch: batch.into(), inner: inner.into(), divisor: divisor.into() };
    let a = b.add_op([x, idx], sel).unwrap()[0];
    let c = b.add_op([g, idx], pad).unwrap()[0];
    let ir = b.build([a, c]);

    let mut rng = Rng(7);
    let ints = BTreeMap::from([(idx.node(), (0..batch).map(|_| rng.below(divisor) as i32).collect())]);
    let inputs = random_inputs(&ir, &mut rng, &ints);
    check_with(&client, "select", &ir, &inputs, 0.0);
}

#[test]
fn matmul() {
    let Some(client) = client() else { return };

    let (batch, m, n, k) = (2usize, 5usize, 7usize, 3usize);
    for lc in [false, true] {
        for rc in [false, true] {
            let b = IRBuilder::default();
            let l = b.add_input(batch * m * n, DType::F32);
            let r = b.add_input(batch * n * k, DType::F32);
            let lhs = MatrixLayout { rows: m.into(), cols: n.into(), col_mjr: lc };
            let rhs = MatrixLayout { rows: n.into(), cols: k.into(), col_mjr: rc };
            let op = Matmul::new(DType::F32, batch, lhs, rhs).unwrap();
            let o = b.add_op([l, r], op).unwrap()[0];
            let ir = b.build([o]);
            check(&client, &format!("matmul/{lc}/{rc}"), ir, 1e-5);
        }
    }
}

/// Sparse indices with garbage after the terminating -1, like bullet's reused host buffers.
fn sparse_rows(rng: &mut Rng, batch: usize, nnz: usize, cols: usize) -> Vec<i32> {
    let mut out = Vec::new();
    for _ in 0..batch {
        let active = rng.below(nnz + 1);
        for i in 0..nnz {
            if i < active {
                out.push(rng.below(cols) as i32);
            } else if i == active {
                out.push(if rng.below(2) == 0 { -1 } else { cols as i32 + 3 });
            } else {
                // garbage that must be ignored
                out.push(rng.below(cols) as i32);
            }
        }
    }
    out
}

#[test]
fn sparse() {
    let Some(client) = client() else { return };

    let (batch, rows, cols, stride, nnz) = (9usize, 6usize, 40usize, 16usize, 5usize);
    let b = IRBuilder::default();
    let w = b.add_input(stride * cols, DType::F32);
    let idx1 = b.add_input(batch * nnz, DType::I32);
    let idx2 = b.add_input(batch * nnz, DType::I32);
    let g1 = b.add_input(batch * rows, DType::F32);
    let g2 = b.add_input(batch * rows, DType::F32);

    let op1 = SparseMatmul::new(DType::F32, batch, rows, cols, stride, 0, nnz).unwrap();
    let op2 = SparseMatmul::new(DType::F32, batch, rows, cols, stride, 7, nnz).unwrap();
    let f1 = b.add_op([w, idx1], op1).unwrap()[0];
    let f2 = b.add_op([w, idx2], op2).unwrap()[0];
    let b1 = b.add_op([g1, idx1], SparseMatmulBwd(op1)).unwrap()[0];
    let mut multi = SparseMatmulBwdMulti::new(SparseMatmulBwd(op1));
    multi.push(SparseMatmulBwd(op2)).unwrap();
    let bm = b.add_op([g1, idx1, g2, idx2], multi).unwrap()[0];
    let ir = b.build([f1, f2, b1, bm]);

    let mut rng = Rng(99);
    let ints = BTreeMap::from([
        (idx1.node(), sparse_rows(&mut rng, batch, nnz, cols)),
        (idx2.node(), sparse_rows(&mut rng, batch, nnz, cols)),
    ]);
    let inputs = random_inputs(&ir, &mut rng, &ints);
    check_with(&client, "sparse", &ir, &inputs, 1e-5);
}
