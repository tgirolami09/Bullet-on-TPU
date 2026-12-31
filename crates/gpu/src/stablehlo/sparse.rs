//! Sparse matrix multiplication.
//!
//! How to best do this on a TPU depends on the indices, which are only known once there is a batch.
//! So in a [`Program`](super::Program) each is a single line, an operation of its own:
//!
//! ```text
//! %v3 = bullet.sparse_matmul %arg0 %arg1 {batch nnz cols rows stride offset}
//! %v9 = bullet.sparse_matmul_bwd %v8 %arg1 {...} %v7 %arg2 {...}
//! ```
//!
//! which is replaced with StableHLO by [`expand`], given a [`SparsePlan`] for how the indices are
//! encoded. Without one all features are treated as in the dense case, for small inputs.

use std::{collections::BTreeMap, fmt};

use bullet_compiler::tensor::operation::SparseMatmul;

use super::{
    Result,
    builder::{Cmp, ElemTy, FnBuilder, ReduceKind, Ty, Val},
    plan::{Blocks, SparsePlan},
};

const MATMUL: &str = "bullet.sparse_matmul";
const MATMUL_BWD: &str = "bullet.sparse_matmul_bwd";

/// Dimensions of a [`SparseMatmul`]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseOp {
    pub batch: usize,
    pub nnz: usize,
    pub cols: usize,
    pub rows: usize,
    pub stride: usize,
    pub offset: usize,
}

impl From<&SparseMatmul> for SparseOp {
    fn from(op: &SparseMatmul) -> Self {
        Self {
            batch: op.batch().get(),
            nnz: op.nnz().get(),
            cols: op.cols().get(),
            rows: op.rows().get(),
            stride: op.stride().get(),
            offset: op.offset(),
        }
    }
}

impl fmt::Display for SparseOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { batch, nnz, cols, rows, stride, offset } = self;
        write!(f, "{{{batch} {nnz} {cols} {rows} {stride} {offset}}}")
    }
}

/// An input in the encoding given by `plan`, see [`Encoded`](super::plan::Encoded)
pub struct PlannedInput<'a> {
    pub plan: &'a SparsePlan,
    pub hot: Val,
    pub cold_pos: Val,
    pub cold_id: Val,
}

/// Encoded inputs, by the name of the indices they replace
pub type Planned<'a> = BTreeMap<String, PlannedInput<'a>>;

pub fn emit_matmul(b: &mut FnBuilder, op: &SparseMatmul, weights: &Val, indices: &Val) -> Val {
    let op = SparseOp::from(op);
    b.custom(&format!("{MATMUL} {} {} {op}", weights.name, indices.name), Ty::new([op.batch * op.rows], ElemTy::F32))
}

pub fn emit_bwd(b: &mut FnBuilder, ops: &[SparseMatmul], args: &[Val]) -> Val {
    let ops = ops.iter().map(SparseOp::from).collect::<Vec<_>>();
    let mut code = MATMUL_BWD.to_string();
    for (op, pair) in ops.iter().zip(args.chunks_exact(2)) {
        code += &format!(" {} {} {op}", pair[0].name, pair[1].name);
    }
    b.custom(&code, Ty::new([ops[0].cols * ops[0].stride], ElemTy::F32))
}

/// A sparse operation parsed from a line of a program
pub struct SparseLine {
    result: String,
    backward: bool,
    /// The operand that isn't indices, the indices, and dimensions
    pub parts: Vec<(String, String, SparseOp)>,
}

impl SparseLine {
    /// `None` if the line is some other operation
    pub fn parse(line: &str) -> Result<Option<Self>> {
        let Some((result, code)) = line.split_once(" = ") else { return Ok(None) };
        let Some((name, args)) = code.split_once(' ').filter(|(name, _)| [MATMUL, MATMUL_BWD].contains(name)) else {
            return Ok(None);
        };

        let parse = |part: &str| -> Option<(String, String, SparseOp)> {
            let (names, dims) = part.split_once(" {")?;
            let (operand, indices) = names.trim().split_once(' ')?;
            let dims = dims.split(' ').map(|x| x.parse().ok()).collect::<Option<Vec<usize>>>()?;
            let [batch, nnz, cols, rows, stride, offset] = dims[..] else { return None };
            Some((operand.into(), indices.into(), SparseOp { batch, nnz, cols, rows, stride, offset }))
        };

        let parts = args.split_terminator('}').map(parse).collect::<Option<Vec<_>>>();
        let parts = parts.filter(|parts| !parts.is_empty()).ok_or_else(|| format!("Invalid operation: {line}"))?;
        Ok(Some(Self { result: result.trim().into(), backward: name == MATMUL_BWD, parts }))
    }
}

/// Write `line` as StableHLO
pub fn expand(b: &mut FnBuilder, line: &SparseLine, plans: &Planned<'_>) {
    let val = |name: &str, size: usize, elem: ElemTy| Val { name: name.into(), ty: Ty::new([size], elem) };
    let input = |b: &mut FnBuilder, name: &String, op: SparseOp| match plans.get(name) {
        Some(plan) => Input::Planned(plan),
        None => Input::Dense(dense(b, op, &val(name, op.batch * op.nnz, ElemTy::I32))),
    };

    let (operand, indices, op) = &line.parts[0];
    let out = if line.backward {
        // gradients for the same input whose rows are next to each other become one update
        let mut parts = line.parts.iter().collect::<Vec<_>>();
        parts.sort_by_key(|(_, indices, op)| (indices, op.offset));

        let mut dw = b.splat_f32(0.0, &[op.cols, op.stride]);
        for parts in parts.chunk_by(|x, y| x.1 == y.1) {
            let input = input(b, &parts[0].1, parts[0].2);
            for parts in parts.chunk_by(|x, y| x.2.offset + x.2.rows == y.2.offset) {
                let grads = |(name, _, op): &&(String, String, SparseOp)| {
                    b.reshape(&val(name, op.batch * op.rows, ElemTy::F32), &[op.batch, op.rows])
                };
                let grads = parts.iter().map(grads).collect::<Vec<_>>();
                let grads = b.concat(&grads.iter().collect::<Vec<_>>(), 1);
                dw = bwd(b, dw, &input, parts[0].2.offset, &grads);
            }
        }
        b.reshape(&dw, &[op.cols * op.stride])
    } else {
        let weights = val(operand, op.cols * op.stride, ElemTy::F32);
        let weights = b.reshape(&weights, &[op.cols, op.stride]);
        let input = input(b, indices, *op);
        let out = matmul(b, *op, &weights, &input);
        b.reshape(&out, &[op.batch * op.rows])
    };

    b.alias(&line.result, &out);
}

enum Input<'a> {
    Planned(&'a PlannedInput<'a>),
    /// `[batch, n]` counts of each feature, where `n` is the number of features rounded up
    Dense(Val),
}

/// Count the features of each position, which end at the first invalid index.
fn dense(b: &mut FnBuilder, op: SparseOp, indices: &Val) -> Val {
    let shape = [op.batch, op.nnz];
    let idx = b.reshape(indices, &shape);
    let zero = b.splat_i32(0, &shape);
    let limit = b.splat_i32(op.cols as i32, &shape);
    let lt0 = b.compare(&idx, &zero, Cmp::Lt);
    let ge = b.compare(&idx, &limit, Cmp::Ge);
    let invalid = b.op("stablehlo.or", &[&lt0, &ge], "", lt0.ty.clone());
    let pos = b.iota(&shape, 1, ElemTy::I32);
    let end = b.splat_i32(op.nnz as i32, &shape);
    let end = b.select(&invalid, &pos, &end);
    let end = b.reduce(&end, &[1], ReduceKind::Min);
    let end = b.broadcast_in_dim(&end, &shape, &[0]);
    let valid = b.compare(&pos, &end, Cmp::Lt);
    let n = op.cols.next_multiple_of(128);
    let none = b.splat_i32(n as i32, &shape);
    let idx = b.select(&valid, &idx, &none);
    onehot(b, &idx, n)
}

/// Dense `[positions, n]` bf16 counts of the hot indices `[positions, k]` (padding `n` is ignored).
///
/// Built as a batched outer product of one-hot "high" (index / 128) and "low" (index % 128)
/// digits, so the cost scales with `positions * k * (n / 128 + 128)` rather than `positions * k * n`.
fn onehot(b: &mut FnBuilder, hot: &Val, n: usize) -> Val {
    let (pos, k) = (hot.dims()[0], hot.dims()[1]);
    let h = n / 128;
    let c128 = b.splat_i32(128, &[pos, k]);
    let hi = b.div(hot, &c128);
    let lo = b.binary("stablehlo.remainder", hot, &c128);

    let digit = |b: &mut FnBuilder, x: &Val, size: usize| {
        let iota = b.iota(&[pos, k, size], 2, ElemTy::I32);
        let x = b.broadcast_in_dim(x, &[pos, k, size], &[0, 1]);
        let eq = b.compare(&iota, &x, Cmp::Eq);
        let one = b.splat_f32(1.0, &[pos, k, size]);
        let zero = b.splat_f32(0.0, &[pos, k, size]);
        let v = b.select(&eq, &one, &zero);
        b.convert(&v, ElemTy::BF16)
    };
    let a = digit(b, &hi, h);
    let c = digit(b, &lo, 128);
    let x = b.dot(&a, &c, 1, 1, ElemTy::F32);
    let x = b.reshape(&x, &[pos, n]);
    b.convert(&x, ElemTy::BF16)
}

/// 3 bf16 parts summing to `x`, which recover f32 exactly.
///
/// The first two parts truncate the mantissa with a bit mask, so every part is exactly
/// representable in bf16 and the split survives XLA's excess-precision simplifications (which
/// may drop an f32 -> bf16 -> f32 round trip and with it the low parts).
fn split_bf16(b: &mut FnBuilder, x: &Val) -> Vec<Val> {
    let mut out = Vec::new();
    let mut rest = x.clone();
    for _ in 0..2 {
        let bits = b.bitcast(&rest, ElemTy::I32);
        let mask = b.splat_i32(-65536, bits.dims());
        let hi = b.op("stablehlo.and", &[&bits, &mask], "", bits.ty.clone());
        let hi = b.bitcast(&hi, ElemTy::F32);
        out.push(b.convert(&hi, ElemTy::BF16));
        rest = b.sub(&rest, &hi);
    }
    out.push(b.convert(&rest, ElemTy::BF16));
    out
}

/// `lhs` (exact in bf16) times f32 `rhs`, accurate to f32.
fn exact_dot(b: &mut FnBuilder, lhs: &Val, rhs: &Val, lc: usize, rc: usize) -> Val {
    let mut acc: Option<Val> = None;
    for p in split_bf16(b, rhs) {
        let d = b.dot(lhs, &p, lc, rc, ElemTy::F32);
        acc = Some(match acc {
            Some(a) => b.add(&a, &d),
            None => d,
        });
    }
    acc.unwrap()
}

/// `x[start..start + rows]` as a batch of one matrix.
fn block(b: &mut FnBuilder, x: &Val, start: usize, rows: usize) -> Val {
    let cols = x.dims()[1];
    let x = b.slice(x, &[start, 0], &[start + rows, cols]);
    b.reshape(&x, &[1, rows, cols])
}

fn matmul(b: &mut FnBuilder, op: SparseOp, w: &Val, input: &Input<'_>) -> Val {
    let SparseOp { batch, cols, rows, offset, .. } = op;

    let p = match input {
        Input::Planned(p) => p,
        Input::Dense(x) => {
            let zero = b.splat_f32(0.0, &[]);
            let w = b.slice(w, &[0, offset], &[cols, offset + rows]);
            let w = b.pad(&w, &zero, &[0, 0], &[x.dims()[1] - cols, 0]);
            let (x, w) = (block(b, x, 0, batch), block(b, &w, 0, x.dims()[1]));
            let y = exact_dot(b, &x, &w, 2, 1);
            return b.reshape(&y, &[batch, rows]);
        }
    };

    if let Some(Blocks { size, caps }) = &p.plan.blocks {
        // each block's positions times its weights, then put back in the order of positions
        let x = onehot(b, &p.hot, *size);
        let w = b.slice(w, &[0, offset], &[cols, offset + rows]);
        let mut parts = Vec::new();
        let mut row = 0;
        for (g, &cap) in caps.iter().enumerate().filter(|x| *x.1 != 0) {
            let (x, w) = (block(b, &x, row, cap), block(b, &w, g * size, *size));
            let y = exact_dot(b, &x, &w, 2, 1);
            parts.push(b.reshape(&y, &[cap, rows]));
            row += cap;
        }
        let y = b.concat(&parts.iter().collect::<Vec<_>>(), 0);
        return b.gather_rows(&y, &p.cold_id, 0, rows);
    }

    // hot features: one-hot matrix times the hot rows of the weights
    let n = p.plan.hot_ids.len();
    let ids = b.const_i32(&p.plan.hot_ids);
    let hot = b.gather_rows(w, &ids, offset, rows);
    let x = onehot(b, &p.hot, n);
    let (x, hot) = (block(b, &x, 0, batch), block(b, &hot, 0, n));
    let y = exact_dot(b, &x, &hot, 2, 1);
    let y = b.reshape(&y, &[batch, rows]);

    // cold features: gather their rows and add them to their positions, which are in order
    let shape = [p.plan.cold_cap, rows];
    let cold = b.gather_rows(w, &p.cold_id, offset, rows);
    let limit = b.splat_i32(cols as i32, &shape[..1]);
    let valid = b.compare(&p.cold_id, &limit, Cmp::Lt);
    let valid = b.broadcast_in_dim(&valid, &shape, &[0]);
    let zero = b.splat_f32(0.0, &shape);
    let cold = b.select(&valid, &cold, &zero);
    b.scatter_add_rows(&y, &p.cold_pos, 0, &cold, true)
}

/// Add the gradients of weights `[cols, stride]` to `dw`, given those of the outputs `[batch, rows]`.
fn bwd(b: &mut FnBuilder, dw: Val, input: &Input<'_>, offset: usize, grads: &Val) -> Val {
    let (cols, stride) = (dw.dims()[0], dw.dims()[1]);
    let (batch, rows) = (grads.dims()[0], grads.dims()[1]);

    let all = match input {
        Input::Dense(x) => {
            let n = x.dims()[1];
            let (x, g) = (block(b, x, 0, batch), block(b, grads, 0, batch));
            let d = exact_dot(b, &x, &g, 1, 1);
            let d = b.reshape(&d, &[n, rows]);
            b.slice(&d, &[0, 0], &[cols, rows])
        }
        Input::Planned(PlannedInput { plan: SparsePlan { blocks: Some(blocks), .. }, hot, cold_pos, .. }) => {
            let Blocks { size, caps } = blocks;
            let x = onehot(b, hot, *size);
            let grads = b.gather_rows(grads, cold_pos, 0, rows);
            let mut parts = Vec::new();
            let mut row = 0;
            for &cap in caps {
                parts.push(if cap == 0 {
                    b.splat_f32(0.0, &[*size, rows])
                } else {
                    let (x, g) = (block(b, &x, row, cap), block(b, &grads, row, cap));
                    let d = exact_dot(b, &x, &g, 1, 1);
                    b.reshape(&d, &[*size, rows])
                });
                row += cap;
            }
            b.concat(&parts.iter().collect::<Vec<_>>(), 0)
        }
        Input::Planned(p) => {
            // hot features: one-hot transposed times the gradients
            let n = p.plan.hot_ids.len();
            let ids = b.const_i32(&p.plan.hot_ids);
            let x = onehot(b, &p.hot, n);
            let (x, g) = (block(b, &x, 0, batch), block(b, grads, 0, batch));
            let hot = exact_dot(b, &x, &g, 1, 1);
            let hot = b.reshape(&hot, &[n, rows]);
            let dw = b.scatter_add_rows(&dw, &ids, offset, &hot, false);

            // cold features: the gradients of their positions
            let cold = b.gather_rows(grads, &p.cold_pos, 0, rows);
            return b.scatter_add_rows(&dw, &p.cold_id, offset, &cold, false);
        }
    };

    let zero = b.splat_f32(0.0, &[]);
    let all = b.pad(&all, &zero, &[0, offset], &[0, stride - offset - rows]);
    b.add(&dw, &all)
}
