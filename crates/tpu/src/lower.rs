//! Lowering of bullet's tensor IR to StableHLO.
//!
//! Every tensor in the IR is a flat array, so each value is kept as a 1-dimensional StableHLO
//! tensor and reshaped as needed by individual operations (XLA turns these reshapes into no-ops).

use std::collections::BTreeMap;

use bullet_compiler::{
    ir::NodeId,
    tensor::{
        DType, DValue, TType, TValue, TensorIR,
        operation::{
            BroadcastAcrossDimension, CABinary, CABinaryOp, Constant, CopyOp, Input, Matmul, PadAcrossDimension, Power,
            ReduceAcrossDimension, Reduction, ScalarConstant, Select, SelectPad, SliceAcrossDimension, SparseMatmul,
            SparseMatmulBwd, SparseMatmulBwdMulti, Unary, UnaryOp,
        },
    },
};

use crate::hlo::{Cmp, ElemTy, FnBuilder, Precision, ReduceKind, Ty, Val};

pub type Result<T> = std::result::Result<T, String>;

pub fn elem(dtype: DType) -> ElemTy {
    match dtype {
        DType::F32 => ElemTy::F32,
        DType::F16 => ElemTy::F16,
        DType::Bf16 => ElemTy::BF16,
        DType::I32 => ElemTy::I32,
    }
}

pub fn flat_ty(ty: TType) -> Ty {
    Ty::new([ty.size().get()], elem(ty.dtype()))
}

/// A sparse input given in hot/cold form (see [`crate::plan`]) instead of bullet's raw indices.
#[derive(Clone, Debug)]
pub struct Planned {
    /// `[positions, k_hot]` hot indices (padded with `hot_ids.len()`).
    pub hot: Val,
    /// `[cold_cap]` positions of cold features (padded with `positions`).
    pub cold_pos: Val,
    /// `[cold_cap]` cold feature ids (padded with the vocabulary size).
    pub cold_id: Val,
    /// Feature id of each hot index.
    pub hot_ids: Vec<i32>,
    /// Block plan (block size, rows per block) instead of hot/cold: then `hot` holds the
    /// `[rows, nnz]` block-local indices of the positions grouped by block, `cold_pos` the
    /// position of each grouped row and `cold_id` the grouped row of each position.
    pub blocks: Option<(usize, Vec<usize>)>,
}

/// Planned inputs, keyed by the name of the placeholder value given for the raw input leaf.
pub type Plans = BTreeMap<String, Planned>;

/// Lower every operation of `ir` into `b`.
///
/// `inputs` must provide a value for every leaf node of `ir`. Returns the values of all nodes.
pub fn lower_ir(b: &mut FnBuilder, ir: &TensorIR, inputs: &BTreeMap<NodeId, Val>) -> Result<BTreeMap<NodeId, Val>> {
    lower_ir_planned(b, ir, inputs, &Plans::new())
}

/// [`lower_ir`] where some sparse inputs are given in hot/cold form.
///
/// The value given in `inputs` for such a leaf is a placeholder (never emitted) whose name keys
/// into `plans`; it may only be consumed by sparse matmuls.
pub fn lower_ir_planned(
    b: &mut FnBuilder,
    ir: &TensorIR,
    inputs: &BTreeMap<NodeId, Val>,
    plans: &Plans,
) -> Result<BTreeMap<NodeId, Val>> {
    let mut vals: BTreeMap<NodeId, Val> = BTreeMap::new();

    for op in ir.ordered_operations().map_err(|e| format!("{e:?}"))? {
        let data = op.data();

        if data.downcast::<Input>().is_some() {
            let id = op.outputs()[0];
            let v = inputs.get(&id).ok_or_else(|| format!("No value given for input node {id:?}"))?;
            let ty = flat_ty(ir.get_node(id).map_err(|e| format!("{e:?}"))?.ty());
            if v.ty != ty {
                return Err(format!("Input {id:?} has type {} but expected {ty}", v.ty));
            }
            vals.insert(id, v.clone());
            continue;
        }

        let args = op.inputs().iter().map(|i| vals[i].clone()).collect::<Vec<_>>();
        let sparse = data.downcast::<SparseMatmul>().is_some()
            || data.downcast::<SparseMatmulBwd>().is_some()
            || data.downcast::<SparseMatmulBwdMulti>().is_some();
        if !sparse && args.iter().any(|a| plans.contains_key(&a.name)) {
            return Err(format!("Planned sparse input consumed by {}", data.opname()));
        }
        let outs = lower_op_planned(b, data, &args, plans)?;

        if outs.len() != op.outputs().len() {
            return Err(format!("{} produced {} outputs, expected {}", data.opname(), outs.len(), op.outputs().len()));
        }

        for (&id, v) in op.outputs().iter().zip(outs) {
            let ty = flat_ty(ir.get_node(id).map_err(|e| format!("{e:?}"))?.ty());
            if v.ty != ty {
                return Err(format!("{} produced {} but expected {ty}", data.opname(), v.ty));
            }
            vals.insert(id, v);
        }
    }

    Ok(vals)
}

fn sz(x: impl Into<bullet_compiler::tensor::Size>) -> usize {
    x.into().get()
}

fn lower_op_planned(
    b: &mut FnBuilder,
    data: &bullet_compiler::tensor::TensorOp,
    args: &[Val],
    plans: &Plans,
) -> Result<Vec<Val>> {
    let out = if let Some(op) = data.downcast::<CABinaryOp>() {
        let name = match op.op() {
            CABinary::Add => "stablehlo.add",
            CABinary::Mul => "stablehlo.multiply",
            CABinary::Min => "stablehlo.minimum",
            CABinary::Max => "stablehlo.maximum",
        };
        b.binary(name, &args[0], &args[1])
    } else if let Some(op) = data.downcast::<UnaryOp>() {
        unary(b, op.op(), &args[0])
    } else if data.downcast::<Power>().is_some() {
        b.pow(&args[0], &args[1])
    } else if let Some(op) = data.downcast::<ScalarConstant>() {
        splat(b, op.0, &[op.1.get()])
    } else if let Some(op) = data.downcast::<Constant>() {
        match &op.0 {
            TValue::F32(xs) => b.const_f32(xs),
            TValue::I32(xs) => b.const_i32(xs),
            // half precision values are exact in f32
            TValue::F16(xs) => {
                let v = b.const_f32(&xs.iter().map(|x| x.to_f32()).collect::<Vec<_>>());
                b.convert(&v, ElemTy::F16)
            }
            TValue::Bf16(xs) => {
                let v = b.const_f32(&xs.iter().map(|x| x.to_f32()).collect::<Vec<_>>());
                b.convert(&v, ElemTy::BF16)
            }
        }
    } else if data.downcast::<CopyOp>().is_some() {
        args[0].clone()
    } else if let Some(op) = data.downcast::<BroadcastAcrossDimension>() {
        let (o, i, r) = (sz(op.outer()), sz(op.inner()), sz(op.repeats()));
        let x = b.reshape(&args[0], &[o, i]);
        let y = b.broadcast_in_dim(&x, &[o, r, i], &[0, 2]);
        b.reshape(&y, &[o * r * i])
    } else if let Some(op) = data.downcast::<SliceAcrossDimension>() {
        let (o, d, i) = (sz(op.outer()), sz(op.dimen()), sz(op.inner()));
        let x = b.reshape(&args[0], &[o, d, i]);
        let y = b.slice(&x, &[0, op.start(), 0], &[o, op.end(), i]);
        b.reshape(&y, &[o * (op.end() - op.start()) * i])
    } else if let Some(op) = data.downcast::<PadAcrossDimension>() {
        let (o, d, i) = (sz(op.outer()), sz(op.dimen()), sz(op.inner()));
        let x = b.reshape(&args[0], &[o, d, i]);
        let v = splat(b, op.value(), &[]);
        let y = b.pad(&x, &v, &[0, op.before(), 0], &[0, op.after(), 0]);
        b.reshape(&y, &[o * (op.before() + d + op.after()) * i])
    } else if let Some(op) = data.downcast::<ReduceAcrossDimension>() {
        let (o, d, i) = (sz(op.outer()), sz(op.dimen()), sz(op.inner()));
        let kind = match op.reduction() {
            Reduction::Sum => ReduceKind::Add,
            Reduction::Max => ReduceKind::Max,
            Reduction::Min => ReduceKind::Min,
        };
        let x = b.reshape(&args[0], &[o, d, i]);
        let y = b.reduce(&x, &[1], kind);
        b.reshape(&y, &[o * i])
    } else if let Some(op) = data.downcast::<Select>() {
        select(b, sz(op.batch), sz(op.inner), sz(op.divisor), &args[0], &args[1])
    } else if let Some(op) = data.downcast::<SelectPad>() {
        select_pad(b, sz(op.batch), sz(op.inner), sz(op.divisor), &args[0], &args[1])
    } else if let Some(op) = data.downcast::<Matmul>() {
        matmul(b, op, &args[0], &args[1])
    } else if let Some(op) = data.downcast::<SparseMatmul>() {
        match plans.get(&args[1].name) {
            Some(p) => planned_matmul(b, op, &args[0], p),
            None => sparse_matmul(b, op, &args[0], &args[1]),
        }
    } else if let Some(op) = data.downcast::<SparseMatmulBwd>() {
        sparse_matmul_bwd(b, &[op.0], args, plans)
    } else if let Some(op) = data.downcast::<SparseMatmulBwdMulti>() {
        let ops = op.inner().iter().map(|x| x.0).collect::<Vec<_>>();
        sparse_matmul_bwd(b, &ops, args, plans)
    } else {
        return Err(format!("Unsupported operation for TPU lowering: {}", data.opname()));
    };

    Ok(vec![out])
}

/// Constant of the given shape with every element equal to `value`.
fn splat(b: &mut FnBuilder, value: DValue, dims: &[usize]) -> Val {
    match value {
        DValue::F32(x) => b.splat_f32(x, dims),
        DValue::I32(x) => b.splat_i32(x, dims),
        // half precision values are exact in f32
        DValue::F16(x) => {
            let v = b.splat_f32(x.to_f32(), dims);
            b.convert(&v, ElemTy::F16)
        }
        DValue::Bf16(x) => {
            let v = b.splat_f32(x.to_f32(), dims);
            b.convert(&v, ElemTy::BF16)
        }
    }
}

fn unary(b: &mut FnBuilder, op: Unary, x: &Val) -> Val {
    let is_f32 = x.elem() == ElemTy::F32;
    let indicator = |b: &mut FnBuilder, dir: Cmp| {
        let zero = b.splat_like(0.0, x);
        let one = b.splat_like(1.0, x);
        let p = b.compare(x, &zero, dir);
        b.select(&p, &one, &zero)
    };

    match op {
        Unary::Identity => x.clone(),
        Unary::Sin => b.unary("stablehlo.sine", x),
        Unary::Cos => b.unary("stablehlo.cosine", x),
        Unary::Tan => {
            let s = b.unary("stablehlo.sine", x);
            let c = b.unary("stablehlo.cosine", x);
            b.div(&s, &c)
        }
        Unary::Sinh | Unary::Cosh => {
            let e = b.unary("stablehlo.exponential", x);
            let n = b.unary("stablehlo.negate", x);
            let en = b.unary("stablehlo.exponential", &n);
            let half = b.splat_like(0.5, x);
            let t = if op == Unary::Sinh { b.sub(&e, &en) } else { b.add(&e, &en) };
            b.mul(&half, &t)
        }
        Unary::Tanh => b.unary("stablehlo.tanh", x),
        Unary::Exp => b.unary("stablehlo.exponential", x),
        Unary::Log => b.unary("stablehlo.log", x),
        Unary::Sqrt => b.unary("stablehlo.sqrt", x),
        Unary::Reciprocal => {
            let one = b.splat_like(1.0, x);
            b.div(&one, x)
        }
        Unary::Abs => b.unary("stablehlo.abs", x),
        Unary::Sgn if is_f32 => {
            // Rust's `f32::signum`: +-1 by sign bit (so +-0 -> +-1), NaN -> NaN
            let bits = b.bitcast(x, ElemTy::I32);
            let zero = b.splat_i32(0, bits.dims());
            let neg = b.compare(&bits, &zero, Cmp::Lt);
            let one = b.splat_like(1.0, x);
            let mone = b.splat_like(-1.0, x);
            let s = b.select(&neg, &mone, &one);
            let nan = b.compare(x, x, Cmp::Ne);
            b.select(&nan, x, &s)
        }
        Unary::Sgn => b.unary("stablehlo.sign", x),
        Unary::Cast(dtype) => b.convert(x, elem(dtype)),
        Unary::IsPositive => indicator(b, Cmp::Gt),
        Unary::IsNonNegative => indicator(b, Cmp::Ge),
        Unary::IsZero => indicator(b, Cmp::Eq),
        Unary::Round => b.unary("stablehlo.round_nearest_afz", x),
        Unary::Truncate => {
            let zero = b.splat_like(0.0, x);
            let neg = b.compare(x, &zero, Cmp::Lt);
            let c = b.unary("stablehlo.ceil", x);
            let f = b.unary("stablehlo.floor", x);
            b.select(&neg, &c, &f)
        }
    }
}

/// One-hot predicate `[batch, divisor]` of `indices[batch] == column`.
fn bucket_mask(b: &mut FnBuilder, batch: usize, divisor: usize, indices: &Val) -> Val {
    let iota = b.iota(&[batch, divisor], 1, ElemTy::I32);
    let idx = b.broadcast_in_dim(indices, &[batch, divisor], &[0]);
    b.compare(&iota, &idx, Cmp::Eq)
}

fn select(b: &mut FnBuilder, batch: usize, inner: usize, divisor: usize, x: &Val, indices: &Val) -> Val {
    let sub = inner / divisor;
    let x = b.reshape(x, &[batch, divisor, sub]);
    let mask = bucket_mask(b, batch, divisor, indices);
    let mask = b.broadcast_in_dim(&mask, &[batch, divisor, sub], &[0, 1]);
    let zero = b.splat_like(0.0, &x);
    let masked = b.select(&mask, &x, &zero);
    let y = b.reduce(&masked, &[1], ReduceKind::Add);
    b.reshape(&y, &[batch * sub])
}

fn select_pad(b: &mut FnBuilder, batch: usize, inner: usize, divisor: usize, x: &Val, indices: &Val) -> Val {
    let sub = inner / divisor;
    let x = b.reshape(x, &[batch, sub]);
    let x = b.broadcast_in_dim(&x, &[batch, divisor, sub], &[0, 2]);
    let mask = bucket_mask(b, batch, divisor, indices);
    let mask = b.broadcast_in_dim(&mask, &[batch, divisor, sub], &[0, 1]);
    let zero = b.splat_like(0.0, &x);
    let y = b.select(&mask, &x, &zero);
    b.reshape(&y, &[batch * inner])
}

fn matmul(b: &mut FnBuilder, op: &Matmul, lhs: &Val, rhs: &Val) -> Val {
    let Matmul { batch, lhs: l, rhs: r, .. } = *op;
    let (batch, m, n, k) = (sz(batch), sz(l.rows), sz(l.cols), sz(r.cols));

    // column-major matrices are row-major matrices of the transposed shape
    let (lv, lc) = if l.col_mjr { (b.reshape(lhs, &[batch, n, m]), 1) } else { (b.reshape(lhs, &[batch, m, n]), 2) };
    let (rv, rc) = if r.col_mjr { (b.reshape(rhs, &[batch, k, n]), 2) } else { (b.reshape(rhs, &[batch, n, k]), 1) };

    // output is column-major, i.e. a row-major [batch, k, m] array
    let out = b.batched_dot(&rv, &lv, rc, lc);
    b.reshape(&out, &[batch * k * m])
}

/// Prepares sparse indices `[batch, nnz]` for slot-by-slot processing.
///
/// Matches bullet's semantics: an entry is active only if it and every entry before it in its
/// row is in `0..cols` (the first invalid entry terminates the row). Inactive entries are set to
/// `cols` (out of range). Returns the prepared `[batch, nnz]` indices and the number of slots
/// that need processing (the longest active row in the batch) as a scalar.
fn sparse_indices(b: &mut FnBuilder, batch: usize, nnz: usize, cols: usize, indices: &Val) -> (Val, Val) {
    let idx = b.reshape(indices, &[batch, nnz]);
    let zero = b.splat_i32(0, &[batch, nnz]);
    let limit = b.splat_i32(cols as i32, &[batch, nnz]);
    let lt0 = b.compare(&idx, &zero, Cmp::Lt);
    let ge = b.compare(&idx, &limit, Cmp::Ge);
    let invalid = b.op("stablehlo.or", &[&lt0, &ge], "", lt0.ty.clone());
    let pos = b.iota(&[batch, nnz], 1, ElemTy::I32);
    let n = b.splat_i32(nnz as i32, &[batch, nnz]);
    let first = b.select(&invalid, &pos, &n);
    let first = b.reduce(&first, &[1], ReduceKind::Min);
    let maxlen = b.reduce(&first, &[0], ReduceKind::Max);
    let first = b.broadcast_in_dim(&first, &[batch, nnz], &[0]);
    let valid = b.compare(&pos, &first, Cmp::Lt);
    let prepared = b.select(&valid, &idx, &limit);
    (prepared, maxlen)
}

fn scalar_i32(b: &mut FnBuilder, x: i32) -> Val {
    b.splat_i32(x, &[])
}

fn sparse_matmul(b: &mut FnBuilder, op: &SparseMatmul, w: &Val, indices: &Val) -> Val {
    let (batch, nnz, cols, rows, stride, off) =
        (sz(op.batch()), sz(op.nnz()), sz(op.cols()), sz(op.rows()), sz(op.stride()), op.offset());
    let w = b.reshape(w, &[cols, stride]);
    let (idx, maxlen) = sparse_indices(b, batch, nnz, cols, indices);
    let k0 = scalar_i32(b, 0);
    let acc0 = b.splat_f32(0.0, &[batch, rows]);

    let out = b.while_loop(
        &[&k0, &acc0, &w, &idx, &maxlen],
        |b, s| b.compare(&s[0], &s[4], Cmp::Lt),
        |b, s| {
            let (k, acc, w, idx, maxlen) = (&s[0], &s[1], &s[2], &s[3], &s[4]);
            let col = b.column(idx, k);
            let g = b.gather_row_slices(w, &col, off, rows);
            let limit = b.splat_i32(cols as i32, &[batch]);
            let valid = b.compare(&col, &limit, Cmp::Lt);
            let valid = b.broadcast_in_dim(&valid, &[batch, rows], &[0]);
            let zero = b.splat_f32(0.0, &[batch, rows]);
            let g = b.select(&valid, &g, &zero);
            let acc = b.add(acc, &g);
            let one = scalar_i32(b, 1);
            let k = b.add(k, &one);
            vec![k, acc, w.clone(), idx.clone(), maxlen.clone()]
        },
    );

    b.reshape(&out[1], &[batch * rows])
}

fn sparse_matmul_bwd(b: &mut FnBuilder, ops: &[SparseMatmul], args: &[Val], plans: &Plans) -> Val {
    let (cols, stride) = (sz(ops[0].cols()), sz(ops[0].stride()));

    let (planned, raw): (Vec<usize>, Vec<usize>) =
        (0..ops.len()).partition(|&i| plans.contains_key(&args[2 * i + 1].name));
    if !planned.is_empty() {
        let pops = planned.iter().map(|&i| ops[i]).collect::<Vec<_>>();
        let pargs = planned.iter().flat_map(|&i| [args[2 * i].clone(), args[2 * i + 1].clone()]).collect::<Vec<_>>();
        let mut dw = planned_bwd(b, &pops, &pargs, plans);
        if !raw.is_empty() {
            let rops = raw.iter().map(|&i| ops[i]).collect::<Vec<_>>();
            let rargs = raw.iter().flat_map(|&i| [args[2 * i].clone(), args[2 * i + 1].clone()]).collect::<Vec<_>>();
            let rest = sparse_matmul_bwd(b, &rops, &rargs, plans);
            dw = b.add(&dw, &rest);
        }
        return dw;
    }

    // group gradients sharing the same indices; if their row ranges tile the full stride they
    // become a single full-width update
    #[allow(clippy::type_complexity)]
    let mut groups: Vec<(String, Vec<(usize, usize, Val)>, Val)> = Vec::new();
    for (op, pair) in ops.iter().zip(args.chunks_exact(2)) {
        let entry = (op.offset(), sz(op.rows()), pair[0].clone());
        match groups.iter_mut().find(|g| g.0 == pair[1].name) {
            Some(g) => g.1.push(entry),
            None => groups.push((pair[1].name.clone(), vec![entry], pair[1].clone())),
        }
    }

    let batch = sz(ops[0].batch());
    let nnz = sz(ops[0].nnz());
    let mut updates: Vec<(usize, Val, Val)> = Vec::new(); // (offset, grad [batch, width], idx)
    let mut maxlen: Option<Val> = None;
    for (_, mut parts, raw_idx) in groups {
        parts.sort_by_key(|p| p.0);
        let (idx, len) = sparse_indices(b, batch, nnz, cols, &raw_idx);
        maxlen = Some(match maxlen {
            Some(m) => b.max(&m, &len),
            None => len,
        });

        let tiles = parts.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0);
        if tiles && parts.len() > 1 {
            let grads = parts.iter().map(|p| b.reshape(&p.2, &[batch, p.1])).collect::<Vec<_>>();
            let refs = grads.iter().collect::<Vec<_>>();
            let g = b.concat(&refs, 1);
            updates.push((parts[0].0, g, idx));
        } else {
            for (off, rows, grad) in parts {
                let g = b.reshape(&grad, &[batch, rows]);
                updates.push((off, g, idx.clone()));
            }
        }
    }

    let k0 = scalar_i32(b, 0);
    let dw0 = b.splat_f32(0.0, &[cols, stride]);
    let maxlen = maxlen.unwrap();
    let mut init = vec![k0, dw0, maxlen];
    for (_, g, idx) in &updates {
        init.push(g.clone());
        init.push(idx.clone());
    }
    let refs = init.iter().collect::<Vec<_>>();
    let offsets = updates.iter().map(|u| u.0).collect::<Vec<_>>();

    let out = b.while_loop(
        &refs,
        |b, s| b.compare(&s[0], &s[2], Cmp::Lt),
        |b, s| {
            let (k, mut dw) = (s[0].clone(), s[1].clone());
            for (i, &off) in offsets.iter().enumerate() {
                let (g, idx) = (&s[3 + 2 * i], &s[4 + 2 * i]);
                let col = b.column(idx, &k);
                dw = b.scatter_add_row_slices(&dw, &col, off, g);
            }
            let one = scalar_i32(b, 1);
            let k = b.add(&k, &one);
            let mut next = vec![k, dw];
            next.extend(s[2..].iter().cloned());
            next
        },
    );

    b.reshape(&out[1], &[cols * stride])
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
    let x = b.batched_dot_as(&a, &c, 1, 1, ElemTy::F32, Precision::Default);
    let x = b.reshape(&x, &[pos, n]);
    b.convert(&x, ElemTy::BF16)
}

/// bf16 parts summing to `x` (3 parts recover f32 exactly, 1 part is plain bf16 rounding).
///
/// All but the last part truncate the mantissa with a bit mask, so every part is exactly
/// representable in bf16 and the split survives XLA's excess-precision simplifications (which
/// may drop an f32 -> bf16 -> f32 round trip and with it the low parts).
fn split_bf16(b: &mut FnBuilder, x: &Val, parts: usize) -> Vec<Val> {
    let mut out = Vec::new();
    let mut rest = x.clone();
    for _ in 1..parts {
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

/// `lhs` (exact in bf16) times f32 `rhs`, accurate to f32 unless single-pass bf16 is requested.
fn exact_dot(b: &mut FnBuilder, lhs: &Val, rhs: &Val, lc: usize, rc: usize) -> Val {
    let parts = if b.precision == Precision::Default { 1 } else { 3 };
    let mut acc: Option<Val> = None;
    for p in split_bf16(b, rhs, parts) {
        let d = b.batched_dot_as(lhs, &p, lc, rc, ElemTy::F32, Precision::Default);
        acc = Some(match acc {
            Some(a) => b.add(&a, &d),
            None => d,
        });
    }
    acc.unwrap()
}

/// Forward of a block plan: each block's positions times that block's rows of the weights,
/// then the results put back in position order.
fn blocked_matmul(b: &mut FnBuilder, op: &SparseMatmul, w: &Val, p: &Planned, size: usize, caps: &[usize]) -> Val {
    let (batch, cols, rows, stride, off) = (sz(op.batch()), sz(op.cols()), sz(op.rows()), sz(op.stride()), op.offset());
    let w = b.reshape(w, &[cols, stride]);
    let x = onehot(b, &p.hot, size);

    let mut parts = Vec::new();
    let mut row = 0;
    for (g, &c) in caps.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let xg = b.slice(&x, &[row, 0], &[row + c, size]);
        let xg = b.reshape(&xg, &[1, c, size]);
        row += c;
        let wg = b.slice(&w, &[g * size, off], &[(g + 1) * size, off + rows]);
        let wg = b.reshape(&wg, &[1, size, rows]);
        let y = exact_dot(b, &xg, &wg, 2, 1);
        parts.push(b.reshape(&y, &[c, rows]));
    }
    let refs = parts.iter().collect::<Vec<_>>();
    let sorted = b.concat(&refs, 0);

    let inv = b.reshape(&p.cold_id, &[1, batch]);
    let y = b.gather_rows(&sorted, &inv);
    b.reshape(&y, &[batch * rows])
}

/// Weight gradient of a block plan for the gradients `updates` (column offset, `[batch, width]`):
/// each block's rows are the transposed one-hot of its positions times their gradients.
fn blocked_bwd(
    b: &mut FnBuilder,
    mut dw: Val,
    p: &Planned,
    size: usize,
    caps: &[usize],
    updates: Vec<(usize, Val)>,
) -> Val {
    let (cols, stride) = (dw.dims()[0], dw.dims()[1]);
    let x = onehot(b, &p.hot, size);
    let rows_total = caps.iter().sum::<usize>();
    let perm = b.reshape(&p.cold_pos, &[1, rows_total]);

    for (off, g) in updates {
        let width = g.dims()[1];
        let gs = b.gather_rows(&g, &perm);
        let gs = b.reshape(&gs, &[rows_total, width]);

        let mut blocks = Vec::new();
        let mut row = 0;
        for &c in caps {
            if c == 0 {
                blocks.push(b.splat_f32(0.0, &[size, width]));
                continue;
            }
            let xg = b.slice(&x, &[row, 0], &[row + c, size]);
            let xg = b.reshape(&xg, &[1, c, size]);
            let gg = b.slice(&gs, &[row, 0], &[row + c, width]);
            let gg = b.reshape(&gg, &[1, c, width]);
            row += c;
            let d = exact_dot(b, &xg, &gg, 1, 1);
            blocks.push(b.reshape(&d, &[size, width]));
        }
        let refs = blocks.iter().collect::<Vec<_>>();
        let full = b.concat(&refs, 0);
        assert_eq!(full.dims()[0], cols);
        let zero = b.splat_f32(0.0, &[]);
        let full = b.pad(&full, &zero, &[0, off], &[0, stride - off - width]);
        dw = b.add(&dw, &full);
    }
    dw
}

fn planned_matmul(b: &mut FnBuilder, op: &SparseMatmul, w: &Val, p: &Planned) -> Val {
    if let Some((size, caps)) = &p.blocks {
        return blocked_matmul(b, op, w, p, *size, caps);
    }
    let (batch, cols, rows, stride, off) = (sz(op.batch()), sz(op.cols()), sz(op.rows()), sz(op.stride()), op.offset());
    let n = p.hot_ids.len();
    let w = b.reshape(w, &[cols, stride]);

    // hot features: one-hot matrix times the hot rows of the weights
    let ids = b.const_i32(&p.hot_ids);
    let whot = b.gather_row_slices(&w, &ids, off, rows);
    let x = onehot(b, &p.hot, n);
    let x = b.reshape(&x, &[1, batch, n]);
    let whot = b.reshape(&whot, &[1, n, rows]);
    let y = exact_dot(b, &x, &whot, 2, 1);
    let y = b.reshape(&y, &[batch, rows]);

    // cold features: gather their rows and add them to their positions
    let c = p.cold_id.dims()[0];
    let g = b.gather_row_slices(&w, &p.cold_id, off, rows);
    let limit = b.splat_i32(cols as i32, &[c]);
    let valid = b.compare(&p.cold_id, &limit, Cmp::Lt);
    let valid = b.broadcast_in_dim(&valid, &[c, rows], &[0]);
    let zero = b.splat_f32(0.0, &[c, rows]);
    let g = b.select(&valid, &g, &zero);
    // cold entries are listed in position order (padding last), see `SparsePlan::try_encode`
    let y = b.scatter_add_row_slices_sorted(&y, &p.cold_pos, 0, &g);

    b.reshape(&y, &[batch * rows])
}

fn planned_bwd(b: &mut FnBuilder, ops: &[SparseMatmul], args: &[Val], plans: &Plans) -> Val {
    let (cols, stride, batch) = (sz(ops[0].cols()), sz(ops[0].stride()), sz(ops[0].batch()));

    // group by input; gradients whose row ranges tile the stride become one update
    #[allow(clippy::type_complexity)]
    let mut groups: Vec<(String, Vec<(usize, usize, Val)>)> = Vec::new();
    for (op, pair) in ops.iter().zip(args.chunks_exact(2)) {
        let entry = (op.offset(), sz(op.rows()), pair[0].clone());
        match groups.iter_mut().find(|g| g.0 == pair[1].name) {
            Some(g) => g.1.push(entry),
            None => groups.push((pair[1].name.clone(), vec![entry])),
        }
    }

    let mut dw = b.splat_f32(0.0, &[cols, stride]);
    for (name, mut parts) in groups {
        let p = &plans[&name];
        let n = p.hot_ids.len();
        parts.sort_by_key(|x| x.0);

        let mut updates = Vec::new();
        if parts.len() > 1 && parts.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0) {
            let grads = parts.iter().map(|x| b.reshape(&x.2, &[batch, x.1])).collect::<Vec<_>>();
            let refs = grads.iter().collect::<Vec<_>>();
            updates.push((parts[0].0, b.concat(&refs, 1)));
        } else {
            for (off, rows, g) in parts {
                updates.push((off, b.reshape(&g, &[batch, rows])));
            }
        }

        if let Some((size, caps)) = &p.blocks {
            dw = blocked_bwd(b, dw, p, *size, caps, updates);
            continue;
        }

        let x = onehot(b, &p.hot, n);
        let x = b.reshape(&x, &[1, batch, n]);
        let ids = b.const_i32(&p.hot_ids);

        for (off, g) in updates {
            let width = g.dims()[1];

            // hot rows: one-hot transposed times the gradient, then added at their feature rows
            let g3 = b.reshape(&g, &[1, batch, width]);
            let dhot = exact_dot(b, &x, &g3, 1, 1);
            let dhot = b.reshape(&dhot, &[n, width]);
            dw = b.scatter_add_row_slices(&dw, &ids, off, &dhot);

            // cold rows: gradient rows of their positions, added at their feature rows (padding
            // has an out-of-range feature id and is skipped)
            let gc = b.gather_row_slices(&g, &p.cold_pos, 0, width);
            dw = b.scatter_add_row_slices(&dw, &p.cold_id, off, &gc);
        }
    }

    b.reshape(&dw, &[cols * stride])
}
