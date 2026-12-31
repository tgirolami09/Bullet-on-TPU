//! Lowering of bullet's tensor IR to StableHLO.
//!
//! Every tensor in the IR is a flat array, so each value is kept as a 1-dimensional StableHLO
//! tensor and reshaped as needed by individual operations (XLA turns these reshapes into no-ops).

use std::collections::BTreeMap;

use bullet_compiler::{
    ir::NodeId,
    tensor::{
        DType, DValue, TType, TValue, TensorIR, TensorOp,
        operation::{
            BroadcastAcrossDimension, CABinary, CABinaryOp, Constant, CopyOp, Matmul, PadAcrossDimension, Power,
            ReduceAcrossDimension, Reduction, ScalarConstant, Select, SelectPad, SliceAcrossDimension, SparseMatmul,
            SparseMatmulBwd, SparseMatmulBwdMulti, Unary, UnaryOp,
        },
    },
};

use super::{
    Program, ProgramArg, Result,
    builder::{Cmp, ElemTy, FnBuilder, ReduceKind, Ty, Val, arg},
    sparse,
};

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

/// Lower `ir`, the work of one of `replicas` devices, to a program whose arguments are the inputs
/// of `ir` followed by its outputs (each in the order of [`TensorIR::ordered_operations`]).
///
/// Each device has its own part of the inputs in `batch_inputs`, and copies of all others. Values
/// computed from the former are different on each device, and outputs are the sum of them. If
/// further values are computed from outputs alone (e.g. the norms of gradients), then those need to
/// use the sum. So we keep track of two versions of each value: `local`, and `global` for those
/// that can be computed without anything that differs between devices.
pub fn lower_ir(ir: &TensorIR, batch_inputs: &[NodeId], replicas: usize) -> Result<Program> {
    let mut b = FnBuilder::new();
    let mut args = Vec::new();
    let mut local: BTreeMap<NodeId, Val> = BTreeMap::new();
    let mut global: BTreeMap<NodeId, Val> = BTreeMap::new();

    let ops = ir.ordered_operations().map_err(|e| format!("{e:?}"))?;
    let node_ty = |id| ir.get_node(id).map(|node| flat_ty(node.ty())).map_err(|e| format!("{e:?}"));

    for op in ops.iter().filter(|op| op.data().is_input()) {
        let id = op.outputs()[0];
        let batch = batch_inputs.contains(&id);
        let val = arg(args.len(), node_ty(id)?);
        args.push(ProgramArg { ty: val.ty.clone(), read: true, written: false, batch });

        if !batch || replicas == 1 {
            global.insert(id, val.clone());
        }
        local.insert(id, val);
    }

    let mut results = Vec::new();
    for op in ops.iter().filter(|op| !op.data().is_input()) {
        let mut lower = |vals: &BTreeMap<NodeId, Val>| -> Result<Option<Vec<Val>>> {
            let Some(args) = op.inputs().iter().map(|i| vals.get(i).cloned()).collect::<Option<Vec<_>>>() else {
                return Ok(None);
            };

            lower_op(&mut b, op.data(), &args).map(|val| Some(vec![val]))
        };

        let globals = lower(&global)?;
        let same = globals.is_some() && op.inputs().iter().all(|i| local[i].name == global[i].name);
        let locals = if same { globals.clone() } else { lower(&local)? }.unwrap();

        for (i, &id) in op.outputs().iter().enumerate() {
            let ty = node_ty(id)?;
            if locals[i].ty != ty {
                return Err(format!("{} produced {} but expected {ty}", op.data().opname(), locals[i].ty));
            }

            if let Some(globals) = &globals {
                global.insert(id, globals[i].clone());
            } else if ir.is_output(id) {
                global.insert(id, b.all_reduce_sum(&locals[i], replicas));
            }
            local.insert(id, locals[i].clone());

            if ir.is_output(id) {
                args.push(ProgramArg { ty, read: false, written: true, batch: false });
                results.push(global[&id].name.clone());
            }
        }
    }

    Ok(Program { args, body: b.finish(), results })
}

fn sz(x: impl Into<bullet_compiler::tensor::Size>) -> usize {
    x.into().get()
}

fn lower_op(b: &mut FnBuilder, data: &TensorOp, args: &[Val]) -> Result<Val> {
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
        sparse::emit_matmul(b, op, &args[0], &args[1])
    } else if let Some(op) = data.downcast::<SparseMatmulBwd>() {
        sparse::emit_bwd(b, &[op.0], args)
    } else if let Some(op) = data.downcast::<SparseMatmulBwdMulti>() {
        sparse::emit_bwd(b, &op.inner().iter().map(|x| x.0).collect::<Vec<_>>(), args)
    } else {
        return Err(format!("Unsupported operation for StableHLO: {}", data.opname()));
    };

    Ok(out)
}

/// Constant of the given shape with every element equal to `value`.
pub(crate) fn splat(b: &mut FnBuilder, value: DValue, dims: &[usize]) -> Val {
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

pub(crate) fn unary(b: &mut FnBuilder, op: Unary, x: &Val) -> Val {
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
    let out = b.dot(&rv, &lv, rc, lc, lv.elem());
    b.reshape(&out, &[batch * k * m])
}
