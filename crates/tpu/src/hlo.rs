//! A small builder for StableHLO programs in MLIR text form.
//!
//! Every operation is emitted in MLIR's generic syntax (`"stablehlo.op"(...) {...} : (...) -> ...`),
//! which is accepted by every StableHLO version and avoids depending on pretty-printer details.

use std::fmt::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElemTy {
    F32,
    F16,
    BF16,
    I32,
    Pred,
}

impl fmt::Display for ElemTy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::I32 => "i32",
            Self::Pred => "i1",
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ty {
    pub dims: Vec<usize>,
    pub elem: ElemTy,
}

impl Ty {
    pub fn new(dims: impl Into<Vec<usize>>, elem: ElemTy) -> Self {
        Self { dims: dims.into(), elem }
    }

    pub fn size(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn with_dims(&self, dims: impl Into<Vec<usize>>) -> Self {
        Self::new(dims, self.elem)
    }

    pub fn with_elem(&self, elem: ElemTy) -> Self {
        Self::new(self.dims.clone(), elem)
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("tensor<")?;
        for d in &self.dims {
            write!(f, "{d}x")?;
        }
        write!(f, "{}>", self.elem)
    }
}

/// An SSA value in the program being built.
#[derive(Clone, Debug)]
pub struct Val {
    pub name: String,
    pub ty: Ty,
}

impl Val {
    pub fn dims(&self) -> &[usize] {
        &self.ty.dims
    }

    pub fn elem(&self) -> ElemTy {
        self.ty.elem
    }
}

/// Precision used by the matrix units for `f32` dot products.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Precision {
    /// One bf16 pass (fastest, ~3 significant digits on TPU).
    Default,
    /// Three bf16 passes, close to f32 accuracy.
    #[default]
    High,
    /// Full f32 accuracy (six bf16 passes on TPU).
    Highest,
}

impl Precision {
    fn attr(self) -> &'static str {
        match self {
            Self::Default => "DEFAULT",
            Self::High => "HIGH",
            Self::Highest => "HIGHEST",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceKind {
    Add,
    Max,
    Min,
}

impl ReduceKind {
    fn op(self) -> &'static str {
        match self {
            Self::Add => "stablehlo.add",
            Self::Max => "stablehlo.maximum",
            Self::Min => "stablehlo.minimum",
        }
    }
}

fn ilist(xs: &[usize]) -> String {
    xs.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
}

fn arr(xs: &[usize]) -> String {
    if xs.is_empty() { "array<i64>".to_string() } else { format!("array<i64: {}>", ilist(xs)) }
}

/// Builds the body of a single function.
pub struct FnBuilder {
    body: String,
    next: usize,
    indent: usize,
    pub precision: Precision,
}

impl FnBuilder {
    pub fn new(precision: Precision) -> Self {
        Self { body: String::new(), next: 0, indent: 4, precision }
    }

    fn fresh(&mut self) -> String {
        self.next += 1;
        format!("%v{}", self.next)
    }

    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.body.push(' ');
        }
        self.body.push_str(s);
        self.body.push('\n');
    }

    /// Emit a generic op with a single result.
    pub fn op(&mut self, name: &str, operands: &[&Val], attrs: &str, ty: Ty) -> Val {
        let res = self.fresh();
        let ops = operands.iter().map(|v| v.name.as_str()).collect::<Vec<_>>().join(", ");
        let tys = operands.iter().map(|v| v.ty.to_string()).collect::<Vec<_>>().join(", ");
        let attrs = if attrs.is_empty() { String::new() } else { format!(" {{{attrs}}}") };
        self.line(&format!("{res} = \"{name}\"({ops}){attrs} : ({tys}) -> {ty}"));
        Val { name: res, ty }
    }

    /// Emit an op with a single scalar reduction region (`reduce`, `scatter`, `all_reduce`, ...).
    /// An op with a binary reduction region (scatter, reduce-like collectives, ...).
    pub fn op_with_region(&mut self, name: &str, operands: &[&Val], kind: ReduceKind, attrs: &str, ty: Ty) -> Val {
        let res = self.fresh();
        let elem = operands[0].elem();
        let scalar = Ty::new([], elem);
        let ops = operands.iter().map(|v| v.name.as_str()).collect::<Vec<_>>().join(", ");
        let tys = operands.iter().map(|v| v.ty.to_string()).collect::<Vec<_>>().join(", ");
        let a = self.fresh();
        let b = self.fresh();
        let c = self.fresh();
        self.line(&format!("{res} = \"{name}\"({ops}) ({{"));
        self.line(&format!("^bb0({a}: {scalar}, {b}: {scalar}):"));
        self.line(&format!("  {c} = \"{}\"({a}, {b}) : ({scalar}, {scalar}) -> {scalar}", kind.op()));
        self.line(&format!("  \"stablehlo.return\"({c}) : ({scalar}) -> ()"));
        self.line(&format!("}}) {{{attrs}}} : ({tys}) -> {ty}"));
        Val { name: res, ty }
    }

    pub fn finish(self) -> String {
        self.body
    }

    /// Emit a region (block with arguments) using a nested builder sharing the name counter.
    fn region(&mut self, arg_tys: &[Ty], f: impl FnOnce(&mut FnBuilder, &[Val]) -> Vec<Val>) -> String {
        let mut sub =
            FnBuilder { body: String::new(), next: self.next, indent: self.indent + 2, precision: self.precision };
        let args = arg_tys.iter().map(|t| Val { name: sub.fresh(), ty: t.clone() }).collect::<Vec<_>>();
        let rets = f(&mut sub, &args);
        let names = rets.iter().map(|v| v.name.as_str()).collect::<Vec<_>>().join(", ");
        let tys = rets.iter().map(|v| v.ty.to_string()).collect::<Vec<_>>().join(", ");
        sub.line(&format!("\"stablehlo.return\"({names}) : ({tys}) -> ()"));
        self.next = sub.next;
        let header = args.iter().map(|a| format!("{}: {}", a.name, a.ty)).collect::<Vec<_>>().join(", ");
        let pad = " ".repeat(self.indent);
        format!("{pad}^bb0({header}):\n{}", sub.body)
    }

    /// `while cond(state) { state = body(state) }`, returning the final state.
    ///
    /// Everything used inside `cond` and `body` must be passed through the state.
    pub fn while_loop(
        &mut self,
        init: &[&Val],
        cond: impl FnOnce(&mut FnBuilder, &[Val]) -> Val,
        body: impl FnOnce(&mut FnBuilder, &[Val]) -> Vec<Val>,
    ) -> Vec<Val> {
        let tys = init.iter().map(|v| v.ty.clone()).collect::<Vec<_>>();
        let cond_region = self.region(&tys, |b, a| vec![cond(b, a)]);
        let body_region = self.region(&tys, |b, a| {
            let out = body(b, a);
            assert_eq!(
                out.iter().map(|v| v.ty.clone()).collect::<Vec<_>>(),
                a.iter().map(|v| v.ty.clone()).collect::<Vec<_>>()
            );
            out
        });
        let res = self.fresh();
        let names = init.iter().map(|v| v.name.as_str()).collect::<Vec<_>>().join(", ");
        let tstr = tys.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(", ");
        self.line(&format!("{res}:{} = \"stablehlo.while\"({names}) ({{", tys.len()));
        self.body.push_str(&cond_region);
        self.line("}, {");
        self.body.push_str(&body_region);
        self.line(&format!("}}) : ({tstr}) -> ({tstr})"));
        tys.into_iter().enumerate().map(|(i, ty)| Val { name: format!("{res}#{i}"), ty }).collect()
    }

    /// `x[:, k]` of a 2D tensor as a 1D tensor, with `k` a scalar i32.
    pub fn column(&mut self, x: &Val, k: &Val) -> Val {
        let rows = x.dims()[0];
        let zero = self.splat_i32(0, &[]);
        let attrs = format!("slice_sizes = {}", arr(&[rows, 1]));
        let c = self.op("stablehlo.dynamic_slice", &[x, &zero, k], &attrs, x.ty.with_dims([rows, 1]));
        self.reshape(&c, &[rows])
    }

    /// Gather `table[idx[i], offset..offset+width]` for each `i` -> `[n, width]`.
    ///
    /// Out-of-range row indices are clamped (callers must mask them). Whole rows are gathered with
    /// a single index per row and then sliced: XLA:TPU expands gathers and scatters whose index
    /// also selects a column offset into a loop over the indices (one row per iteration).
    pub fn gather_row_slices(&mut self, table: &Val, idx: &Val, offset: usize, width: usize) -> Val {
        let n = idx.dims()[0];
        let full = table.dims()[1];
        let rows = self.reshape(idx, &[n, 1]);
        let attrs = format!(
            "dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], \
             start_index_map = [0], index_vector_dim = 1>, slice_sizes = {}, indices_are_sorted = false",
            arr(&[1, full])
        );
        let g = self.op("stablehlo.gather", &[table, &rows], &attrs, table.ty.with_dims([n, full]));
        self.slice(&g, &[0, offset], &[n, offset + width])
    }

    /// `operand[idx[i], offset..offset+width] += updates[i]`; out-of-range rows are skipped.
    ///
    /// Updates are padded to whole rows (see [`Self::gather_row_slices`]).
    pub fn scatter_add_row_slices(&mut self, operand: &Val, idx: &Val, offset: usize, updates: &Val) -> Val {
        self.scatter_add_row_slices_impl(operand, idx, offset, updates, false)
    }

    /// [`Self::scatter_add_row_slices`] with `idx` known to be in ascending order (faster on TPU).
    pub fn scatter_add_row_slices_sorted(&mut self, operand: &Val, idx: &Val, offset: usize, updates: &Val) -> Val {
        self.scatter_add_row_slices_impl(operand, idx, offset, updates, true)
    }

    fn scatter_add_row_slices_impl(
        &mut self,
        operand: &Val,
        idx: &Val,
        offset: usize,
        updates: &Val,
        sorted: bool,
    ) -> Val {
        let n = idx.dims()[0];
        let (full, width) = (operand.dims()[1], updates.dims()[1]);
        let rows = self.reshape(idx, &[n, 1]);
        let zero = self.splat_f32(0.0, &[]);
        let updates = self.pad(updates, &zero, &[0, offset], &[0, full - offset - width]);
        let attrs = format!(
            "scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], \
             inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, \
             indices_are_sorted = {sorted}, unique_indices = false"
        );
        self.op_with_region(
            "stablehlo.scatter",
            &[operand, &rows, &updates],
            ReduceKind::Add,
            &attrs,
            operand.ty.clone(),
        )
    }

    // ---------------------------------------------------------------------------------------------
    // constants

    pub fn splat_f32(&mut self, x: f32, dims: &[usize]) -> Val {
        let ty = Ty::new(dims, ElemTy::F32);
        self.op("stablehlo.constant", &[], &format!("value = dense<0x{:08X}> : {ty}", x.to_bits()), ty.clone())
    }

    pub fn splat_i32(&mut self, x: i32, dims: &[usize]) -> Val {
        let ty = Ty::new(dims, ElemTy::I32);
        self.op("stablehlo.constant", &[], &format!("value = dense<{x}> : {ty}"), ty.clone())
    }

    pub fn splat_like(&mut self, x: f64, like: &Val) -> Val {
        match like.elem() {
            ElemTy::F32 => self.splat_f32(x as f32, like.dims()),
            ElemTy::I32 => self.splat_i32(x as i32, like.dims()),
            ElemTy::F16 | ElemTy::BF16 => {
                let v = self.splat_f32(x as f32, like.dims());
                self.convert(&v, like.elem())
            }
            ElemTy::Pred => panic!("splat_like on {}", like.elem()),
        }
    }

    pub fn const_f32(&mut self, xs: &[f32]) -> Val {
        let ty = Ty::new([xs.len()], ElemTy::F32);
        let body = xs.iter().map(|x| format!("0x{:08X}", x.to_bits())).collect::<Vec<_>>().join(", ");
        self.op("stablehlo.constant", &[], &format!("value = dense<[{body}]> : {ty}"), ty.clone())
    }

    pub fn const_i32(&mut self, xs: &[i32]) -> Val {
        let ty = Ty::new([xs.len()], ElemTy::I32);
        let body = xs.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ");
        self.op("stablehlo.constant", &[], &format!("value = dense<[{body}]> : {ty}"), ty.clone())
    }

    pub fn iota(&mut self, dims: &[usize], dim: usize, elem: ElemTy) -> Val {
        self.op("stablehlo.iota", &[], &format!("iota_dimension = {dim} : i64"), Ty::new(dims, elem))
    }

    // ---------------------------------------------------------------------------------------------
    // elementwise

    pub fn binary(&mut self, name: &str, a: &Val, b: &Val) -> Val {
        assert_eq!(a.ty, b.ty, "{name}: {} vs {}", a.ty, b.ty);
        self.op(name, &[a, b], "", a.ty.clone())
    }

    pub fn add(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("stablehlo.add", a, b)
    }

    pub fn sub(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("stablehlo.subtract", a, b)
    }

    pub fn mul(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("stablehlo.multiply", a, b)
    }

    pub fn div(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("stablehlo.divide", a, b)
    }

    pub fn max(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("stablehlo.maximum", a, b)
    }

    pub fn min(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("stablehlo.minimum", a, b)
    }

    pub fn pow(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("stablehlo.power", a, b)
    }

    pub fn unary(&mut self, name: &str, a: &Val) -> Val {
        self.op(name, &[a], "", a.ty.clone())
    }

    pub fn compare(&mut self, a: &Val, b: &Val, dir: Cmp) -> Val {
        assert_eq!(a.ty, b.ty);
        let d = match dir {
            Cmp::Eq => "EQ",
            Cmp::Ne => "NE",
            Cmp::Lt => "LT",
            Cmp::Le => "LE",
            Cmp::Gt => "GT",
            Cmp::Ge => "GE",
        };
        let ct = match a.elem() {
            ElemTy::F32 | ElemTy::F16 | ElemTy::BF16 => "FLOAT",
            _ => "SIGNED",
        };
        let attrs = format!(
            "comparison_direction = #stablehlo<comparison_direction {d}>, compare_type = #stablehlo<comparison_type {ct}>"
        );
        self.op("stablehlo.compare", &[a, b], &attrs, a.ty.with_elem(ElemTy::Pred))
    }

    pub fn select(&mut self, pred: &Val, t: &Val, f: &Val) -> Val {
        assert_eq!(pred.dims(), t.dims());
        assert_eq!(t.ty, f.ty);
        self.op("stablehlo.select", &[pred, t, f], "", t.ty.clone())
    }

    pub fn convert(&mut self, a: &Val, elem: ElemTy) -> Val {
        if a.elem() == elem {
            return a.clone();
        }
        self.op("stablehlo.convert", &[a], "", a.ty.with_elem(elem))
    }

    pub fn bitcast(&mut self, a: &Val, elem: ElemTy) -> Val {
        self.op("stablehlo.bitcast_convert", &[a], "", a.ty.with_elem(elem))
    }

    // ---------------------------------------------------------------------------------------------
    // shape manipulation

    pub fn reshape(&mut self, a: &Val, dims: &[usize]) -> Val {
        assert_eq!(a.ty.size(), dims.iter().product::<usize>(), "reshape {} to {dims:?}", a.ty);
        if a.dims() == dims {
            return a.clone();
        }
        self.op("stablehlo.reshape", &[a], "", a.ty.with_dims(dims))
    }

    /// `out[...] = a[...]` with `mapping[i]` the output dimension of input dimension `i`.
    pub fn broadcast_in_dim(&mut self, a: &Val, dims: &[usize], mapping: &[usize]) -> Val {
        assert_eq!(a.dims().len(), mapping.len());
        if a.dims() == dims {
            return a.clone();
        }
        let attrs = format!("broadcast_dimensions = {}", arr(mapping));
        self.op("stablehlo.broadcast_in_dim", &[a], &attrs, a.ty.with_dims(dims))
    }

    pub fn transpose(&mut self, a: &Val, perm: &[usize]) -> Val {
        if perm.iter().enumerate().all(|(i, &p)| i == p) {
            return a.clone();
        }
        let dims = perm.iter().map(|&p| a.dims()[p]).collect::<Vec<_>>();
        let attrs = format!("permutation = {}", arr(perm));
        self.op("stablehlo.transpose", &[a], &attrs, a.ty.with_dims(dims))
    }

    pub fn slice(&mut self, a: &Val, start: &[usize], limit: &[usize]) -> Val {
        if start.iter().all(|&s| s == 0) && limit == a.dims() {
            return a.clone();
        }
        let strides = vec![1; start.len()];
        let dims = start.iter().zip(limit).map(|(s, l)| l - s).collect::<Vec<_>>();
        let attrs =
            format!("start_indices = {}, limit_indices = {}, strides = {}", arr(start), arr(limit), arr(&strides));
        self.op("stablehlo.slice", &[a], &attrs, a.ty.with_dims(dims))
    }

    pub fn pad(&mut self, a: &Val, value: &Val, low: &[usize], high: &[usize]) -> Val {
        if low.iter().chain(high).all(|&x| x == 0) {
            return a.clone();
        }
        let interior = vec![0; low.len()];
        let dims = a.dims().iter().zip(low.iter().zip(high)).map(|(d, (l, h))| d + l + h).collect::<Vec<_>>();
        let attrs = format!(
            "edge_padding_low = {}, edge_padding_high = {}, interior_padding = {}",
            arr(low),
            arr(high),
            arr(&interior)
        );
        self.op("stablehlo.pad", &[a, value], &attrs, a.ty.with_dims(dims))
    }

    pub fn concat(&mut self, xs: &[&Val], dim: usize) -> Val {
        if xs.len() == 1 {
            return xs[0].clone();
        }
        let mut dims = xs[0].dims().to_vec();
        dims[dim] = xs.iter().map(|x| x.dims()[dim]).sum();
        let attrs = format!("dimension = {dim} : i64");
        self.op("stablehlo.concatenate", xs, &attrs, xs[0].ty.with_dims(dims))
    }

    // ---------------------------------------------------------------------------------------------
    // reductions & linear algebra

    pub fn scalar_init(&mut self, kind: ReduceKind, elem: ElemTy) -> Val {
        match (kind, elem) {
            (ReduceKind::Add, ElemTy::F32) => self.splat_f32(0.0, &[]),
            (ReduceKind::Add, ElemTy::I32) => self.splat_i32(0, &[]),
            (ReduceKind::Max, ElemTy::F32) => self.splat_f32(f32::NEG_INFINITY, &[]),
            (ReduceKind::Max, ElemTy::I32) => self.splat_i32(i32::MIN, &[]),
            (ReduceKind::Min, ElemTy::F32) => self.splat_f32(f32::INFINITY, &[]),
            (ReduceKind::Min, ElemTy::I32) => self.splat_i32(i32::MAX, &[]),
            (_, ElemTy::F16 | ElemTy::BF16) => {
                let v = self.scalar_init(kind, ElemTy::F32);
                self.convert(&v, elem)
            }
            (_, ElemTy::Pred) => panic!("Unsupported reduction type {elem}"),
        }
    }

    pub fn reduce(&mut self, a: &Val, dims: &[usize], kind: ReduceKind) -> Val {
        let init = self.scalar_init(kind, a.elem());
        let out = a.dims().iter().enumerate().filter(|(i, _)| !dims.contains(i)).map(|(_, &d)| d).collect::<Vec<_>>();
        let attrs = format!("dimensions = {}", arr(dims));
        self.op_with_region("stablehlo.reduce", &[a, &init], kind, &attrs, a.ty.with_dims(out))
    }

    /// `dot_general` with a single batch dimension (dim 0 of both operands).
    ///
    /// Result dims are `[batch, lhs free dim, rhs free dim]`.
    pub fn batched_dot(&mut self, lhs: &Val, rhs: &Val, lhs_contract: usize, rhs_contract: usize) -> Val {
        assert_eq!(lhs.dims().len(), 3);
        assert_eq!(rhs.dims().len(), 3);
        assert_eq!(lhs.dims()[0], rhs.dims()[0]);
        assert_eq!(lhs.dims()[lhs_contract], rhs.dims()[rhs_contract]);
        let lfree = lhs.dims()[3 - lhs_contract];
        let rfree = rhs.dims()[3 - rhs_contract];
        let p = self.precision.attr();
        let attrs = format!(
            "dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], \
             lhs_contracting_dimensions = [{lhs_contract}], rhs_contracting_dimensions = [{rhs_contract}]>, \
             precision_config = [#stablehlo<precision {p}>, #stablehlo<precision {p}>]"
        );
        self.op("stablehlo.dot_general", &[lhs, rhs], &attrs, lhs.ty.with_dims([lhs.dims()[0], lfree, rfree]))
    }

    /// `dot_general` with a single batch dimension and an explicit result element type and
    /// precision (e.g. bf16 operands accumulated into f32).
    pub fn batched_dot_as(
        &mut self,
        lhs: &Val,
        rhs: &Val,
        lhs_contract: usize,
        rhs_contract: usize,
        out: ElemTy,
        precision: Precision,
    ) -> Val {
        let saved = self.precision;
        self.precision = precision;
        let mut v = self.batched_dot(lhs, rhs, lhs_contract, rhs_contract);
        self.precision = saved;
        if out != v.elem() {
            // re-emit with the requested result type
            let line_start = self.body.rfind(&format!("{} = ", v.name)).unwrap();
            let ty_old = v.ty.to_string();
            let ty_new = v.ty.with_elem(out).to_string();
            let tail = self.body.split_off(line_start);
            let idx = tail.rfind(&ty_old).unwrap();
            let fixed = format!("{}{}{}", &tail[..idx], ty_new, &tail[idx + ty_old.len()..]);
            self.body.push_str(&fixed);
            v.ty = v.ty.with_elem(out);
        }
        v
    }

    /// Gather rows: `table[rows, width]`, `indices[a, b]` -> `[a, b, width]`.
    pub fn gather_rows(&mut self, table: &Val, indices: &Val) -> Val {
        assert_eq!(table.dims().len(), 2);
        assert_eq!(indices.dims().len(), 2);
        let width = table.dims()[1];
        let idx = self.reshape(indices, &[indices.dims()[0], indices.dims()[1], 1]);
        let attrs = format!(
            "dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [0], \
             start_index_map = [0], index_vector_dim = 2>, slice_sizes = {}, indices_are_sorted = false",
            arr(&[1, width])
        );
        let ty = table.ty.with_dims([indices.dims()[0], indices.dims()[1], width]);
        self.op("stablehlo.gather", &[table, &idx], &attrs, ty)
    }

    /// Concatenation of every replica's 1-D tensor, in replica order.
    pub fn all_gather(&mut self, a: &Val, replicas: usize) -> Val {
        assert_eq!(a.dims().len(), 1);
        let n = a.dims()[0];
        let ids = ilist(&(0..replicas).collect::<Vec<_>>());
        let attrs = format!("all_gather_dim = 0 : i64, replica_groups = dense<[[{ids}]]> : tensor<1x{replicas}xi64>");
        self.op("stablehlo.all_gather", &[a], &attrs, a.ty.with_dims([n * replicas]))
    }

    /// Sum across all replicas.
    pub fn all_reduce_sum(&mut self, a: &Val, replicas: usize) -> Val {
        if replicas == 1 {
            return a.clone();
        }
        let ids = ilist(&(0..replicas).collect::<Vec<_>>());
        let attrs = format!("replica_groups = dense<[[{ids}]]> : tensor<1x{replicas}xi64>");
        self.op_with_region("stablehlo.all_reduce", &[a], ReduceKind::Add, &attrs, a.ty.clone())
    }
}

/// A function argument.
pub struct Param {
    pub ty: Ty,
    /// Output index this argument's buffer may be reused for.
    pub alias_output: Option<usize>,
}

/// Assemble a module with a single public `main` function.
pub fn module(name: &str, params: &[Param], outputs: &[Val], body: FnBuilder, num_replicas: usize) -> String {
    let mut s = String::new();
    writeln!(
        s,
        "module @{name} attributes {{mhlo.num_replicas = {num_replicas} : i32, mhlo.num_partitions = 1 : i32}} {{"
    )
    .unwrap();

    let args = params
        .iter()
        .enumerate()
        .map(|(i, p)| match p.alias_output {
            Some(o) => format!("%arg{i}: {} {{tf.aliasing_output = {o} : i32}}", p.ty),
            None => format!("%arg{i}: {}", p.ty),
        })
        .collect::<Vec<_>>()
        .join(", ");
    let rets = outputs.iter().map(|v| v.ty.to_string()).collect::<Vec<_>>().join(", ");
    writeln!(s, "  func.func public @main({args}) -> ({rets}) {{").unwrap();
    s.push_str(&body.finish());
    let names = outputs.iter().map(|v| v.name.as_str()).collect::<Vec<_>>().join(", ");
    writeln!(s, "    \"func.return\"({names}) : ({rets}) -> ()").unwrap();
    writeln!(s, "  }}").unwrap();
    writeln!(s, "}}").unwrap();
    s
}

/// The value of function argument `i`.
pub fn arg(i: usize, ty: Ty) -> Val {
    Val { name: format!("%arg{i}"), ty }
}
