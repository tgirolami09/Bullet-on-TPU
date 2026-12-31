//! A small builder for StableHLO programs in MLIR text form.
//!
//! Every operation is emitted in MLIR's generic syntax (`"stablehlo.op"(...) {...} : (...) -> ...`),
//! which is accepted by every StableHLO version and avoids depending on pretty-printer details.

use std::fmt;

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

impl std::str::FromStr for Ty {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let parse = || {
            let mut parts = s.strip_prefix("tensor<")?.strip_suffix('>')?.split('x').collect::<Vec<_>>();
            let elem = parts.pop()?;
            let elems = [ElemTy::F32, ElemTy::F16, ElemTy::BF16, ElemTy::I32, ElemTy::Pred];
            let elem = elems.into_iter().find(|e| e.to_string() == elem)?;
            let dims = parts.into_iter().map(|x| x.parse().ok()).collect::<Option<Vec<_>>>()?;
            Some(Self { dims, elem })
        };
        parse().ok_or_else(|| format!("Invalid type: {s}"))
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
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
    prefix: &'static str,
    next: usize,
    indent: usize,
}

impl FnBuilder {
    pub fn new() -> Self {
        Self::with_prefix("v")
    }

    /// Values are named `%{prefix}1`, `%{prefix}2`, ...
    pub fn with_prefix(prefix: &'static str) -> Self {
        Self { body: String::new(), prefix, next: 0, indent: 4 }
    }

    fn fresh(&mut self) -> String {
        self.next += 1;
        format!("%{}{}", self.prefix, self.next)
    }

    pub fn line(&mut self, s: &str) {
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

    /// Emit an operation that isn't StableHLO (so will have to be replaced later).
    pub fn custom(&mut self, code: &str, ty: Ty) -> Val {
        let res = self.fresh();
        self.line(&format!("{res} = {code}"));
        Val { name: res, ty }
    }

    /// Give `val` another name.
    pub fn alias(&mut self, name: &str, val: &Val) {
        self.line(&format!("{name} = \"stablehlo.reshape\"({}) : ({}) -> {}", val.name, val.ty, val.ty));
    }

    pub fn finish(self) -> String {
        self.body
    }

    /// `table[idx[i], offset..offset + width]` for each `i`, where any that are out of range are clamped.
    ///
    /// Whole rows are gathered and then sliced, as XLA:TPU expands gathers and scatters that also
    /// select a column into a loop over the indices.
    pub fn gather_rows(&mut self, table: &Val, idx: &Val, offset: usize, width: usize) -> Val {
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

    /// `x[idx[i], offset..offset + width] += updates[i]` for each `i`, skipping any that are out of
    /// range. It is faster if `idx` is known to be `sorted`.
    pub fn scatter_add_rows(&mut self, x: &Val, idx: &Val, offset: usize, updates: &Val, sorted: bool) -> Val {
        let (full, width) = (x.dims()[1], updates.dims()[1]);
        let rows = self.reshape(idx, &[idx.dims()[0], 1]);
        let zero = self.splat_f32(0.0, &[]);
        let updates = self.pad(updates, &zero, &[0, offset], &[0, full - offset - width]);
        let attrs = format!(
            "scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], \
             inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, \
             indices_are_sorted = {sorted}, unique_indices = false"
        );
        self.op_with_region("stablehlo.scatter", &[x, &rows, &updates], ReduceKind::Add, &attrs, x.ty.clone())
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

    /// Batched matmul, contracting the given dimension (1 or 2) of each operand, for results of
    /// `[batch, other dimension of lhs, other dimension of rhs]`.
    ///
    /// TPUs multiply in bf16, so f32 operands take several passes. `HIGHEST` asks for as many as
    /// needed for f32 results.
    pub fn dot(&mut self, lhs: &Val, rhs: &Val, lc: usize, rc: usize, out: ElemTy) -> Val {
        assert_eq!(lhs.elem(), rhs.elem());
        assert_eq!(lhs.dims()[0], rhs.dims()[0]);
        assert_eq!(lhs.dims()[lc], rhs.dims()[rc]);
        let p = if lhs.elem() == ElemTy::F32 { "HIGHEST" } else { "DEFAULT" };
        let attrs = format!(
            "dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], \
             lhs_contracting_dimensions = [{lc}], rhs_contracting_dimensions = [{rc}]>, \
             precision_config = [#stablehlo<precision {p}>, #stablehlo<precision {p}>]"
        );
        let ty = Ty::new([lhs.dims()[0], lhs.dims()[3 - lc], rhs.dims()[3 - rc]], out);
        self.op("stablehlo.dot_general", &[lhs, rhs], &attrs, ty)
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

/// The value of function argument `i`.
pub fn arg(i: usize, ty: Ty) -> Val {
    Val { name: format!("%arg{i}"), ty }
}
