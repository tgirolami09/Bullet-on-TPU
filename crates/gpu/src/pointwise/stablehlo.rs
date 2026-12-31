use std::collections::BTreeMap;

use bullet_compiler::{ir::NodeId, tensor::operation::CABinary};

use crate::{
    pointwise::{PointwiseIR, operations::PointwiseOp},
    stablehlo::{
        self, Program, ProgramArg,
        builder::{ElemTy, FnBuilder, Ty, Val, arg},
    },
};

/// Give `x` a value for each of the `size` threads (times vector width), if it is a scalar
/// because it is the same for all of them.
fn spread(b: &mut FnBuilder, x: &Val, size: usize) -> Val {
    if x.dims().is_empty() { b.broadcast_in_dim(x, &[size], &[]) } else { x.clone() }
}

impl PointwiseIR {
    /// Write this as operations on whole tensors, which hold the values of all threads.
    ///
    /// Only for elementwise kernels, i.e. each thread either accesses the element with its own
    /// index, or reads one at a constant index.
    pub fn stablehlo(&self) -> stablehlo::Result<Program> {
        let err = |e| format!("{e:?}");
        let threads = self.size.get();
        let mut b = FnBuilder::new();

        let mut args = Vec::new();
        let mut vals: BTreeMap<NodeId, Val> = BTreeMap::new();
        for &buf in &self.bufs {
            let op = self.ir.op(self.ir.parent_op(buf).map_err(err)?).map_err(err)?;
            let PointwiseOp::Buffer(dtype, size) = *op.data() else { return Err("Not a buffer!".into()) };
            let ty = Ty::new([size.get()], stablehlo::elem(dtype));
            vals.insert(buf, arg(args.len(), ty.clone()));
            let (read, written) = (self.read_from.contains(&buf), self.written_to.contains(&buf));
            args.push(ProgramArg { ty, read, written, batch: false });
        }

        let mut written = BTreeMap::new();
        for id in self.ir.topo_order_ops().map_err(err)? {
            let op = self.ir.op(id).map_err(err)?;
            let input = |i: usize| vals[&op.inputs()[i]].clone();
            let whole_buffer = |buf: &Val, p2size: u8| op.inputs()[1] == self.tid && buf.ty.size() == threads << p2size;

            let out = match *op.data() {
                PointwiseOp::Buffer(..) => continue,
                PointwiseOp::ThreadId => b.iota(&[threads], 0, ElemTy::I32),
                PointwiseOp::Constant { value, .. } => stablehlo::splat(&mut b, value, &[]),
                PointwiseOp::Read(io) => {
                    let buf = input(0);
                    let idx = self.ir.op(self.ir.parent_op(op.inputs()[1]).map_err(err)?).map_err(err)?;
                    match *idx.data() {
                        _ if whole_buffer(&buf, io.p2size) => buf,
                        PointwiseOp::Constant { value, .. } if io.p2size == 0 => {
                            let start = value.i32().ok_or("Index is not an integer!")? as usize;
                            let elem = b.slice(&buf, &[start], &[start + 1]);
                            b.reshape(&elem, &[])
                        }
                        _ => return Err("Only elementwise kernels are supported on TPU!".into()),
                    }
                }
                PointwiseOp::Write(io) => {
                    let buf = input(0);
                    if !whole_buffer(&buf, io.p2size) {
                        return Err("Only elementwise kernels are supported on TPU!".into());
                    }
                    let value = spread(&mut b, &input(2), buf.ty.size());
                    written.insert(op.inputs()[0], value.name);
                    continue;
                }
                PointwiseOp::Unary { op, .. } => stablehlo::unary(&mut b, op, &input(0)),
                PointwiseOp::Broadcast(_, p2size) => {
                    let (x, width) = (input(0), 1 << p2size.get());
                    if x.dims().is_empty() {
                        x
                    } else {
                        let x = b.broadcast_in_dim(&x, &[threads, width], &[0]);
                        b.reshape(&x, &[threads * width])
                    }
                }
                PointwiseOp::Binary { .. } | PointwiseOp::Power { .. } | PointwiseOp::Div | PointwiseOp::Rem => {
                    let (x, y) = (input(0), input(1));
                    let size = x.ty.size().max(y.ty.size());
                    let same = x.ty == y.ty;
                    let x = if same { x } else { spread(&mut b, &x, size) };
                    let y = if same { y } else { spread(&mut b, &y, size) };
                    match *op.data() {
                        PointwiseOp::Binary { op: CABinary::Add, .. } => b.add(&x, &y),
                        PointwiseOp::Binary { op: CABinary::Mul, .. } => b.mul(&x, &y),
                        PointwiseOp::Binary { op: CABinary::Min, .. } => b.min(&x, &y),
                        PointwiseOp::Binary { op: CABinary::Max, .. } => b.max(&x, &y),
                        PointwiseOp::Power { .. } => b.pow(&x, &y),
                        PointwiseOp::Div => b.div(&x, &y),
                        _ => b.binary("stablehlo.remainder", &x, &y),
                    }
                }
                _ => return Err(format!("Unsupported operation for StableHLO: {:?}", op.data())),
            };

            vals.insert(op.outputs()[0], out);
        }

        let results = self.bufs.iter().filter_map(|buf| written.remove(buf)).collect();
        Ok(Program { args, body: b.finish(), results })
    }
}
