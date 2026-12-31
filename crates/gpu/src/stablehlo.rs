//! Writes programs in StableHLO, the input language of XLA, which compiles them for TPUs.
//!
//! XLA does its own optimising and memory allocation, so a function is given to it as a single
//! program rather than being split into kernels.

pub mod builder;
mod lower;
pub mod plan;
pub mod sparse;

use std::{
    collections::BTreeMap,
    fmt::{self, Write},
    str::FromStr,
};

pub use lower::lower_ir;
pub(crate) use lower::{elem, splat, unary};

use builder::{ElemTy, FnBuilder, Ty};
use plan::SparsePlan;
use sparse::{PlannedInput, SparseLine, SparseOp};

pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramArg {
    pub ty: Ty,
    pub read: bool,
    pub written: bool,
    /// Whether each device has a different part of this
    pub batch: bool,
}

/// The source code of a kernel for TPUs. As text, this is a line for each argument, the operations
/// (where `%arg{i}` is the value read from argument `i`), and then the values that get written to
/// each argument that is written.
///
/// ```text
/// arg tensor<8xf32> read written
/// arg tensor<8xf32> read
///     %v1 = "stablehlo.add"(%arg0, %arg1) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
/// return %v1
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub args: Vec<ProgramArg>,
    pub body: String,
    pub results: Vec<String>,
}

impl fmt::Display for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for arg in &self.args {
            write!(f, "arg {}", arg.ty)?;
            for (flag, name) in [(arg.read, "read"), (arg.written, "written"), (arg.batch, "batch")] {
                if flag {
                    write!(f, " {name}")?;
                }
            }
            writeln!(f)?;
        }

        write!(f, "{}return {}", self.body, self.results.join(" "))
    }
}

impl FromStr for Program {
    type Err = String;

    fn from_str(text: &str) -> Result<Self> {
        let mut args = Vec::new();
        let mut body = String::new();

        for line in text.lines() {
            if let Some(arg) = line.strip_prefix("arg ") {
                let mut parts = arg.split(' ');
                let ty = parts.next().unwrap().parse()?;
                let flags = parts.collect::<Vec<_>>();
                let has = |flag| flags.contains(&flag);
                args.push(ProgramArg { ty, read: has("read"), written: has("written"), batch: has("batch") });
            } else if let Some(results) = line.strip_prefix("return ") {
                return Ok(Self { args, body, results: results.split(' ').map(String::from).collect() });
            } else {
                body += line;
                body.push('\n');
            }
        }

        Err("Program does not return!".into())
    }
}

/// Whether `line` uses the value called `name`
fn mentions(line: &str, name: &str) -> bool {
    line.match_indices(name).any(|(i, _)| !line[i + name.len()..].starts_with(|c: char| c.is_ascii_digit()))
}

impl Program {
    /// Arguments that are only used as the indices of sparse matmuls, and so can be encoded.
    pub fn sparse_inputs(&self) -> Result<BTreeMap<usize, SparseOp>> {
        let mut found = BTreeMap::new();
        let mut candidates = (0..self.args.len()).filter(|&i| self.args[i].batch).collect::<Vec<_>>();

        for line in self.body.lines() {
            match SparseLine::parse(line)? {
                Some(sparse) => {
                    for (_, indices, op) in sparse.parts {
                        if let Some(i) = indices.strip_prefix("%arg").and_then(|i| i.parse().ok()) {
                            found.insert(i, op);
                        }
                    }
                }
                None => candidates.retain(|i| !mentions(line, &format!("%arg{i}"))),
            }
        }

        candidates.retain(|i| !self.results.contains(&format!("%arg{i}")));
        found.retain(|i, _| candidates.contains(i));
        Ok(found)
    }

    /// A complete StableHLO module, with the arguments that are read as its parameters.
    ///
    /// Those in `plans` are encoded, so instead have three parameters: these always have a single
    /// dimension, as TPUs use a tiled memory layout for anything else, which is not what gets
    /// uploaded from the host.
    pub fn module(&self, plans: &BTreeMap<usize, &SparsePlan>, replicas: usize) -> Result<String> {
        let mut b = FnBuilder::with_prefix("s");
        let mut params = Vec::new();
        let mut planned = BTreeMap::new();
        let mut output = 0;

        for (i, arg) in self.args.iter().enumerate() {
            let name = format!("%arg{i}");

            if let Some(&plan) = plans.get(&i) {
                let positions = arg.ty.size() / plan.nnz;
                let [hot, cold_pos, cold_id] = [0, 1, 2].map(|part| {
                    let ty = Ty::new([plan.param_lens(positions)[part]], ElemTy::I32);
                    let name = format!("{name}_{part}");
                    params.push(format!("{name}: {ty}"));
                    builder::Val { name, ty }
                });
                let hot = b.reshape(&hot, &plan.first_dims(positions));
                planned.insert(name, PlannedInput { plan, hot, cold_pos, cold_id });
            } else if arg.read {
                let alias =
                    if arg.written { format!(" {{tf.aliasing_output = {output} : i32}}") } else { String::new() };
                params.push(format!("{name}: {}{alias}", arg.ty));
            }

            output += usize::from(arg.written);
        }

        for line in self.body.lines() {
            match SparseLine::parse(line)? {
                Some(sparse) => sparse::expand(&mut b, &sparse, &planned),
                None => b.line(line.trim_start()),
            }
        }

        let types = self.args.iter().filter(|arg| arg.written).map(|arg| arg.ty.to_string());
        let types = types.collect::<Vec<_>>().join(", ");

        let mut out = String::new();
        let mut line = |line: &str| writeln!(out, "{line}").map_err(|e| e.to_string());
        line(&format!(
            "module @bullet attributes {{mhlo.num_replicas = {replicas} : i32, mhlo.num_partitions = 1 : i32}} {{"
        ))?;
        line(&format!("  func.func public @main({}) -> ({types}) {{", params.join(", ")))?;
        line(b.finish().trim_end())?;
        line(&format!("    \"func.return\"({}) : ({types}) -> ()", self.results.join(", ")))?;
        line("  }\n}")?;
        Ok(out)
    }

    pub fn num_outputs(&self) -> usize {
        self.args.iter().filter(|arg| arg.written).count()
    }
}
