//! PyTorch-style graph construction.
//!
//! A [`GraphBuilder`] records operations as IR nodes, and a [`Tensor`] is a
//! handle to one recorded result. Tensor methods, operators, [`cat`] and the
//! functions in [`functional`](super::functional) follow the PyTorch
//! operations of the same name: they broadcast and promote like PyTorch by
//! recording explicit `Expand` and `To` nodes, take negative dims, and panic
//! where PyTorch would raise, reporting the caller's line.
//!
//! ```
//! use infer_core::compiler::{DataType, GraphBuilder, SizeArg, Tensor};
//!
//! /// `Qwen3RMSNorm.forward` from Hugging Face transformers.
//! fn rms_norm<'g>(hidden_states: Tensor<'g>, weight: Tensor<'g>, eps: f64) -> Tensor<'g> {
//!     let input_dtype = hidden_states.dtype();
//!     let hidden_states = hidden_states.to(DataType::F32);
//!     let variance = hidden_states.pow(2).mean(&[-1], true);
//!     let hidden_states = hidden_states * (variance + eps).rsqrt();
//!     weight * hidden_states.to(input_dtype)
//! }
//!
//! let b = GraphBuilder::new();
//! let x = b.input("x", DataType::BF16, [SizeArg::from("N"), 2560.into()]);
//! let weight = b.param("weight", DataType::BF16, [2560]);
//! b.output(rms_norm(x, weight, 1e-6));
//! let graph = b.into_graph();
//! assert_eq!(graph.nodes.len(), 19);
//! ```

use std::cell::RefCell;
use std::fmt;
use std::ops::{Add, Bound, Div, Mul, Neg, RangeBounds, Sub};

use half::{bf16, f16};
use smallvec::SmallVec;

use super::infer::infer_type;
use super::shape::{ShapeDisplay, numel};
use super::{BinaryOp, DataType, Dim, Graph, Op, ReduceOp, TensorType, UnaryOp, ValueId};
use crate::dtype::{Dtype, Fp8E4m3, Fp8E5m2};

type Shape = SmallVec<[Dim; 4]>;

/// Records PyTorch-style operations as the nodes of a [`Graph`].
#[derive(Debug, Default)]
pub struct GraphBuilder {
    graph: RefCell<Graph>,
}

/// Handle to one result recorded by a [`GraphBuilder`].
///
/// It is `Copy` and borrows its builder, so operations take tensors by value
/// and no tensor outlives its graph.
#[derive(Clone, Copy)]
pub struct Tensor<'g> {
    id: ValueId,
    builder: &'g GraphBuilder,
}

/// A Python number passed to a PyTorch operation. Its kind matters for type
/// promotion: an integer keeps an integer tensor's dtype, a float does not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    Bool(bool),
    Int(i64),
    Float(f64),
}

/// An argument of an element-wise operation: a tensor or a Python number.
#[derive(Debug, Clone, Copy)]
pub enum Operand<'g> {
    Tensor(Tensor<'g>),
    Scalar(Scalar),
}

/// One entry of a PyTorch size list: an int, as in `x.view(-1, 128)`, or a
/// symbolic dim. `reshape` infers a `-1` entry and `expand` keeps it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SizeArg {
    Int(i64),
    Dim(Dim),
}

impl GraphBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares a graph input, like an argument of `forward`.
    #[track_caller]
    pub fn input(
        &self,
        name: &str,
        dtype: DataType,
        shape: impl IntoIterator<Item = impl Into<SizeArg>>,
    ) -> Tensor<'_> {
        let ty = TensorType::new(dtype, declared_shape("input", shape));
        let t = self.source(
            Op::Input {
                name: name.to_owned(),
            },
            ty,
        );
        self.graph.borrow_mut().inputs.push(t.id);
        t
    }

    /// Declares a weight under its checkpoint name.
    #[track_caller]
    pub fn param(
        &self,
        name: &str,
        dtype: DataType,
        shape: impl IntoIterator<Item = impl Into<SizeArg>>,
    ) -> Tensor<'_> {
        let ty = TensorType::new(dtype, declared_shape("param", shape));
        let id = {
            let graph = self.graph.borrow();
            for &param in &graph.params {
                if matches!(&graph.nodes[param.0].op, Op::Parameter { name: existing, .. } if existing == name)
                {
                    panic!("param: {name} is already declared");
                }
            }
            graph.params.len()
        };
        let t = self.source(
            Op::Parameter {
                name: name.to_owned(),
                id,
            },
            ty,
        );
        self.graph.borrow_mut().params.push(t.id);
        t
    }

    /// Records a zero-dim constant, like `torch.tensor(value, dtype=dtype)`.
    #[track_caller]
    pub fn scalar(&self, value: impl Into<Scalar>, dtype: DataType) -> Tensor<'_> {
        let bytes = scalar_bytes(value.into(), dtype);
        self.source(Op::Constant { bytes }, TensorType::new(dtype, []))
    }

    /// Records a 1-D constant, like `torch.tensor(data, dtype=dtype)` on a
    /// flat list.
    #[track_caller]
    pub fn tensor<T: Into<Scalar> + Copy>(&self, data: &[T], dtype: DataType) -> Tensor<'_> {
        let mut bytes = Vec::with_capacity(data.len() * dtype.size_in_bytes());
        for &value in data {
            bytes.extend(scalar_bytes(value.into(), dtype));
        }
        let ty = TensorType::new(dtype, [Dim::Static(data.len())]);
        self.source(Op::Constant { bytes }, ty)
    }

    /// Marks `t` as a graph output, like a value `forward` returns.
    #[track_caller]
    pub fn output(&self, t: Tensor<'_>) {
        self.check_owner(t);
        self.graph.borrow_mut().outputs.push(t.id);
    }

    pub fn into_graph(self) -> Graph {
        self.graph.into_inner()
    }

    fn source(&self, op: Op, ty: TensorType) -> Tensor<'_> {
        let id = self.graph.borrow_mut().add_node(op, SmallVec::new(), ty);
        Tensor { id, builder: self }
    }

    /// Records `op` on `inputs`, panicking at the caller if the IR rejects
    /// their types.
    #[track_caller]
    fn push<'g>(&'g self, op: Op, inputs: &[Tensor<'g>]) -> Tensor<'g> {
        for &t in inputs {
            self.check_owner(t);
        }
        let ty = {
            let graph = self.graph.borrow();
            let types: SmallVec<[&TensorType; 4]> =
                inputs.iter().map(|t| &graph.nodes[t.id.0].ty).collect();
            match infer_type(&op, &types) {
                Ok(ty) => ty,
                Err(err) => panic!("{err}"),
            }
        };
        let ids = inputs.iter().map(|t| t.id).collect();
        let id = self.graph.borrow_mut().add_node(op, ids, ty);
        Tensor { id, builder: self }
    }

    #[track_caller]
    fn check_owner(&self, t: Tensor<'_>) {
        assert!(
            std::ptr::eq(self, t.builder),
            "tensor %{} belongs to another graph",
            t.id.0
        );
    }

    /// An element-wise binary operation with PyTorch's type promotion and
    /// broadcasting.
    #[track_caller]
    fn binary<'g>(
        &'g self,
        name: &str,
        op: BinaryOp,
        lhs: Operand<'g>,
        rhs: Operand<'g>,
    ) -> Tensor<'g> {
        let mut result = result_type(name, &[lhs, rhs]);
        // `torch.div` is true division.
        if op == BinaryOp::Div && !result.is_float() {
            result = DataType::F32;
        }
        // PyTorch computes half-precision tensors in float32 and keeps a
        // Python number at that precision instead of rounding it first.
        let has_number = matches!(lhs, Operand::Scalar(_)) || matches!(rhs, Operand::Scalar(_));
        let compute = if has_number && matches!(result, DataType::F16 | DataType::BF16) {
            DataType::F32
        } else {
            result
        };
        let shape = broadcast_shapes(name, &lhs.shape(), &rhs.shape());
        let lhs = self.operand(lhs, compute, &shape);
        let rhs = self.operand(rhs, compute, &shape);
        let out = self.push(Op::Binary(op), &[lhs, rhs]);
        if out.dtype() == compute {
            out.to(result)
        } else {
            out
        }
    }

    /// Converts `x` to `dtype` and expands it to `shape`.
    #[track_caller]
    fn operand<'g>(&'g self, x: Operand<'g>, dtype: DataType, shape: &[Dim]) -> Tensor<'g> {
        let t = match x {
            Operand::Tensor(t) => t.to(dtype),
            Operand::Scalar(value) => self.scalar(value, dtype),
        };
        t.expand_to(shape)
    }
}

impl<'g> Tensor<'g> {
    pub fn id(self) -> ValueId {
        self.id
    }

    pub fn ty(self) -> TensorType {
        self.builder.graph.borrow().nodes[self.id.0].ty.clone()
    }

    pub fn dtype(self) -> DataType {
        self.builder.graph.borrow().nodes[self.id.0].ty.dtype
    }

    pub fn shape(self) -> Shape {
        self.builder.graph.borrow().nodes[self.id.0]
            .ty
            .shape
            .clone()
    }

    /// Number of dims, like `Tensor.dim()`.
    pub fn dim(self) -> usize {
        self.builder.graph.borrow().nodes[self.id.0].ty.rank()
    }

    /// Extent of `dim`, like `Tensor.size(dim)`.
    #[track_caller]
    pub fn size(self, dim: isize) -> Dim {
        let shape = self.shape();
        shape[wrap_dim(dim, shape.len())].clone()
    }

    // Element-wise.

    #[track_caller]
    pub fn exp(self) -> Self {
        self.unary(UnaryOp::Exp)
    }

    #[track_caller]
    pub fn log(self) -> Self {
        self.unary(UnaryOp::Log)
    }

    #[track_caller]
    pub fn sqrt(self) -> Self {
        self.unary(UnaryOp::Sqrt)
    }

    #[track_caller]
    pub fn rsqrt(self) -> Self {
        self.unary(UnaryOp::Rsqrt)
    }

    #[track_caller]
    pub fn sin(self) -> Self {
        self.unary(UnaryOp::Sin)
    }

    #[track_caller]
    pub fn cos(self) -> Self {
        self.unary(UnaryOp::Cos)
    }

    #[track_caller]
    pub fn tanh(self) -> Self {
        self.unary(UnaryOp::Tanh)
    }

    #[track_caller]
    pub fn relu(self) -> Self {
        self.unary(UnaryOp::Relu)
    }

    #[track_caller]
    pub fn pow(self, exponent: impl Into<Operand<'g>>) -> Self {
        self.builder
            .binary("pow", BinaryOp::Pow, self.into(), exponent.into())
    }

    #[track_caller]
    pub fn maximum(self, other: Tensor<'g>) -> Self {
        self.builder
            .binary("maximum", BinaryOp::Maximum, self.into(), other.into())
    }

    #[track_caller]
    pub fn minimum(self, other: Tensor<'g>) -> Self {
        self.builder
            .binary("minimum", BinaryOp::Minimum, self.into(), other.into())
    }

    #[track_caller]
    pub fn eq(self, other: impl Into<Operand<'g>>) -> Self {
        self.builder
            .binary("eq", BinaryOp::Eq, self.into(), other.into())
    }

    #[track_caller]
    pub fn lt(self, other: impl Into<Operand<'g>>) -> Self {
        self.builder
            .binary("lt", BinaryOp::Lt, self.into(), other.into())
    }

    /// `torch.where(condition, self, other)`. Named like tch's binding, since
    /// `where` is a Rust keyword.
    #[track_caller]
    pub fn where_self(self, condition: Tensor<'g>, other: impl Into<Operand<'g>>) -> Self {
        if condition.dtype() != DataType::Bool {
            panic!(
                "where: expected condition to be a boolean tensor, but got a tensor with dtype {:?}",
                condition.dtype()
            );
        }
        let other = other.into();
        let dtype = result_type("where", &[self.into(), other]);
        let shape = broadcast_shapes("where", &self.shape(), &other.shape());
        let shape = broadcast_shapes("where", &condition.shape(), &shape);
        let condition = condition.expand_to(&shape);
        let x = self.builder.operand(self.into(), dtype, &shape);
        let y = self.builder.operand(other, dtype, &shape);
        self.builder.push(Op::Where, &[condition, x, y])
    }

    /// `Tensor.to(dtype)`, which returns the tensor itself if it already has
    /// `dtype`.
    #[track_caller]
    pub fn to(self, dtype: DataType) -> Self {
        if self.dtype() == dtype {
            self
        } else {
            self.builder.push(Op::To { dtype }, &[self])
        }
    }

    #[track_caller]
    pub fn float(self) -> Self {
        self.to(DataType::F32)
    }

    // Reductions. An empty `dim` reduces every dim, as in PyTorch.

    #[track_caller]
    pub fn sum(self, dim: &[isize], keepdim: bool) -> Self {
        if !self.dtype().is_float() {
            panic!(
                "sum: PyTorch sums {:?} into int64, which DataType lacks",
                self.dtype()
            );
        }
        self.reduce(ReduceOp::Sum, self.reduce_dims(dim), keepdim)
    }

    #[track_caller]
    pub fn amax(self, dim: &[isize], keepdim: bool) -> Self {
        self.reduce(ReduceOp::Amax, self.reduce_dims(dim), keepdim)
    }

    #[track_caller]
    pub fn amin(self, dim: &[isize], keepdim: bool) -> Self {
        self.reduce(ReduceOp::Amin, self.reduce_dims(dim), keepdim)
    }

    /// `Tensor.mean`, decomposed like `torch._refs.mean`: a sum in float32
    /// divided by the element count, converted back to the input dtype.
    #[track_caller]
    pub fn mean(self, dim: &[isize], keepdim: bool) -> Self {
        let dtype = self.dtype();
        if !matches!(dtype, DataType::F32 | DataType::F16 | DataType::BF16) {
            panic!("mean: input dtype should be floating point, but got {dtype:?}");
        }
        let dims = self.reduce_dims(dim);
        let shape = self.shape();
        let mut count = 1i64;
        for &d in &dims {
            match &shape[d] {
                Dim::Static(n) => count *= *n as i64,
                Dim::Symbol(name) => panic!("mean: dim {d} has symbolic extent {name}"),
            }
        }
        let total = self.to(DataType::F32).reduce(ReduceOp::Sum, dims, keepdim);
        (total / count).to(dtype)
    }

    // Contractions.

    /// `torch.matmul`, including 1-D arguments and batch broadcasting.
    #[track_caller]
    pub fn matmul(self, other: Tensor<'g>) -> Self {
        let (rank_a, rank_b) = (self.dim(), other.dim());
        if rank_a == 0 || rank_b == 0 {
            panic!(
                "matmul: both arguments to matmul need to be at least 1D, but they are {rank_a}D and {rank_b}D"
            );
        }
        if self.dtype() != other.dtype() {
            panic!(
                "matmul: expected both arguments to have the same dtype, but got {:?} and {:?}",
                self.dtype(),
                other.dtype()
            );
        }
        // A 1-D argument becomes a matrix whose added dim is removed afterwards.
        let a = if rank_a == 1 { self.unsqueeze(0) } else { self };
        let b = if rank_b == 1 {
            other.unsqueeze(-1)
        } else {
            other
        };
        let (shape_a, shape_b) = (a.shape(), b.shape());
        let (batch_a, matrix_a) = shape_a.split_at(shape_a.len() - 2);
        let (batch_b, matrix_b) = shape_b.split_at(shape_b.len() - 2);
        let batch = broadcast_shapes("matmul", batch_a, batch_b);
        let a = a.expand_to(&[&batch[..], matrix_a].concat());
        let b = b.expand_to(&[&batch[..], matrix_b].concat());
        let mut out = self.builder.push(Op::MatMul, &[a, b]);
        if rank_b == 1 {
            out = out.squeeze(-1);
        }
        if rank_a == 1 {
            out = out.squeeze(if rank_b == 1 { -1 } else { -2 });
        }
        out
    }

    // Views and movement.

    /// `Tensor.reshape`, inferring one `-1` entry.
    #[track_caller]
    pub fn reshape(self, shape: impl IntoIterator<Item = impl Into<SizeArg>>) -> Self {
        let shape = infer_size(&self.shape(), &size_args("reshape", shape));
        self.builder.push(Op::Reshape { shape }, &[self])
    }

    /// `Tensor.view`, which is `reshape` for logical values.
    #[track_caller]
    pub fn view(self, shape: impl IntoIterator<Item = impl Into<SizeArg>>) -> Self {
        self.reshape(shape)
    }

    #[track_caller]
    pub fn permute(self, dims: &[isize]) -> Self {
        let rank = self.dim();
        let mut resolved = SmallVec::new();
        for &dim in dims {
            resolved.push(wrap_dim(dim, rank));
        }
        self.builder.push(Op::Permute { dims: resolved }, &[self])
    }

    /// `Tensor.transpose`: swaps two dims.
    #[track_caller]
    pub fn transpose(self, dim0: isize, dim1: isize) -> Self {
        let rank = self.dim();
        let mut dims: SmallVec<[usize; 4]> = (0..rank).collect();
        dims.swap(wrap_dim(dim0, rank), wrap_dim(dim1, rank));
        self.builder.push(Op::Permute { dims }, &[self])
    }

    /// `Tensor.t`: transposes a matrix and returns lower ranks unchanged.
    #[track_caller]
    pub fn t(self) -> Self {
        match self.dim() {
            0 | 1 => self,
            2 => self.transpose(0, 1),
            rank => panic!("t() expects a tensor with <= 2 dimensions, but self is {rank}D"),
        }
    }

    #[track_caller]
    pub fn unsqueeze(self, dim: isize) -> Self {
        let mut shape = self.shape();
        shape.insert(wrap_dim(dim, shape.len() + 1), Dim::Static(1));
        self.builder.push(Op::Reshape { shape }, &[self])
    }

    /// `Tensor.squeeze(dim)`: removes `dim` if its extent is 1. A symbolic
    /// extent counts as not 1.
    #[track_caller]
    pub fn squeeze(self, dim: isize) -> Self {
        let mut shape = self.shape();
        let dim = wrap_dim(dim, shape.len());
        if shape[dim] == Dim::Static(1) {
            shape.remove(dim);
        }
        self.builder.push(Op::Reshape { shape }, &[self])
    }

    /// `Tensor.flatten`: merges dims `start_dim..=end_dim` into one.
    #[track_caller]
    pub fn flatten(self, start_dim: isize, end_dim: isize) -> Self {
        let shape = self.shape();
        let (start, end) = (
            wrap_dim(start_dim, shape.len()),
            wrap_dim(end_dim, shape.len()),
        );
        if start > end {
            panic!("flatten() has invalid args: start_dim cannot come after end_dim");
        }
        if start == end {
            return self;
        }
        let merged = match numel(&shape[start..=end]) {
            Some((factor, symbols)) if symbols.is_empty() => Dim::Static(factor),
            Some((1, symbols)) if symbols.len() == 1 => Dim::Symbol(symbols[0].to_owned()),
            _ => panic!(
                "flatten: dims {start}..={end} of {} do not merge into one dim",
                ShapeDisplay(&shape)
            ),
        };
        let shape: Shape = shape[..start]
            .iter()
            .cloned()
            .chain([merged])
            .chain(shape[end + 1..].iter().cloned())
            .collect();
        self.builder.push(Op::Reshape { shape }, &[self])
    }

    /// `Tensor.unflatten`: splits `dim` into `sizes`, inferring one `-1`.
    #[track_caller]
    pub fn unflatten(
        self,
        dim: isize,
        sizes: impl IntoIterator<Item = impl Into<SizeArg>>,
    ) -> Self {
        let shape = self.shape();
        let dim = wrap_dim(dim, shape.len());
        let mut target: SmallVec<[Option<Dim>; 4]> =
            shape[..dim].iter().cloned().map(Some).collect();
        target.extend(size_args("unflatten", sizes));
        target.extend(shape[dim + 1..].iter().cloned().map(Some));
        let shape = infer_size(&shape, &target);
        self.builder.push(Op::Reshape { shape }, &[self])
    }

    /// `Tensor.expand`, where `-1` keeps a dim's extent.
    #[track_caller]
    pub fn expand(self, sizes: impl IntoIterator<Item = impl Into<SizeArg>>) -> Self {
        let shape = self.shape();
        let sizes = size_args("expand", sizes);
        if sizes.len() < shape.len() {
            panic!(
                "expand: the number of sizes provided ({}) must be greater or equal to the number of dimensions in the tensor ({})",
                sizes.len(),
                shape.len()
            );
        }
        let lead = sizes.len() - shape.len();
        let mut size = Shape::new();
        for (i, entry) in sizes.into_iter().enumerate() {
            size.push(match entry {
                Some(dim) => dim,
                None if i >= lead => shape[i - lead].clone(),
                None => panic!(
                    "expand: the expanded size of the tensor (-1) isn't allowed in a leading, non-existing dimension {i}"
                ),
            });
        }
        self.builder.push(Op::Expand { size }, &[self])
    }

    #[track_caller]
    pub fn expand_as(self, other: Tensor<'g>) -> Self {
        self.expand(other.shape())
    }

    /// `self[..., range]` on `dim` with a step, like Python slicing: negative
    /// bounds count from the end and bounds are clamped to the extent.
    #[track_caller]
    pub fn slice(self, dim: isize, range: impl RangeBounds<i64>, step: usize) -> Self {
        let dim = wrap_dim(dim, self.dim());
        let size = match self.shape()[dim] {
            Dim::Static(n) => n as i64,
            Dim::Symbol(ref name) => panic!("slice: dim {dim} has symbolic extent {name}"),
        };
        if step == 0 {
            panic!("slice step must be positive");
        }
        let resolve = |i: i64| (if i < 0 { i + size } else { i }).clamp(0, size);
        let start = match range.start_bound() {
            Bound::Included(&i) => resolve(i),
            Bound::Excluded(&i) => resolve(i) + 1,
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&i) => resolve(i) + 1,
            Bound::Excluded(&i) => resolve(i),
            Bound::Unbounded => size,
        };
        let start = start.min(size) as usize;
        let end = (end.min(size) as usize).max(start);
        self.builder.push(
            Op::Slice {
                dim,
                start,
                end,
                step,
            },
            &[self],
        )
    }

    /// `self[indices]` with index tensors, named like tch's binding of
    /// `aten::index`: entry `i` indexes dim `i`, and `None` or a missing
    /// trailing entry is a full slice. Index tensors broadcast to one shape.
    #[track_caller]
    pub fn index(self, indices: &[Option<Tensor<'g>>]) -> Self {
        if indices.len() > self.dim() {
            panic!(
                "too many indices for tensor of dimension {} (got {})",
                self.dim(),
                indices.len()
            );
        }
        let mut dims: SmallVec<[usize; 4]> = SmallVec::new();
        let mut shape = Shape::new();
        for (dim, index) in indices.iter().enumerate() {
            if let Some(index) = index {
                dims.push(dim);
                shape = broadcast_shapes("index", &shape, &index.shape());
            }
        }
        let mut inputs: SmallVec<[Tensor<'g>; 4]> = SmallVec::new();
        inputs.push(self);
        for index in indices.iter().flatten() {
            inputs.push(index.expand_to(&shape));
        }
        self.builder.push(Op::Index { dims }, &inputs)
    }

    /// `Tensor.narrow`: `length` entries of `dim` from `start`.
    #[track_caller]
    pub fn narrow(self, dim: isize, start: i64, length: usize) -> Self {
        let d = wrap_dim(dim, self.dim());
        let size = match self.shape()[d] {
            Dim::Static(n) => n as i64,
            Dim::Symbol(ref name) => panic!("narrow: dim {d} has symbolic extent {name}"),
        };
        let start = if start < 0 { start + size } else { start };
        let end = start + length as i64;
        if start < 0 || end > size {
            panic!("narrow: start ({start}) + length ({length}) exceeds dimension size ({size}).");
        }
        self.slice(dim, start..end, 1)
    }

    /// `Tensor.contiguous`. Values have no layout, so this is the tensor itself.
    pub fn contiguous(self) -> Self {
        self
    }

    #[track_caller]
    pub(super) fn unary(self, op: UnaryOp) -> Self {
        // PyTorch computes floating-point functions of integer tensors in
        // float32.
        let x = match op {
            UnaryOp::Neg | UnaryOp::Relu | UnaryOp::Silu | UnaryOp::Gelu { .. } => self,
            _ if !self.dtype().is_float() => self.to(DataType::F32),
            _ => self,
        };
        self.builder.push(Op::Unary(op), &[x])
    }

    #[track_caller]
    fn reduce(self, op: ReduceOp, dim: SmallVec<[usize; 4]>, keepdim: bool) -> Self {
        self.builder.push(Op::Reduce { op, dim, keepdim }, &[self])
    }

    #[track_caller]
    fn reduce_dims(self, dim: &[isize]) -> SmallVec<[usize; 4]> {
        let rank = self.dim();
        let mut dims: SmallVec<[usize; 4]> = SmallVec::new();
        if dim.is_empty() {
            dims.extend(0..rank);
        }
        for &d in dim {
            dims.push(wrap_dim(d, rank));
        }
        dims.sort_unstable();
        for pair in dims.windows(2) {
            if pair[0] == pair[1] {
                panic!("dim {} appears multiple times in the list of dims", pair[0]);
            }
        }
        dims
    }

    /// Expands to `shape` unless the tensor already has it.
    #[track_caller]
    fn expand_to(self, shape: &[Dim]) -> Self {
        if self.shape().as_slice() == shape {
            self
        } else {
            self.builder
                .push(Op::Expand { size: shape.into() }, &[self])
        }
    }
}

/// `torch.cat`: joins tensors along `dim`, promoting them to one dtype.
#[track_caller]
pub fn cat<'g>(tensors: &[Tensor<'g>], dim: isize) -> Tensor<'g> {
    let Some(&first) = tensors.first() else {
        panic!("cat: expected a non-empty list of Tensors");
    };
    let mut operands: SmallVec<[Operand<'g>; 4]> = SmallVec::new();
    for &t in tensors {
        operands.push(t.into());
    }
    let dtype = result_type("cat", &operands);
    let dim = wrap_dim(dim, first.dim());
    let mut inputs: SmallVec<[Tensor<'g>; 4]> = SmallVec::new();
    for &t in tensors {
        inputs.push(t.to(dtype));
    }
    first.builder.push(Op::Cat { dim }, &inputs)
}

impl fmt::Debug for Tensor<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor(%{}: {})", self.id.0, self.ty())
    }
}

impl<'g> Neg for Tensor<'g> {
    type Output = Tensor<'g>;

    #[track_caller]
    fn neg(self) -> Tensor<'g> {
        self.unary(UnaryOp::Neg)
    }
}

/// `a + b` and friends for tensors and Python numbers on either side. Numbers
/// are `i64` and `f64`, as in Python; a second integer or float type would
/// leave the type of a literal such as `x + 1` ambiguous.
macro_rules! binary_operators {
    ($($trait:ident $method:ident $op:ident;)*) => {$(
        impl<'g> $trait for Tensor<'g> {
            type Output = Tensor<'g>;

            #[track_caller]
            fn $method(self, rhs: Tensor<'g>) -> Tensor<'g> {
                self.builder
                    .binary(stringify!($method), BinaryOp::$op, self.into(), rhs.into())
            }
        }
        binary_operators!(@numbers $trait $method $op: f64 i64);
    )*};
    (@numbers $trait:ident $method:ident $op:ident: $($number:ty)*) => {$(
        impl<'g> $trait<$number> for Tensor<'g> {
            type Output = Tensor<'g>;

            #[track_caller]
            fn $method(self, rhs: $number) -> Tensor<'g> {
                self.builder
                    .binary(stringify!($method), BinaryOp::$op, self.into(), rhs.into())
            }
        }

        impl<'g> $trait<Tensor<'g>> for $number {
            type Output = Tensor<'g>;

            #[track_caller]
            fn $method(self, rhs: Tensor<'g>) -> Tensor<'g> {
                rhs.builder
                    .binary(stringify!($method), BinaryOp::$op, self.into(), rhs.into())
            }
        }
    )*};
}

binary_operators! {
    Add add Add;
    Sub sub Sub;
    Mul mul Mul;
    Div div Div;
}

impl<'g> From<Tensor<'g>> for Operand<'g> {
    fn from(t: Tensor<'g>) -> Self {
        Operand::Tensor(t)
    }
}

impl From<Scalar> for Operand<'_> {
    fn from(value: Scalar) -> Self {
        Operand::Scalar(value)
    }
}

macro_rules! number_conversions {
    ($($number:ty => $variant:ident;)*) => {$(
        impl From<$number> for Scalar {
            fn from(value: $number) -> Self {
                Scalar::$variant(value.into())
            }
        }

        impl From<$number> for Operand<'_> {
            fn from(value: $number) -> Self {
                Operand::Scalar(value.into())
            }
        }
    )*};
}

number_conversions! {
    bool => Bool;
    i32 => Int;
    i64 => Int;
    f32 => Float;
    f64 => Float;
}

impl From<i32> for SizeArg {
    fn from(n: i32) -> Self {
        SizeArg::Int(n.into())
    }
}

impl From<i64> for SizeArg {
    fn from(n: i64) -> Self {
        SizeArg::Int(n)
    }
}

impl From<usize> for SizeArg {
    fn from(n: usize) -> Self {
        SizeArg::Dim(Dim::Static(n))
    }
}

impl From<&str> for SizeArg {
    fn from(name: &str) -> Self {
        SizeArg::Dim(Dim::from(name))
    }
}

impl From<Dim> for SizeArg {
    fn from(dim: Dim) -> Self {
        SizeArg::Dim(dim)
    }
}

impl From<&Dim> for SizeArg {
    fn from(dim: &Dim) -> Self {
        SizeArg::Dim(dim.clone())
    }
}

impl Operand<'_> {
    fn shape(&self) -> Shape {
        match self {
            Operand::Tensor(t) => t.shape(),
            Operand::Scalar(_) => Shape::new(),
        }
    }
}

/// Resolves a PyTorch dim, which may count from the end, against `rank`.
#[track_caller]
fn wrap_dim(dim: isize, rank: usize) -> usize {
    let rank = rank as isize;
    if dim < -rank || dim >= rank {
        panic!(
            "Dimension out of range (expected to be in range of [{}, {}], but got {dim})",
            -rank,
            rank - 1
        );
    }
    (if dim < 0 { dim + rank } else { dim }) as usize
}

/// Resolves size-list entries to dims, with `None` for `-1`.
#[track_caller]
fn size_args(
    name: &str,
    args: impl IntoIterator<Item = impl Into<SizeArg>>,
) -> SmallVec<[Option<Dim>; 4]> {
    let mut sizes = SmallVec::new();
    for arg in args {
        sizes.push(match arg.into() {
            SizeArg::Dim(dim) => Some(dim),
            SizeArg::Int(-1) => None,
            SizeArg::Int(n) => match usize::try_from(n) {
                Ok(n) => Some(Dim::Static(n)),
                Err(_) => panic!("{name}: invalid size {n}"),
            },
        });
    }
    sizes
}

/// Resolves a size list that must spell out every dim.
#[track_caller]
fn declared_shape(name: &str, shape: impl IntoIterator<Item = impl Into<SizeArg>>) -> Shape {
    let mut dims = Shape::new();
    for size in size_args(name, shape) {
        match size {
            Some(dim) => dims.push(dim),
            None => panic!("{name}: a declared shape cannot contain -1"),
        }
    }
    dims
}

/// Fills in the `-1` of `target`, which must keep the element count of
/// `input`. Like PyTorch, at most one entry may be `-1`.
#[track_caller]
fn infer_size(input: &[Dim], target: &[Option<Dim>]) -> Shape {
    let mut known = Shape::new();
    let mut hole = None;
    for (i, size) in target.iter().enumerate() {
        match size {
            Some(dim) => known.push(dim.clone()),
            None if hole.is_none() => hole = Some(i),
            None => panic!("reshape: only one dimension can be inferred"),
        }
    }
    let Some(hole) = hole else {
        return known;
    };
    // `#[track_caller]` does not reach into closures, so panics stay in this
    // body to report the caller's line.
    let Some(inferred) = quotient_dim(input, &known) else {
        panic!(
            "reshape: shape {} is invalid for input of shape {}",
            SizeListDisplay(target),
            ShapeDisplay(input)
        );
    };
    known.insert(hole, inferred);
    known
}

/// The one dim that, multiplied by the extents of `known`, gives the element
/// count of `input`.
fn quotient_dim(input: &[Dim], known: &[Dim]) -> Option<Dim> {
    let (total, mut rest) = numel(input)?;
    let (factor, symbols) = numel(known)?;
    if factor == 0 || total % factor != 0 {
        return None;
    }
    for symbol in symbols {
        let i = rest.iter().position(|s| *s == symbol)?;
        rest.remove(i);
    }
    match (total / factor, rest.as_slice()) {
        (n, []) => Some(Dim::Static(n)),
        (1, [name]) => Some(Dim::Symbol((*name).to_owned())),
        _ => None,
    }
}

/// Formats a size list with `-1` entries, like `[-1, 32, 128]`.
struct SizeListDisplay<'a>(&'a [Option<Dim>]);

impl fmt::Display for SizeListDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        for (i, size) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            match size {
                Some(dim) => write!(f, "{dim}")?,
                None => f.write_str("-1")?,
            }
        }
        f.write_str("]")
    }
}

/// Numpy-style broadcasting: shapes align from the right and an extent of 1
/// stretches to match. A symbolic extent only matches itself or 1.
#[track_caller]
fn broadcast_shapes(name: &str, a: &[Dim], b: &[Dim]) -> Shape {
    let rank = a.len().max(b.len());
    let one = Dim::Static(1);
    let mut shape = Shape::new();
    for i in 0..rank {
        let x = (i + a.len()).checked_sub(rank).map_or(&one, |j| &a[j]);
        let y = (i + b.len()).checked_sub(rank).map_or(&one, |j| &b[j]);
        shape.push(if x == y || *y == one {
            x.clone()
        } else if *x == one {
            y.clone()
        } else {
            panic!(
                "{name}: shapes {} and {} are not broadcastable",
                ShapeDisplay(a),
                ShapeDisplay(b)
            )
        });
    }
    shape
}

/// A dtype during PyTorch type promotion, which may be the int64 that Python
/// integers default to and `DataType` lacks.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Promoted {
    Dtype(DataType),
    Int64,
}

/// `torch.result_type` of tensors and Python numbers.
#[track_caller]
fn result_type(name: &str, operands: &[Operand<'_>]) -> DataType {
    // Tensors with dims outrank zero-dim tensors, which outrank numbers,
    // unless the lower class holds a higher category: bool < integer < float.
    let mut dimensioned = None;
    let mut zero_dim = None;
    let mut numbers = None;
    for operand in operands {
        match *operand {
            Operand::Tensor(t) => {
                let class = if t.dim() > 0 {
                    &mut dimensioned
                } else {
                    &mut zero_dim
                };
                *class = Some(match *class {
                    None => t.dtype(),
                    Some(dtype) => promote_types(name, dtype, t.dtype()),
                });
            }
            Operand::Scalar(value) => {
                // Bool < int64 < the default float dtype.
                let dtype = match value {
                    Scalar::Bool(_) => Promoted::Dtype(DataType::Bool),
                    Scalar::Int(_) => Promoted::Int64,
                    Scalar::Float(_) => Promoted::Dtype(DataType::F32),
                };
                numbers = Some(match (numbers, dtype) {
                    (None, dtype) | (Some(Promoted::Dtype(DataType::Bool)), dtype) => dtype,
                    (Some(prev), Promoted::Dtype(DataType::Bool)) => prev,
                    (Some(prev), Promoted::Int64) => prev,
                    (Some(_), float) => float,
                });
            }
        }
    }
    let lower = combine_categories(name, zero_dim, numbers);
    match combine_categories(name, dimensioned, lower) {
        Some(Promoted::Dtype(dtype)) => dtype,
        Some(Promoted::Int64) => {
            panic!("{name}: PyTorch computes this in int64, which DataType lacks")
        }
        None => panic!("{name}: no operands"),
    }
}

/// PyTorch's `combine_categories`: `higher` wins unless `lower` holds a
/// higher category.
#[track_caller]
fn combine_categories(
    name: &str,
    higher: Option<DataType>,
    lower: Option<Promoted>,
) -> Option<Promoted> {
    let Some(higher) = higher else {
        return lower;
    };
    match lower {
        _ if higher.is_float() => Some(Promoted::Dtype(higher)),
        Some(Promoted::Dtype(lower)) if higher == DataType::Bool || lower.is_float() => {
            Some(Promoted::Dtype(promote_types(name, higher, lower)))
        }
        Some(Promoted::Int64) if higher == DataType::Bool => Some(Promoted::Int64),
        _ => Some(Promoted::Dtype(higher)),
    }
}

/// `torch.promote_types`, panicking where PyTorch errors or the result is not
/// a `DataType`.
#[track_caller]
fn promote_types(name: &str, a: DataType, b: DataType) -> DataType {
    use DataType::*;
    let promoted = if a == b {
        Some(a)
    } else if matches!(a, F8E4M3 | F8E5M2) || matches!(b, F8E4M3 | F8E5M2) {
        None
    } else if a == U32 || b == U32 {
        // PyTorch promotes uint32 only with floating types.
        [a, b].into_iter().find(|t| t.is_float())
    } else {
        match (a, b) {
            (Bool, t) | (t, Bool) => Some(t),
            (F16, BF16) | (BF16, F16) => Some(F32),
            (x, y) if x.is_float() && y.is_float() => Some(F32),
            (x, _) if x.is_float() => Some(x),
            (_, y) if y.is_float() => Some(y),
            (I32, _) | (_, I32) => Some(I32),
            // uint8 with int8 promotes to int16.
            _ => None,
        }
    };
    match promoted {
        Some(dtype) => dtype,
        None => panic!("{name}: PyTorch has no DataType promoting {a:?} and {b:?}"),
    }
}

/// Encodes `value` as one element of `dtype`, converting like
/// `torch.tensor(value, dtype=dtype)`.
#[track_caller]
fn scalar_bytes(value: Scalar, dtype: DataType) -> Vec<u8> {
    let float = match value {
        Scalar::Bool(b) => f64::from(u8::from(b)),
        Scalar::Int(i) => i as f64,
        Scalar::Float(x) => x,
    };
    let int = match value {
        Scalar::Bool(b) => Some(i64::from(b)),
        Scalar::Int(i) => Some(i),
        Scalar::Float(x) if x.is_finite() => Some(x.trunc() as i64),
        Scalar::Float(_) => None,
    };
    let bytes = match dtype {
        DataType::F32 => Some((float as f32).to_le_bytes().to_vec()),
        // PyTorch narrows a double to these types through float.
        DataType::F16 => Some(f16::from_f32(float as f32).to_le_bytes().to_vec()),
        DataType::BF16 => Some(bf16::from_f32(float as f32).to_le_bytes().to_vec()),
        DataType::F8E4M3 => Some(vec![Fp8E4m3::write_f64(f64::from(float as f32)).0]),
        DataType::F8E5M2 => Some(vec![Fp8E5m2::write_f64(f64::from(float as f32)).0]),
        DataType::Bool => Some(vec![u8::from(float != 0.0)]),
        DataType::I32 => int
            .and_then(|v| i32::try_from(v).ok())
            .map(|v| v.to_le_bytes().to_vec()),
        DataType::I8 => int
            .and_then(|v| i8::try_from(v).ok())
            .map(|v| v.to_le_bytes().to_vec()),
        DataType::U8 => int.and_then(|v| u8::try_from(v).ok()).map(|v| vec![v]),
        DataType::U32 => int
            .and_then(|v| u32::try_from(v).ok())
            .map(|v| v.to_le_bytes().to_vec()),
    };
    match bytes {
        Some(bytes) => bytes,
        None => panic!("value {value:?} cannot be converted to type {dtype:?} without overflow"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::functional as F;
    use DataType::*;

    /// One line per node: `%id = op(inputs) : type`.
    fn dump(graph: &Graph) -> Vec<String> {
        graph
            .nodes
            .iter()
            .map(|node| {
                let op = match &node.op {
                    Op::Input { name } | Op::Parameter { name, .. } => name.clone(),
                    Op::Unary(op) => format!("{op:?}"),
                    Op::Binary(op) => format!("{op:?}"),
                    Op::Reduce { op, dim, keepdim } => format!("{op:?}{dim:?}keepdim={keepdim}"),
                    Op::To { dtype } => format!("To {dtype:?}"),
                    op => format!("{op:?}")
                        .split([' ', '('])
                        .next()
                        .unwrap()
                        .to_owned(),
                };
                let inputs: Vec<_> = node.inputs.iter().map(|i| format!("%{}", i.0)).collect();
                format!("%{} = {op}({}) : {}", node.id.0, inputs.join(", "), node.ty)
            })
            .collect()
    }

    fn rms_norm<'g>(hidden_states: Tensor<'g>, weight: Tensor<'g>, eps: f64) -> Tensor<'g> {
        let input_dtype = hidden_states.dtype();
        let hidden_states = hidden_states.to(F32);
        let variance = hidden_states.pow(2).mean(&[-1], true);
        let hidden_states = hidden_states * (variance + eps).rsqrt();
        weight * hidden_states.to(input_dtype)
    }

    #[test]
    fn rms_norm_records_explicit_ops() {
        let b = GraphBuilder::new();
        let x = b.input("x", BF16, [SizeArg::from("N"), 2560.into()]);
        let weight = b.param("weight", BF16, [2560]);
        b.output(rms_norm(x, weight, 1e-6));
        let graph = b.into_graph();
        assert_eq!(
            dump(&graph),
            [
                "%0 = x() : BF16[N, 2560]",
                "%1 = weight() : BF16[2560]",
                "%2 = To F32(%0) : F32[N, 2560]",
                "%3 = Constant() : F32[]",
                "%4 = Expand(%3) : F32[N, 2560]",
                "%5 = Pow(%2, %4) : F32[N, 2560]",
                "%6 = Sum[1]keepdim=true(%5) : F32[N, 1]",
                "%7 = Constant() : F32[]",
                "%8 = Expand(%7) : F32[N, 1]",
                "%9 = Div(%6, %8) : F32[N, 1]",
                "%10 = Constant() : F32[]",
                "%11 = Expand(%10) : F32[N, 1]",
                "%12 = Add(%9, %11) : F32[N, 1]",
                "%13 = Rsqrt(%12) : F32[N, 1]",
                "%14 = Expand(%13) : F32[N, 2560]",
                "%15 = Mul(%2, %14) : F32[N, 2560]",
                "%16 = To BF16(%15) : BF16[N, 2560]",
                "%17 = Expand(%1) : BF16[N, 2560]",
                "%18 = Mul(%17, %16) : BF16[N, 2560]",
            ]
        );
        assert_eq!(graph.outputs, [ValueId(18)]);
        assert_eq!(graph.nodes[2].users.as_slice(), [ValueId(5), ValueId(15)]);
        let Op::Constant { bytes } = &graph.nodes[10].op else {
            panic!("expected eps");
        };
        assert_eq!(bytes.as_slice(), 1e-6f32.to_le_bytes());
    }

    #[test]
    fn number_on_half_tensor_computes_in_f32() {
        let b = GraphBuilder::new();
        let x = b.input("x", BF16, [4]);
        let _ = x * 0.5;
        let _ = x.lt(0.5);
        assert_eq!(
            dump(&b.into_graph())[1..],
            [
                "%1 = To F32(%0) : F32[4]",
                "%2 = Constant() : F32[]",
                "%3 = Expand(%2) : F32[4]",
                "%4 = Mul(%1, %3) : F32[4]",
                "%5 = To BF16(%4) : BF16[4]",
                "%6 = To F32(%0) : F32[4]",
                "%7 = Constant() : F32[]",
                "%8 = Expand(%7) : F32[4]",
                "%9 = Lt(%6, %8) : Bool[4]",
            ]
        );
    }

    #[test]
    fn promotion_follows_torch() {
        let b = GraphBuilder::new();
        let h = b.input("h", BF16, [4]);
        let f = b.input("f", F32, [4]);
        let i = b.input("i", I32, [4]);
        let flag = b.input("flag", Bool, [4]);
        assert_eq!((h + f).dtype(), F32);
        assert_eq!((i + 1).dtype(), I32);
        assert_eq!((i * 1.5).dtype(), F32);
        assert_eq!((i / 2).dtype(), F32);
        assert_eq!((flag + h).dtype(), BF16);
        assert_eq!(i.sqrt().dtype(), F32);
        assert_eq!(cat(&[h, f], 0).ty().to_string(), "F32[8]");
        assert_eq!(h.where_self(flag, 0.0).dtype(), BF16);
    }

    #[test]
    fn matmul_follows_torch_matmul() {
        let b = GraphBuilder::new();
        let x = b.input("x", BF16, [2, 3, 4]);
        let w = b.param("w", BF16, [5, 4]);
        let v = b.input("v", BF16, [4]);
        assert_eq!(F::linear(x, w, None).ty().to_string(), "BF16[2, 3, 5]");
        assert_eq!(x.matmul(v).ty().to_string(), "BF16[2, 3]");
        assert_eq!(v.matmul(v).ty().to_string(), "BF16[]");
    }

    #[test]
    fn views_follow_torch() {
        let b = GraphBuilder::new();
        let q = b.input("q", BF16, [SizeArg::from("N"), 4096.into()]);
        let heads = q.reshape([-1, 32, 128]);
        assert_eq!(heads.ty().to_string(), "BF16[N, 32, 128]");
        assert_eq!(heads.flatten(-2, -1).ty().to_string(), "BF16[N, 4096]");
        assert_eq!(
            q.unflatten(-1, [32, -1]).ty().to_string(),
            "BF16[N, 32, 128]"
        );
        assert_eq!(heads.transpose(0, 1).ty().to_string(), "BF16[32, N, 128]");
        assert_eq!(heads.slice(-1, ..64, 1).ty().to_string(), "BF16[N, 32, 64]");
        assert_eq!(heads.slice(-1, 64.., 1).ty().to_string(), "BF16[N, 32, 64]");
        assert_eq!(heads.slice(-1, .., 2).ty().to_string(), "BF16[N, 32, 64]");
        assert_eq!(
            heads.narrow(-1, -32, 32).ty().to_string(),
            "BF16[N, 32, 32]"
        );
        let cos = b.input("cos", BF16, [SizeArg::from("N"), 128.into()]);
        assert_eq!(cos.unsqueeze(1).ty().to_string(), "BF16[N, 1, 128]");
        assert_eq!(
            cos.unsqueeze(1).expand([-1, 32, -1]).ty().to_string(),
            "BF16[N, 32, 128]"
        );
        assert_eq!(
            cat(&[heads, -heads], -1).ty().to_string(),
            "BF16[N, 32, 256]"
        );
    }

    #[test]
    #[should_panic(expected = "mul: shapes [N, 2560] and [N, 4096] are not broadcastable")]
    fn mismatched_shapes_panic() {
        let b = GraphBuilder::new();
        let x = b.input("x", F32, [SizeArg::from("N"), 2560.into()]);
        let y = b.input("y", F32, [SizeArg::from("N"), 4096.into()]);
        let _ = x * y;
    }

    #[test]
    #[should_panic(expected = "reshape: only one dimension can be inferred")]
    fn two_holes_panic() {
        let b = GraphBuilder::new();
        let _ = b.input("x", F32, [8]).reshape([-1, -1]);
    }

    #[test]
    #[should_panic(expected = "MatMul takes [..., M, K] and [..., K, N] of one dtype")]
    fn contraction_mismatch_panics() {
        let b = GraphBuilder::new();
        let x = b.input("x", F32, [2, 3]);
        let _ = x.matmul(x);
    }

    #[test]
    #[should_panic(expected = "belongs to another graph")]
    fn tensors_stay_in_their_graph() {
        let (a, b) = (GraphBuilder::new(), GraphBuilder::new());
        let _ = a.input("x", F32, [2]) + b.input("y", F32, [2]);
    }

    #[test]
    fn embedding_and_softmax_follow_torch() {
        let b = GraphBuilder::new();
        let ids = b.input("ids", I32, ["N"]);
        let weight = b.param("weight", BF16, [100, 8]);
        let x = F::embedding(ids, weight);
        assert_eq!(x.ty().to_string(), "BF16[N, 8]");
        let first = 3;
        let probs = F::softmax(x, -1, Some(F32)).to(BF16);
        assert_eq!(probs.ty().to_string(), "BF16[N, 8]");
        let graph = b.into_graph();
        assert_eq!(
            dump(&graph)[first..],
            [
                "%3 = To F32(%2) : F32[N, 8]",
                "%4 = Amax[1]keepdim=true(%3) : F32[N, 1]",
                "%5 = Expand(%4) : F32[N, 8]",
                "%6 = Sub(%3, %5) : F32[N, 8]",
                "%7 = Exp(%6) : F32[N, 8]",
                "%8 = Sum[1]keepdim=true(%7) : F32[N, 1]",
                "%9 = Expand(%8) : F32[N, 8]",
                "%10 = Div(%7, %9) : F32[N, 8]",
                "%11 = To BF16(%10) : BF16[N, 8]",
            ]
        );
    }

    #[test]
    fn tensor_records_a_flat_constant() {
        let b = GraphBuilder::new();
        let t = b.tensor(&[1.0f32, 0.5], F32);
        assert_eq!(t.ty().to_string(), "F32[2]");
        let graph = b.into_graph();
        let Op::Constant { bytes } = &graph.nodes[0].op else {
            panic!("expected a constant");
        };
        assert_eq!(
            bytes[..],
            [1.0f32.to_le_bytes(), 0.5f32.to_le_bytes()].concat()
        );
    }
}
