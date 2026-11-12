//! Device-independent compiler IR. Execution and physical memory planning
//! are separate from these logical graph definitions.

pub mod builder;
pub mod functional;
pub mod graph;
pub mod infer;
pub mod node;
pub mod op;
pub mod shape;
pub mod tensor_type;

// Share the runtime dtype enum with the compiler IR.
pub use crate::types::DataType;
pub use builder::{GraphBuilder, Operand, Scalar, SizeArg, Tensor, cat};
pub use graph::Graph;
pub use infer::{TypeError, infer_type};
pub use node::{Node, ValueId};
pub use op::{
    AttentionMask, BinaryOp, FusionKind, GeluApproximate, Op, ReduceOp, ScatterReduce, UnaryOp,
};
pub use shape::Dim;
pub use tensor_type::TensorType;
