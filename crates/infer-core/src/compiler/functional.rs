//! `torch.nn.functional` operations on builder tensors.

use super::builder::Tensor;
use super::{DataType, GeluApproximate, UnaryOp};

/// `F.linear`: `input @ weight.T`, plus `bias` if given.
#[track_caller]
pub fn linear<'g>(input: Tensor<'g>, weight: Tensor<'g>, bias: Option<Tensor<'g>>) -> Tensor<'g> {
    let output = input.matmul(weight.t());
    match bias {
        Some(bias) => output + bias,
        None => output,
    }
}

#[track_caller]
pub fn relu(input: Tensor<'_>) -> Tensor<'_> {
    input.relu()
}

#[track_caller]
pub fn silu(input: Tensor<'_>) -> Tensor<'_> {
    input.unary(UnaryOp::Silu)
}

#[track_caller]
pub fn gelu(input: Tensor<'_>, approximate: GeluApproximate) -> Tensor<'_> {
    input.unary(UnaryOp::Gelu { approximate })
}

/// `F.embedding`: the rows of `weight` at the indices `input`, i.e.
/// `weight[input]`.
#[track_caller]
pub fn embedding<'g>(input: Tensor<'g>, weight: Tensor<'g>) -> Tensor<'g> {
    if weight.dim() != 2 {
        panic!("embedding: 'weight' must be 2-D");
    }
    weight.index(&[Some(input)])
}

/// `F.softmax` along `dim`, converting the input to `dtype` first if given.
/// Decomposed like `torch._decomp`: the exponentials of `x - amax(x)` divided
/// by their sum, computed in float32 for half-precision inputs.
#[track_caller]
pub fn softmax(input: Tensor<'_>, dim: isize, dtype: Option<DataType>) -> Tensor<'_> {
    let x = match dtype {
        Some(dtype) => input.to(dtype),
        None => input,
    };
    let result_dtype = x.dtype();
    let x = match result_dtype {
        DataType::F32 => x,
        DataType::F16 | DataType::BF16 => x.to(DataType::F32),
        dtype => panic!("softmax: input dtype should be floating point, but got {dtype:?}"),
    };
    let unnormalized = (x - x.amax(&[dim], true)).exp();
    let result = unnormalized / unnormalized.sum(&[dim], true);
    result.to(result_dtype)
}
