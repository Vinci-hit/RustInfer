//! Result types of IR operations.
//!
//! The rules read the IR as explicit: where PyTorch would broadcast or
//! promote, inputs already share a shape and dtype, and dims are non-negative
//! and listed in ascending order. The builder applies PyTorch's conversions
//! before it records a node; passes can use the same rules to check the
//! graphs they produce.

use std::fmt;

use super::shape::{ShapeDisplay, numel};
use super::{BinaryOp, DataType, Dim, Op, ReduceOp, TensorType, UnaryOp};

/// Why an operation rejects its input types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeError(pub String);

impl fmt::Display for TypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TypeError {}

macro_rules! bail {
    ($($arg:tt)*) => {
        return Err(TypeError(format!($($arg)*)))
    };
}

/// Returns the type of the result of `op` on inputs of types `inputs`.
///
/// Source operations declare their type instead and are rejected.
pub fn infer_type(op: &Op, inputs: &[&TensorType]) -> Result<TensorType, TypeError> {
    match op {
        Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. } => {
            bail!("source operations declare their own type")
        }
        Op::Unary(op) => unary(*op, inputs),
        Op::Binary(op) => binary(*op, inputs),
        Op::Where => where_(inputs),
        Op::To { dtype } => {
            let [x] = arity("To", inputs)?;
            Ok(TensorType {
                dtype: *dtype,
                shape: x.shape.clone(),
            })
        }
        Op::Reduce { op, dim, keepdim } => reduce(*op, dim, *keepdim, inputs),
        Op::MatMul => matmul(inputs),
        Op::Reshape { shape } => reshape(shape, inputs),
        Op::Permute { dims } => permute(dims, inputs),
        Op::Slice {
            dim,
            start,
            end,
            step,
        } => slice(*dim, *start, *end, *step, inputs),
        Op::Cat { dim } => cat(*dim, inputs),
        Op::Expand { size } => expand(size, inputs),
        Op::Convolution { .. } => bail!("Convolution has no type rule yet"),
        Op::PagedAttention { .. } => bail!("PagedAttention has no type rule yet"),
        Op::Index { dims } => index(dims, inputs),
        Op::IndexPut { .. } => bail!("IndexPut has no type rule yet"),
        Op::Gather { .. } => bail!("Gather has no type rule yet"),
        Op::Scatter { .. } => bail!("Scatter has no type rule yet"),
        Op::Fused { .. } => bail!("Fused has no type rule yet"),
    }
}

fn arity<'a, const N: usize>(
    op: &str,
    inputs: &[&'a TensorType],
) -> Result<[&'a TensorType; N], TypeError> {
    inputs
        .try_into()
        .map_err(|_| TypeError(format!("{op} takes {N} inputs, got {}", inputs.len())))
}

fn is_fp8(dtype: DataType) -> bool {
    matches!(dtype, DataType::F8E4M3 | DataType::F8E5M2)
}

/// Float dtypes PyTorch computes in, unlike the storage-only float8 types.
fn is_arithmetic_float(dtype: DataType) -> bool {
    matches!(dtype, DataType::F32 | DataType::F16 | DataType::BF16)
}

/// Checks that `dims` are ascending dims of `x`.
fn check_dims(op: &str, dims: &[usize], x: &TensorType) -> Result<(), TypeError> {
    let ascending = dims.windows(2).all(|pair| pair[0] < pair[1]);
    if !ascending || dims.last().is_some_and(|&dim| dim >= x.rank()) {
        bail!("{op} dims {dims:?} are not ascending dims of {x}");
    }
    Ok(())
}

fn unary(op: UnaryOp, inputs: &[&TensorType]) -> Result<TensorType, TypeError> {
    let [x] = arity("Unary", inputs)?;
    let accepted = match op {
        UnaryOp::Neg | UnaryOp::Relu => x.dtype != DataType::Bool && !is_fp8(x.dtype),
        _ => is_arithmetic_float(x.dtype),
    };
    if !accepted {
        bail!("{op:?} does not take {x}");
    }
    Ok(x.clone())
}

fn binary(op: BinaryOp, inputs: &[&TensorType]) -> Result<TensorType, TypeError> {
    let [a, b] = arity("Binary", inputs)?;
    if a != b {
        bail!("{op:?} takes inputs of one type, got {a} and {b}");
    }
    let accepted = match op {
        BinaryOp::Add
        | BinaryOp::Mul
        | BinaryOp::Maximum
        | BinaryOp::Minimum
        | BinaryOp::Eq
        | BinaryOp::Lt => !is_fp8(a.dtype),
        BinaryOp::Sub | BinaryOp::Pow => a.dtype != DataType::Bool && !is_fp8(a.dtype),
        BinaryOp::Div => is_arithmetic_float(a.dtype),
    };
    if !accepted {
        bail!("{op:?} does not take {a}");
    }
    let dtype = match op {
        BinaryOp::Eq | BinaryOp::Lt => DataType::Bool,
        _ => a.dtype,
    };
    Ok(TensorType {
        dtype,
        shape: a.shape.clone(),
    })
}

fn where_(inputs: &[&TensorType]) -> Result<TensorType, TypeError> {
    let [condition, x, y] = arity("Where", inputs)?;
    if condition.dtype != DataType::Bool || condition.shape != x.shape || x != y {
        bail!(
            "Where takes a Bool condition and two values of its shape and one dtype, got {condition}, {x} and {y}"
        );
    }
    Ok(x.clone())
}

fn reduce(
    op: ReduceOp,
    dim: &[usize],
    keepdim: bool,
    inputs: &[&TensorType],
) -> Result<TensorType, TypeError> {
    let [x] = arity("Reduce", inputs)?;
    check_dims("Reduce", dim, x)?;
    let accepted = match op {
        ReduceOp::Sum => x.dtype != DataType::Bool && !is_fp8(x.dtype),
        ReduceOp::Amax | ReduceOp::Amin => !is_fp8(x.dtype),
    };
    if !accepted {
        bail!("{op:?} does not take {x}");
    }
    let mut shape = x.shape.clone();
    for &d in dim.iter().rev() {
        if keepdim {
            shape[d] = Dim::Static(1);
        } else {
            shape.remove(d);
        }
    }
    Ok(TensorType {
        dtype: x.dtype,
        shape,
    })
}

fn matmul(inputs: &[&TensorType]) -> Result<TensorType, TypeError> {
    let [a, b] = arity("MatMul", inputs)?;
    let rank = a.rank();
    if rank < 2
        || b.rank() != rank
        || a.dtype != b.dtype
        || a.shape[..rank - 2] != b.shape[..rank - 2]
        || a.shape[rank - 1] != b.shape[rank - 2]
    {
        bail!("MatMul takes [..., M, K] and [..., K, N] of one dtype, got {a} and {b}");
    }
    if a.dtype == DataType::Bool || is_fp8(a.dtype) {
        bail!("MatMul does not take {a}");
    }
    let mut shape = a.shape.clone();
    shape[rank - 1] = b.shape[rank - 1].clone();
    Ok(TensorType {
        dtype: a.dtype,
        shape,
    })
}

fn reshape(shape: &[Dim], inputs: &[&TensorType]) -> Result<TensorType, TypeError> {
    let [x] = arity("Reshape", inputs)?;
    let same_numel = match (numel(&x.shape), numel(shape)) {
        (Some((0, _)), Some((0, _))) => true,
        (Some(a), Some(b)) => a == b,
        _ => false,
    };
    if !same_numel {
        bail!("Reshape cannot turn {x} into {}", ShapeDisplay(shape));
    }
    Ok(TensorType::new(x.dtype, shape.iter().cloned()))
}

fn permute(dims: &[usize], inputs: &[&TensorType]) -> Result<TensorType, TypeError> {
    let [x] = arity("Permute", inputs)?;
    let mut seen = vec![false; x.rank()];
    let is_permutation = dims.len() == x.rank()
        && dims
            .iter()
            .all(|&d| d < x.rank() && !std::mem::replace(&mut seen[d], true));
    if !is_permutation {
        bail!("Permute dims {dims:?} are not a permutation of the dims of {x}");
    }
    Ok(TensorType::new(
        x.dtype,
        dims.iter().map(|&d| x.shape[d].clone()),
    ))
}

fn slice(
    dim: usize,
    start: usize,
    end: usize,
    step: usize,
    inputs: &[&TensorType],
) -> Result<TensorType, TypeError> {
    let [x] = arity("Slice", inputs)?;
    let Some(&Dim::Static(size)) = x.shape.get(dim) else {
        bail!("Slice needs a static extent at dim {dim} of {x}");
    };
    if step == 0 || start > end || end > size {
        bail!("Slice [{start}:{end}:{step}] does not fit dim {dim} of {x}");
    }
    let mut shape = x.shape.clone();
    shape[dim] = Dim::Static((end - start).div_ceil(step));
    Ok(TensorType {
        dtype: x.dtype,
        shape,
    })
}

fn cat(dim: usize, inputs: &[&TensorType]) -> Result<TensorType, TypeError> {
    let Some((&first, rest)) = inputs.split_first() else {
        bail!("Cat takes at least one input");
    };
    if dim >= first.rank() {
        bail!("Cat dim {dim} is out of range for {first}");
    }
    if rest.is_empty() {
        return Ok(first.clone());
    }
    let mut extent = 0;
    for x in inputs {
        let others_match = x.dtype == first.dtype
            && x.rank() == first.rank()
            && (0..x.rank()).all(|d| d == dim || x.shape[d] == first.shape[d]);
        if !others_match {
            bail!("Cat inputs differ outside dim {dim}: {first} and {x}");
        }
        let Dim::Static(n) = x.shape[dim] else {
            bail!("Cat cannot add the symbolic extent at dim {dim} of {x}");
        };
        extent += n;
    }
    let mut shape = first.shape.clone();
    shape[dim] = Dim::Static(extent);
    Ok(TensorType {
        dtype: first.dtype,
        shape,
    })
}

fn expand(size: &[Dim], inputs: &[&TensorType]) -> Result<TensorType, TypeError> {
    let [x] = arity("Expand", inputs)?;
    let fits = size.len() >= x.rank()
        && x.shape
            .iter()
            .zip(&size[size.len() - x.rank()..])
            .all(|(d, s)| d == s || *d == Dim::Static(1));
    if !fits {
        bail!("Expand cannot turn {x} into {}", ShapeDisplay(size));
    }
    Ok(TensorType::new(x.dtype, size.iter().cloned()))
}

fn index(dims: &[usize], inputs: &[&TensorType]) -> Result<TensorType, TypeError> {
    let Some((&x, indices)) = inputs.split_first() else {
        bail!("Index takes the indexed tensor and its index tensors");
    };
    let Some(&first) = indices.first() else {
        bail!("Index takes at least one index tensor");
    };
    if indices.len() != dims.len() {
        bail!(
            "Index takes one index tensor per dim of {dims:?}, got {}",
            indices.len()
        );
    }
    check_dims("Index", dims, x)?;
    for index in indices {
        let is_integer = matches!(
            index.dtype,
            DataType::I32 | DataType::U32 | DataType::I8 | DataType::U8
        );
        if !is_integer || index.shape != first.shape {
            bail!("Index takes integer index tensors of one shape, got {first} and {index}");
        }
    }
    let rest = |range: std::ops::Range<usize>| {
        range
            .filter(|d| !dims.contains(d))
            .map(|d| x.shape[d].clone())
    };
    // Consecutive dims are replaced in place; otherwise the index shape
    // moves to the front.
    let consecutive = dims.windows(2).all(|pair| pair[0] + 1 == pair[1]);
    let lead = if consecutive { dims[0] } else { 0 };
    let shape = rest(0..lead)
        .chain(first.shape.iter().cloned())
        .chain(rest(lead..x.rank()));
    Ok(TensorType::new(x.dtype, shape))
}

#[cfg(test)]
mod tests {
    use super::*;
    use DataType::*;

    fn ty(dtype: DataType, shape: &[Dim]) -> TensorType {
        TensorType::new(dtype, shape.iter().cloned())
    }

    fn n() -> Dim {
        Dim::from("N")
    }

    #[test]
    fn matmul_contracts_matching_inner_dims() {
        let a = ty(BF16, &[n(), 2560.into()]);
        let b = ty(BF16, &[2560.into(), 4096.into()]);
        assert_eq!(
            infer_type(&Op::MatMul, &[&a, &b]),
            Ok(ty(BF16, &[n(), 4096.into()]))
        );
        let err = infer_type(&Op::MatMul, &[&b, &a]).unwrap_err();
        assert_eq!(
            err.0,
            "MatMul takes [..., M, K] and [..., K, N] of one dtype, got BF16[2560, 4096] and BF16[N, 2560]"
        );
    }

    #[test]
    fn reshape_compares_symbolic_element_counts() {
        let x = ty(F32, &[n(), 4096.into()]);
        let split = Op::Reshape {
            shape: [n(), 32.into(), 128.into()].into_iter().collect(),
        };
        assert_eq!(
            infer_type(&split, &[&x]),
            Ok(ty(F32, &[n(), 32.into(), 128.into()]))
        );
        let wrong = Op::Reshape {
            shape: [Dim::from("M"), 4096.into()].into_iter().collect(),
        };
        assert!(infer_type(&wrong, &[&x]).is_err());
    }

    #[test]
    fn binary_needs_explicit_broadcast_and_promotion() {
        let a = ty(F32, &[n(), 2560.into()]);
        let b = ty(F32, &[n(), 1.into()]);
        let c = ty(BF16, &[n(), 2560.into()]);
        let mul = Op::Binary(BinaryOp::Mul);
        assert!(infer_type(&mul, &[&a, &b]).is_err());
        assert!(infer_type(&mul, &[&a, &c]).is_err());
        assert_eq!(
            infer_type(&Op::Binary(BinaryOp::Lt), &[&a, &a]).map(|t| t.dtype),
            Ok(Bool)
        );
    }

    #[test]
    fn reduce_and_slice_compute_extents() {
        let x = ty(F32, &[n(), 2560.into()]);
        let sum = Op::Reduce {
            op: ReduceOp::Sum,
            dim: [1].into_iter().collect(),
            keepdim: true,
        };
        assert_eq!(infer_type(&sum, &[&x]), Ok(ty(F32, &[n(), 1.into()])));
        let odd = Op::Slice {
            dim: 1,
            start: 1,
            end: 2560,
            step: 2,
        };
        assert_eq!(infer_type(&odd, &[&x]), Ok(ty(F32, &[n(), 1280.into()])));
        let on_symbol = Op::Slice {
            dim: 0,
            start: 0,
            end: 1,
            step: 1,
        };
        assert!(infer_type(&on_symbol, &[&x]).is_err());
    }

    #[test]
    fn index_places_the_index_shape() {
        let weight = ty(BF16, &[151936.into(), 2560.into()]);
        let ids = ty(I32, &[n(), 7.into()]);
        let rows = Op::Index {
            dims: [0].into_iter().collect(),
        };
        assert_eq!(
            infer_type(&rows, &[&weight, &ids]),
            Ok(ty(BF16, &[n(), 7.into(), 2560.into()]))
        );
        let x = ty(F32, &[2.into(), 3.into(), 4.into(), 5.into()]);
        let idx = ty(I32, &[6.into()]);
        let middle = Op::Index {
            dims: [1, 2].into_iter().collect(),
        };
        assert_eq!(
            infer_type(&middle, &[&x, &idx, &idx]),
            Ok(ty(F32, &[2.into(), 6.into(), 5.into()]))
        );
        let apart = Op::Index {
            dims: [0, 2].into_iter().collect(),
        };
        assert_eq!(
            infer_type(&apart, &[&x, &idx, &idx]),
            Ok(ty(F32, &[6.into(), 3.into(), 5.into()]))
        );
        let float_ids = ty(F32, &[6.into()]);
        assert!(infer_type(&rows, &[&weight, &float_ids]).is_err());
    }
}
