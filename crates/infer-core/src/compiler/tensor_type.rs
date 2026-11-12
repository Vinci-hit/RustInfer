use std::fmt;

use smallvec::SmallVec;

use super::shape::ShapeDisplay;
use super::{DataType, Dim};

/// Logical type of one tensor value: element dtype and extents.
///
/// Values are logically dense. Strides, offsets, device placement, and storage
/// are decided by physical layers, so they are not part of the type. This is
/// separate from the runtime [`Tensor`](crate::tensor::Tensor) and
/// [`Shape`](crate::types::Shape): symbolic extents are bound to concrete
/// sizes at execution to produce a runtime `Shape`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorType {
    pub dtype: DataType,
    pub shape: SmallVec<[Dim; 4]>,
}

impl TensorType {
    pub fn new(dtype: DataType, shape: impl IntoIterator<Item = Dim>) -> Self {
        Self {
            dtype,
            shape: shape.into_iter().collect(),
        }
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }
}

/// Formats as `BF16[N, 2560]`.
impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}{}", self.dtype, ShapeDisplay(&self.shape))
    }
}
