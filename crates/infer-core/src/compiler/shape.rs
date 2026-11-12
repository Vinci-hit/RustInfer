use std::fmt;

use smallvec::SmallVec;

/// A static extent or a named symbolic extent bound at compilation/execution.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Dim {
    Static(usize),
    Symbol(String),
}

impl Dim {
    /// 辅助构造：直接从数字转成静态维度
    pub fn from_static(val: usize) -> Self {
        Dim::Static(val)
    }

    /// 辅助构造：直接创建符号维度
    pub fn from_sym(name: &str) -> Self {
        Dim::Symbol(name.to_string())
    }
}

/// 顺便 permitem 各种极爽的语法糖：直接把 usize 或 &str 转成 Dim
impl From<usize> for Dim {
    fn from(v: usize) -> Self {
        Dim::Static(v)
    }
}
impl From<&str> for Dim {
    fn from(s: &str) -> Self {
        Dim::Symbol(s.to_string())
    }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dim::Static(n) => write!(f, "{n}"),
            Dim::Symbol(name) => f.write_str(name),
        }
    }
}

/// Formats a shape as `[N, 2560]`.
pub(crate) struct ShapeDisplay<'a>(pub(crate) &'a [Dim]);

impl fmt::Display for ShapeDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        for (i, dim) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{dim}")?;
        }
        f.write_str("]")
    }
}

/// Element count of `shape` as a static factor times the sorted names of its
/// symbols, or `None` if the factor overflows.
pub(crate) fn numel(shape: &[Dim]) -> Option<(usize, SmallVec<[&str; 4]>)> {
    let mut factor = 1usize;
    let mut symbols = SmallVec::new();
    for dim in shape {
        match dim {
            Dim::Static(n) => factor = factor.checked_mul(*n)?,
            Dim::Symbol(name) => symbols.push(name.as_str()),
        }
    }
    symbols.sort_unstable();
    Some((factor, symbols))
}
