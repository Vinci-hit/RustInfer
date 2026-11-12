use smallvec::SmallVec;

use super::{DataType, Dim, Graph};

/// Model-independent compiler IR operations, named after the PyTorch (ATen)
/// operators whose semantics they take. Dims are non-negative. Where PyTorch
/// would broadcast or promote inputs, they arrive with equal shapes and
/// dtypes: the conversions are explicit `Expand` and `To` nodes.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    // Memory and sources.
    Input {
        name: String,
    },
    Parameter {
        name: String,
        id: usize,
    },
    Constant {
        bytes: Vec<u8>,
    },

    // Element-wise operations. Fusion eligibility is decided by compiler passes.
    Unary(UnaryOp),
    Binary(BinaryOp),
    /// `torch.where(condition, input, other)`; `condition` is `Bool`.
    Where,
    /// `Tensor.to(dtype)`.
    To {
        dtype: DataType,
    },

    // Reductions.
    /// `torch.sum`, `torch.amax` or `torch.amin` over every dim in `dim`.
    Reduce {
        op: ReduceOp,
        dim: SmallVec<[usize; 4]>,
        keepdim: bool,
    },

    // Contractions and dense computation.
    /// `torch.matmul` of `[..., M, K]` and `[..., K, N]` with equal batch
    /// dims. 1-D inputs and batch broadcasting are explicit `Reshape` and
    /// `Expand` nodes.
    MatMul,
    /// `aten::convolution` of `input [N, C, *spatial]`, with one entry per
    /// spatial dim in `stride`, `padding`, `dilation` and `output_padding`.
    /// Inputs: `input`, `weight`, then `bias` if `bias` is set.
    Convolution {
        stride: SmallVec<[usize; 3]>,
        padding: SmallVec<[usize; 3]>,
        dilation: SmallVec<[usize; 3]>,
        transposed: bool,
        output_padding: SmallVec<[usize; 3]>,
        groups: usize,
        bias: bool,
    },

    // Attention.
    /// Attention of packed queries over a paged KV cache. Each query takes a
    /// softmax over the scores `scale * q·k` of its visible positions and
    /// returns the probability-weighted sum of their values.
    ///
    /// Inputs: `q [N, H, D]`, `k_cache [S, Hkv, D]`, `v_cache [S, Hkv, Dv]`,
    /// `block_tables [B, M]`, `q_lens [B]`, `kv_lens [B]`, then `mask` if
    /// `mask` is `Custom`, then `sinks [H]` if `sinks` is set. Result:
    /// `[N, H, Dv]`.
    ///
    /// Sequence `b` owns `q_lens[b]` consecutive query rows, which are the last
    /// `q_lens[b]` of its `kv_lens[b]` positions. Position `p` of sequence `b`
    /// is cache row `block_tables[b][p / block_size] * block_size + p % block_size`.
    /// Query head `h` reads KV head `h / (H / Hkv)`. `softcap` maps each score
    /// `s` to `softcap * tanh(s / softcap)`. A sink is an extra unscaled logit
    /// `sinks[h]` in each softmax that contributes no value. A query with no
    /// visible position yields zeros.
    PagedAttention {
        block_size: usize,
        scale: f32,
        mask: AttentionMask,
        softcap: Option<f32>,
        sinks: bool,
    },

    // Views and movement. Whether materialization is needed depends on layout.
    /// `torch.reshape`.
    Reshape {
        shape: SmallVec<[Dim; 4]>,
    },
    /// `torch.permute`: result dim `i` is input dim `dims[i]`.
    Permute {
        dims: SmallVec<[usize; 4]>,
    },
    /// `aten::slice`, i.e. `[start:end:step]` on `dim`, with
    /// `start <= end <= size` and `step >= 1`.
    Slice {
        dim: usize,
        start: usize,
        end: usize,
        step: usize,
    },
    /// `torch.cat`.
    Cat {
        dim: usize,
    },
    /// `Tensor.expand` to `size`, which spells out every dim.
    Expand {
        size: SmallVec<[Dim; 4]>,
    },

    // Indexing. Index tensors hold integers; boolean masks are not supported.
    // `Index` and `IndexPut` accept negative indices, which count from the
    // end; `Gather` and `Scatter` take indices in `[0, size)`. Shape rules are
    // PyTorch's.
    /// `aten::index`, i.e. `self[..]` with an index tensor at each dim in
    /// `dims` (ascending) and full slices elsewhere. Inputs: `self`, then one
    /// index tensor per entry of `dims`, all of one shape. That shape replaces
    /// the indexed dims: in their place if `dims` are consecutive, otherwise at
    /// the front.
    Index {
        dims: SmallVec<[usize; 4]>,
    },
    /// `aten::index_put`: a copy of `self` with the positions `Index` would
    /// read set to `values`, or incremented by them if `accumulate`. Inputs:
    /// those of `Index`, then `values` shaped like its result. Without
    /// `accumulate`, which value lands on a repeated position is unspecified.
    IndexPut {
        dims: SmallVec<[usize; 4]>,
        accumulate: bool,
    },
    /// `torch.gather`: at each position `p` of `index`, the result is `self`
    /// at `p` with `p[dim]` replaced by `index[p]`. Inputs: `self`, `index`.
    Gather {
        dim: usize,
    },
    /// `torch.scatter`: a copy of `self` where, at each position `p` of
    /// `index`, `src[p]` is written to `p` with `p[dim]` replaced by
    /// `index[p]`. With `reduce` it is `torch.scatter_reduce`, and
    /// `include_self` decides whether the original values take part. Without
    /// `reduce`, which value lands on a repeated position is unspecified.
    /// Inputs: `self`, `index`, `src`.
    Scatter {
        dim: usize,
        reduce: Option<ScatterReduce>,
        include_self: bool,
    },

    /// Region selected for fused lowering. Kernel and workspace requirements
    /// are determined by the backend, not guaranteed by this container.
    Fused {
        subgraph: Box<Graph>,
        kind: FusionKind,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Exp,
    Log,
    Sqrt,
    Rsqrt,
    Sin,
    Cos,
    Tanh,
    Relu,
    Silu,
    Gelu { approximate: GeluApproximate },
}

/// `approximate` argument of `torch.nn.functional.gelu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeluApproximate {
    /// Exact, with the Gaussian CDF.
    None,
    /// The tanh approximation.
    Tanh,
}

/// `Eq` and `Lt` return `Bool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    Minimum,
    Pow,
    Eq,
    Lt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Amax,
    Amin,
}

/// `reduce` argument of `torch.scatter_reduce`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScatterReduce {
    Sum,
    Prod,
    Mean,
    Amax,
    Amin,
}

/// Positions of its sequence that a `PagedAttention` query sees.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionMask {
    /// Every position.
    Full,
    /// Its own and earlier positions.
    Causal,
    /// Its own and earlier positions, limited to the last `window` of them.
    SlidingWindow { window: usize },
    /// Taken from the extra `Bool` input `mask`: each sequence's
    /// `[q_lens[b], kv_lens[b]]` visibility matrix, flattened row-major and
    /// concatenated over sequences. As in `scaled_dot_product_attention`,
    /// `true` means visible.
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusionKind {
    /// Pure element-wise fusion.
    ElementWise,
    /// Matrix multiplication or convolution with a fused epilogue.
    Epilogue,
    /// A region containing reductions, such as softmax or RMSNorm.
    Reduction,
}
