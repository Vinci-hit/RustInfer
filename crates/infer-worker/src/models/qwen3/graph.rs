//! Qwen3 as a compiler graph. Each function follows the module or function
//! of the same name in `modeling_qwen3.py` of Hugging Face transformers 5.21
//! line by line, and weights keep their checkpoint names.
//!
//! The graph is the forward pass without a cache. `position_ids` and the
//! additive 4-D `attention_mask` are inputs, as `Qwen3Model.forward` accepts
//! them prepared, since the IR cannot build them from a symbolic length.

use infer_core::compiler::functional as F;
use infer_core::compiler::{DataType, Dim, Graph, GraphBuilder, SizeArg, Tensor, cat};

/// The fields of `Qwen3Config` the forward pass reads, plus the checkpoint
/// dtype.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub tie_word_embeddings: bool,
    pub dtype: DataType,
}

impl Qwen3Config {
    /// `config.json` of `Qwen/Qwen3-4B`.
    pub fn qwen3_4b() -> Self {
        Self {
            vocab_size: 151936,
            hidden_size: 2560,
            intermediate_size: 9728,
            num_hidden_layers: 36,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            tie_word_embeddings: true,
            dtype: DataType::BF16,
        }
    }
}

/// `Qwen3ForCausalLM.forward`: logits of shape `[batch, seq_len, vocab_size]`.
pub fn qwen3_for_causal_lm(config: &Qwen3Config) -> Graph {
    let b = GraphBuilder::new();
    let input_ids = b.input("input_ids", DataType::I32, ["batch", "seq_len"]);
    let attention_mask = b.input(
        "attention_mask",
        config.dtype,
        [
            SizeArg::from("batch"),
            1usize.into(),
            "seq_len".into(),
            "seq_len".into(),
        ],
    );
    let position_ids = b.input("position_ids", DataType::I32, ["batch", "seq_len"]);

    let embed_tokens = b.param(
        "model.embed_tokens.weight",
        config.dtype,
        [config.vocab_size, config.hidden_size],
    );
    let hidden_states = qwen3_model(
        &b,
        config,
        embed_tokens,
        input_ids,
        attention_mask,
        position_ids,
    );
    // `logits_to_keep` is 0, which keeps every position.
    let lm_head = if config.tie_word_embeddings {
        embed_tokens
    } else {
        b.param(
            "lm_head.weight",
            config.dtype,
            [config.vocab_size, config.hidden_size],
        )
    };
    let logits = F::linear(hidden_states, lm_head, None);
    b.output(logits);
    b.into_graph()
}

/// `Qwen3Model.forward` with `input_ids`, `position_ids` and a prepared mask.
fn qwen3_model<'g>(
    b: &'g GraphBuilder,
    config: &Qwen3Config,
    embed_tokens: Tensor<'g>,
    input_ids: Tensor<'g>,
    attention_mask: Tensor<'g>,
    position_ids: Tensor<'g>,
) -> Tensor<'g> {
    let inputs_embeds = F::embedding(input_ids, embed_tokens);

    let mut hidden_states = inputs_embeds;
    let inv_freq = compute_default_rope_parameters(b, config);
    let position_embeddings = rotary_embedding(hidden_states, position_ids, inv_freq);

    for i in 0..config.num_hidden_layers {
        hidden_states = decoder_layer(
            b,
            config,
            &format!("model.layers.{i}"),
            hidden_states,
            attention_mask,
            position_embeddings,
        );
    }
    let norm = b.param("model.norm.weight", config.dtype, [config.hidden_size]);
    rms_norm(hidden_states, norm, config.rms_norm_eps)
}

/// `Qwen3DecoderLayer.forward`.
fn decoder_layer<'g>(
    b: &'g GraphBuilder,
    config: &Qwen3Config,
    prefix: &str,
    hidden_states: Tensor<'g>,
    attention_mask: Tensor<'g>,
    position_embeddings: (Tensor<'g>, Tensor<'g>),
) -> Tensor<'g> {
    let norm = |name: &str| {
        b.param(
            &format!("{prefix}.{name}.weight"),
            config.dtype,
            [config.hidden_size],
        )
    };
    let residual = hidden_states;
    let hidden_states = rms_norm(hidden_states, norm("input_layernorm"), config.rms_norm_eps);
    // Self Attention
    let hidden_states = attention(
        b,
        config,
        &format!("{prefix}.self_attn"),
        hidden_states,
        position_embeddings,
        attention_mask,
    );
    let hidden_states = residual + hidden_states;

    // Fully Connected
    let residual = hidden_states;
    let hidden_states = rms_norm(
        hidden_states,
        norm("post_attention_layernorm"),
        config.rms_norm_eps,
    );
    let hidden_states = mlp(b, config, &format!("{prefix}.mlp"), hidden_states);
    residual + hidden_states
}

/// `Qwen3Attention.forward` without a cache, through
/// `eager_attention_forward`.
fn attention<'g>(
    b: &'g GraphBuilder,
    config: &Qwen3Config,
    prefix: &str,
    hidden_states: Tensor<'g>,
    position_embeddings: (Tensor<'g>, Tensor<'g>),
    attention_mask: Tensor<'g>,
) -> Tensor<'g> {
    let head_dim = config.head_dim;
    let num_key_value_groups = config.num_attention_heads / config.num_key_value_heads;
    let scaling = (head_dim as f64).powf(-0.5);
    // `attention_bias` is false.
    let proj = |name: &str, out_features: usize, in_features: usize| {
        b.param(
            &format!("{prefix}.{name}.weight"),
            config.dtype,
            [out_features, in_features],
        )
    };
    let q_proj = proj(
        "q_proj",
        config.num_attention_heads * head_dim,
        config.hidden_size,
    );
    let k_proj = proj(
        "k_proj",
        config.num_key_value_heads * head_dim,
        config.hidden_size,
    );
    let v_proj = proj(
        "v_proj",
        config.num_key_value_heads * head_dim,
        config.hidden_size,
    );
    let o_proj = proj(
        "o_proj",
        config.hidden_size,
        config.num_attention_heads * head_dim,
    );
    let q_norm = b.param(&format!("{prefix}.q_norm.weight"), config.dtype, [head_dim]);
    let k_norm = b.param(&format!("{prefix}.k_norm.weight"), config.dtype, [head_dim]);

    let (batch, seq_len) = (hidden_states.size(0), hidden_states.size(1));
    let hidden_shape = [
        SizeArg::from(&batch),
        (&seq_len).into(),
        (-1).into(),
        head_dim.into(),
    ];

    let query_states = rms_norm(
        F::linear(hidden_states, q_proj, None).view(hidden_shape.clone()),
        q_norm,
        config.rms_norm_eps,
    )
    .transpose(1, 2);
    let key_states = rms_norm(
        F::linear(hidden_states, k_proj, None).view(hidden_shape.clone()),
        k_norm,
        config.rms_norm_eps,
    )
    .transpose(1, 2);
    let value_states = F::linear(hidden_states, v_proj, None)
        .view(hidden_shape)
        .transpose(1, 2);

    let (cos, sin) = position_embeddings;
    let (query_states, key_states) = apply_rotary_pos_emb(query_states, key_states, cos, sin, 1);

    let attn_output = eager_attention_forward(
        num_key_value_groups,
        query_states,
        key_states,
        value_states,
        attention_mask,
        scaling,
    );

    let attn_output = attn_output
        .reshape([SizeArg::from(&batch), (&seq_len).into(), (-1).into()])
        .contiguous();
    F::linear(attn_output, o_proj, None)
}

/// `eager_attention_forward` in evaluation mode, where dropout is the
/// identity.
fn eager_attention_forward<'g>(
    num_key_value_groups: usize,
    query: Tensor<'g>,
    key: Tensor<'g>,
    value: Tensor<'g>,
    attention_mask: Tensor<'g>,
    scaling: f64,
) -> Tensor<'g> {
    let key_states = repeat_kv(key, num_key_value_groups);
    let value_states = repeat_kv(value, num_key_value_groups);

    let attn_weights = query.matmul(key_states.transpose(2, 3)) * scaling;
    let attn_weights = attn_weights + attention_mask;

    let attn_weights = F::softmax(attn_weights, -1, Some(DataType::F32)).to(query.dtype());
    let attn_output = attn_weights.matmul(value_states);
    attn_output.transpose(1, 2).contiguous()
}

/// `repeat_kv`: `(batch, num_key_value_heads, seqlen, head_dim)` to
/// `(batch, num_attention_heads, seqlen, head_dim)`.
fn repeat_kv(hidden_states: Tensor<'_>, n_rep: usize) -> Tensor<'_> {
    let shape = hidden_states.shape();
    let (batch, slen, head_dim) = (&shape[0], &shape[2], &shape[3]);
    let num_key_value_heads = match hidden_states.size(1) {
        Dim::Static(n) => n,
        dim => panic!("repeat_kv: the head count {dim} is symbolic"),
    };
    if n_rep == 1 {
        return hidden_states;
    }
    let hidden_states = hidden_states.unsqueeze(2).expand([
        SizeArg::from(batch),
        num_key_value_heads.into(),
        n_rep.into(),
        slen.into(),
        head_dim.into(),
    ]);
    hidden_states.reshape([
        SizeArg::from(batch),
        (num_key_value_heads * n_rep).into(),
        slen.into(),
        head_dim.into(),
    ])
}

/// `apply_rotary_pos_emb`.
fn apply_rotary_pos_emb<'g>(
    q: Tensor<'g>,
    k: Tensor<'g>,
    cos: Tensor<'g>,
    sin: Tensor<'g>,
    unsqueeze_dim: isize,
) -> (Tensor<'g>, Tensor<'g>) {
    let cos = cos.unsqueeze(unsqueeze_dim);
    let sin = sin.unsqueeze(unsqueeze_dim);
    let q_embed = (q * cos) + (rotate_half(q) * sin);
    let k_embed = (k * cos) + (rotate_half(k) * sin);
    (q_embed, k_embed)
}

/// `rotate_half`: rotates half the hidden dims of the input.
fn rotate_half(x: Tensor<'_>) -> Tensor<'_> {
    let half = match x.size(-1) {
        Dim::Static(n) => (n / 2) as i64,
        dim => panic!("rotate_half: the last dim {dim} is symbolic"),
    };
    let x1 = x.slice(-1, ..half, 1);
    let x2 = x.slice(-1, half.., 1);
    cat(&[-x2, x1], -1)
}

/// `Qwen3RotaryEmbedding.compute_default_rope_parameters`: the `inv_freq`
/// buffer, computed in float32 like `torch.arange(0, dim, 2).float()`.
fn compute_default_rope_parameters<'g>(b: &'g GraphBuilder, config: &Qwen3Config) -> Tensor<'g> {
    let base = config.rope_theta as f32;
    let dim = config.head_dim;
    let inv_freq: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| 1.0 / base.powf(i as f32 / dim as f32))
        .collect();
    b.tensor(&inv_freq, DataType::F32)
}

/// `Qwen3RotaryEmbedding.forward`: `(cos, sin)` of shape
/// `[batch, seq_len, head_dim]` in the dtype of `x`.
fn rotary_embedding<'g>(
    x: Tensor<'g>,
    position_ids: Tensor<'g>,
    inv_freq: Tensor<'g>,
) -> (Tensor<'g>, Tensor<'g>) {
    // The default RoPE leaves cos and sin unscaled.
    let attention_scaling = 1.0;
    let freqs = position_ids.unsqueeze(-1).float() * inv_freq.to(DataType::F32);
    let emb = cat(&[freqs, freqs], -1);
    let cos = emb.cos() * attention_scaling;
    let sin = emb.sin() * attention_scaling;
    (cos.to(x.dtype()), sin.to(x.dtype()))
}

/// `Qwen3MLP.forward`, whose `hidden_act` is SiLU.
fn mlp<'g>(b: &'g GraphBuilder, config: &Qwen3Config, prefix: &str, x: Tensor<'g>) -> Tensor<'g> {
    let proj = |name: &str, out_features: usize, in_features: usize| {
        b.param(
            &format!("{prefix}.{name}.weight"),
            config.dtype,
            [out_features, in_features],
        )
    };
    let gate_proj = proj("gate_proj", config.intermediate_size, config.hidden_size);
    let up_proj = proj("up_proj", config.intermediate_size, config.hidden_size);
    let down_proj = proj("down_proj", config.hidden_size, config.intermediate_size);
    F::linear(
        F::silu(F::linear(x, gate_proj, None)) * F::linear(x, up_proj, None),
        down_proj,
        None,
    )
}

/// `Qwen3RMSNorm.forward`.
fn rms_norm<'g>(hidden_states: Tensor<'g>, weight: Tensor<'g>, eps: f64) -> Tensor<'g> {
    let input_dtype = hidden_states.dtype();
    let hidden_states = hidden_states.to(DataType::F32);
    let variance = hidden_states.pow(2).mean(&[-1], true);
    let hidden_states = hidden_states * (variance + eps).rsqrt();
    weight * hidden_states.to(input_dtype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use infer_core::compiler::{Op, TensorType};

    #[test]
    fn qwen3_4b_graph_has_checkpoint_weights_and_logits() {
        let config = Qwen3Config::qwen3_4b();
        let graph = qwen3_for_causal_lm(&config);

        assert_eq!(graph.inputs.len(), 3);
        // The embedding, eleven weights per layer and the final norm; the
        // head shares the embedding.
        assert_eq!(graph.params.len(), 1 + 36 * 11 + 1);
        let name = |i: usize| match &graph.nodes[graph.params[i].0].op {
            Op::Parameter { name, .. } => name.as_str(),
            op => panic!("not a parameter: {op:?}"),
        };
        assert_eq!(name(0), "model.embed_tokens.weight");
        assert_eq!(name(1), "model.layers.0.input_layernorm.weight");
        assert_eq!(name(397), "model.norm.weight");

        let [logits] = graph.outputs[..] else {
            panic!("expected one output");
        };
        assert_eq!(
            graph.nodes[logits.0].ty,
            TensorType::new(
                DataType::BF16,
                [
                    Dim::from("batch"),
                    Dim::from("seq_len"),
                    Dim::Static(151936)
                ]
            )
        );
    }

    #[test]
    fn untied_head_declares_its_own_weight() {
        let config = Qwen3Config {
            num_hidden_layers: 1,
            tie_word_embeddings: false,
            ..Qwen3Config::qwen3_4b()
        };
        let graph = qwen3_for_causal_lm(&config);
        assert_eq!(graph.params.len(), 1 + 11 + 1 + 1);
    }
}
