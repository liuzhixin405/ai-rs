//! 写代码用的模型：Llama 结构的解码器。
//!
//! 和 [`crate::model::Gpt`] 相比：位置信息用旋转位置编码（RoPE）而不是可学习的位置表，
//! 归一化用 RMSNorm，前馈网络用 SwiGLU，各线性层都不带偏置，输出层与词嵌入共用权重。
//! 每一处都和 llama.cpp 的 `llama` 架构一致，导出后可以直接运行。

use burn::module::{Initializer, Module};
use burn::nn::attention::generate_autoregressive_mask;
use burn::nn::{
    Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig, RotaryEncoding,
    RotaryEncodingConfig, SwiGlu, SwiGluConfig,
};
use burn::tensor::activation::softmax;
use burn::tensor::{Bool, Device, Int, Tensor};

use crate::train::LanguageModel;

/// 旋转位置编码的底数。
pub const ROPE_THETA: f32 = 10_000.0;
/// RMSNorm 分母里防止除零的小量。导出时要告诉 llama.cpp 同一个值。
pub const NORM_EPSILON: f64 = 1e-5;
/// 权重初始化的标准差。
const INITIAL_STD: f64 = 0.02;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CodeModelConfig {
    pub vocab_size: usize,
    /// 模型一次最多能看多少个词元。
    pub block_size: usize,
    pub n_layer: usize,
    pub n_head: usize,
    /// 每个词元的向量维度。`d_model / n_head` 必须是偶数（RoPE 两两旋转）。
    pub d_model: usize,
    /// 前馈网络中间层的宽度。
    pub ffn_size: usize,
}

impl CodeModelConfig {
    /// 默认规模，约 995 万参数。
    pub fn ten_million(vocab_size: usize) -> Self {
        CodeModelConfig {
            vocab_size,
            block_size: 512,
            n_layer: 6,
            n_head: 5,
            d_model: 320,
            ffn_size: 856,
        }
    }

    pub fn head_size(&self) -> usize {
        self.d_model / self.n_head
    }

    pub fn init(&self, device: &Device) -> CodeModel {
        CodeModel {
            token_embedding: EmbeddingConfig::new(self.vocab_size, self.d_model)
                .with_initializer(normal(INITIAL_STD))
                .init(device),
            blocks: (0..self.n_layer)
                .map(|_| CodeBlock::new(self, device))
                .collect(),
            final_norm: norm(self.d_model, device),
            rope: RotaryEncodingConfig::new(self.block_size, self.head_size())
                .with_theta(ROPE_THETA)
                .init(device),
            block_size: self.block_size,
        }
    }
}

fn normal(std: f64) -> Initializer {
    Initializer::Normal { mean: 0.0, std }
}

fn norm(d_model: usize, device: &Device) -> RmsNorm {
    RmsNormConfig::new(d_model)
        .with_epsilon(NORM_EPSILON)
        .init(device)
}

fn linear(input: usize, output: usize, std: f64, device: &Device) -> Linear {
    LinearConfig::new(input, output)
        .with_bias(false)
        .with_initializer(normal(std))
        .init(device)
}

#[derive(Module, Debug)]
pub struct CodeModel {
    pub(crate) token_embedding: Embedding,
    pub(crate) blocks: Vec<CodeBlock>,
    pub(crate) final_norm: RmsNorm,
    /// 只是预先算好的正弦和余弦表，没有可训练参数。
    rope: RotaryEncoding,
    block_size: usize,
}

impl CodeModel {
    /// 输入 `[batch, length]` 的词元编号，输出 `[batch, length, vocab_size]` 的打分。
    ///
    /// `length` 不能超过配置里的 `block_size`。
    pub fn forward(&self, inputs: Tensor<2, Int>) -> Tensor<3> {
        let [batch_size, length] = inputs.dims();
        let device = inputs.device();
        let mask = generate_autoregressive_mask(batch_size, length, &device);

        let mut hidden = self.token_embedding.forward(inputs);
        for block in &self.blocks {
            hidden = block.forward(hidden, &self.rope, mask.clone());
        }
        let hidden = self.final_norm.forward(hidden);

        // 输出层复用词嵌入表：每个词元的打分是隐藏向量和它的嵌入向量的内积。
        let [_, _, d_model] = hidden.dims();
        let embeddings = self.token_embedding.weight.val();
        let [vocab_size, _] = embeddings.dims();
        hidden
            .reshape([batch_size * length, d_model])
            .matmul(embeddings.transpose())
            .reshape([batch_size, length, vocab_size])
    }
}

impl LanguageModel for CodeModel {
    fn block_size(&self) -> usize {
        self.block_size
    }

    fn logits(&self, inputs: Tensor<2, Int>) -> Tensor<3> {
        self.forward(inputs)
    }
}

/// 一层：先做注意力，再做前馈网络，两步都带残差连接。
#[derive(Module, Debug)]
pub(crate) struct CodeBlock {
    pub(crate) attention_norm: RmsNorm,
    pub(crate) query: Linear,
    pub(crate) key: Linear,
    pub(crate) value: Linear,
    pub(crate) output: Linear,
    pub(crate) feed_forward_norm: RmsNorm,
    /// `linear_inner` 是门控分支，`linear_outer` 是数值分支。
    pub(crate) gated: SwiGlu,
    pub(crate) shrink: Linear,
    n_head: usize,
}

impl CodeBlock {
    fn new(config: &CodeModelConfig, device: &Device) -> Self {
        let d_model = config.d_model;
        // 每层有两处残差相加，按层数缩小它们的初始输出，避免层数一多数值越加越大。
        let residual_std = INITIAL_STD / (2.0 * config.n_layer as f64).sqrt();
        CodeBlock {
            attention_norm: norm(d_model, device),
            query: linear(d_model, d_model, INITIAL_STD, device),
            key: linear(d_model, d_model, INITIAL_STD, device),
            value: linear(d_model, d_model, INITIAL_STD, device),
            output: linear(d_model, d_model, residual_std, device),
            feed_forward_norm: norm(d_model, device),
            gated: SwiGluConfig::new(d_model, config.ffn_size)
                .with_initializer(normal(INITIAL_STD))
                .init(device),
            shrink: linear(config.ffn_size, d_model, residual_std, device),
            n_head: config.n_head,
        }
    }

    fn forward(
        &self,
        hidden: Tensor<3>,
        rope: &RotaryEncoding,
        mask: Tensor<3, Bool>,
    ) -> Tensor<3> {
        let normalized = self.attention_norm.forward(hidden.clone());
        let hidden = hidden + self.attend(normalized, rope, mask);

        let normalized = self.feed_forward_norm.forward(hidden.clone());
        hidden + self.shrink.forward(self.gated.forward(normalized))
    }

    /// 带 RoPE 的多头因果自注意力。
    fn attend(&self, input: Tensor<3>, rope: &RotaryEncoding, mask: Tensor<3, Bool>) -> Tensor<3> {
        let [batch_size, length, d_model] = input.dims();
        let head_size = d_model / self.n_head;
        // [batch, length, d_model] -> [batch, head, length, head_size]
        let split = |tensor: Tensor<3>| {
            tensor
                .reshape([batch_size, length, self.n_head, head_size])
                .swap_dims(1, 2)
        };
        let query = rope.forward(split(self.query.forward(input.clone())));
        let key = rope.forward(split(self.key.forward(input.clone())));
        let value = split(self.value.forward(input));

        let mask: Tensor<4, Bool> = mask.unsqueeze_dim(1);
        let scores = query
            .matmul(key.transpose())
            .div_scalar((head_size as f32).sqrt())
            .mask_fill(mask.repeat_dim(1, self.n_head), f32::MIN);
        let context = softmax(scores, 3).matmul(value);

        self.output.forward(
            context
                .swap_dims(1, 2)
                .reshape([batch_size, length, d_model]),
        )
    }
}
