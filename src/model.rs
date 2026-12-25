//! 解码器结构的 Transformer（GPT）。

use burn::module::Module;
use burn::nn::attention::{
    MhaInput, MultiHeadAttention, MultiHeadAttentionConfig, generate_autoregressive_mask,
};
use burn::nn::{
    Embedding, EmbeddingConfig, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig,
};
use burn::tensor::{Bool, Device, Int, Tensor};

use crate::train::LanguageModel;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GptConfig {
    pub vocab_size: usize,
    /// 模型一次最多能看多少个字符。
    pub block_size: usize,
    pub n_layer: usize,
    pub n_head: usize,
    /// 每个字符的向量维度，必须能被 `n_head` 整除。
    pub d_model: usize,
}

impl GptConfig {
    /// 默认规模，约 128 万参数。
    pub fn small(vocab_size: usize) -> Self {
        GptConfig {
            vocab_size,
            block_size: 128,
            n_layer: 4,
            n_head: 4,
            d_model: 160,
        }
    }

    pub fn init(&self, device: &Device) -> Gpt {
        Gpt {
            token_embedding: EmbeddingConfig::new(self.vocab_size, self.d_model).init(device),
            position_embedding: EmbeddingConfig::new(self.block_size, self.d_model).init(device),
            blocks: (0..self.n_layer)
                .map(|_| Block::new(self, device))
                .collect(),
            final_norm: LayerNormConfig::new(self.d_model).init(device),
            head: LinearConfig::new(self.d_model, self.vocab_size).init(device),
        }
    }
}

#[derive(Module, Debug)]
pub struct Gpt {
    pub(crate) token_embedding: Embedding,
    pub(crate) position_embedding: Embedding,
    pub(crate) blocks: Vec<Block>,
    pub(crate) final_norm: LayerNorm,
    pub(crate) head: Linear,
}

impl LanguageModel for Gpt {
    fn block_size(&self) -> usize {
        // 位置嵌入表的行数就是能看到的最大长度。
        self.position_embedding.weight.dims()[0]
    }

    fn logits(&self, inputs: Tensor<2, Int>) -> Tensor<3> {
        self.forward(inputs)
    }
}

impl Gpt {
    /// 输入 `[batch, length]` 的字符编号，输出 `[batch, length, vocab_size]` 的打分。
    ///
    /// `length` 不能超过配置里的 `block_size`。
    pub fn forward(&self, inputs: Tensor<2, Int>) -> Tensor<3> {
        let [batch_size, length] = inputs.dims();
        let device = inputs.device();

        let positions = Tensor::<1, Int>::arange(0..length as i64, &device).reshape([1, length]);
        let mut hidden =
            self.token_embedding.forward(inputs) + self.position_embedding.forward(positions);

        // 掩码让每个位置只能看到自己和之前的字符。
        let mask = generate_autoregressive_mask(batch_size, length, &device);
        for block in &self.blocks {
            hidden = block.forward(hidden, mask.clone());
        }

        self.head.forward(self.final_norm.forward(hidden))
    }
}

/// 一层 Transformer：先做注意力，再做前馈网络，两步都带残差连接。
#[derive(Module, Debug)]
pub(crate) struct Block {
    pub(crate) attention_norm: LayerNorm,
    pub(crate) attention: MultiHeadAttention,
    pub(crate) feed_forward_norm: LayerNorm,
    pub(crate) expand: Linear,
    activation: Gelu,
    pub(crate) shrink: Linear,
}

impl Block {
    fn new(config: &GptConfig, device: &Device) -> Self {
        let inner_size = 4 * config.d_model;
        Block {
            attention_norm: LayerNormConfig::new(config.d_model).init(device),
            attention: MultiHeadAttentionConfig::new(config.d_model, config.n_head)
                .with_dropout(0.0)
                .init(device),
            feed_forward_norm: LayerNormConfig::new(config.d_model).init(device),
            expand: LinearConfig::new(config.d_model, inner_size).init(device),
            activation: Gelu::new(),
            shrink: LinearConfig::new(inner_size, config.d_model).init(device),
        }
    }

    fn forward(&self, hidden: Tensor<3>, mask: Tensor<3, Bool>) -> Tensor<3> {
        let normalized = self.attention_norm.forward(hidden.clone());
        let attention_input = MhaInput::self_attn(normalized).mask_attn(mask);
        let hidden = hidden + self.attention.forward(attention_input).context;

        let normalized = self.feed_forward_norm.forward(hidden.clone());
        let expanded = self.activation.forward(self.expand.forward(normalized));
        hidden + self.shrink.forward(expanded)
    }
}
