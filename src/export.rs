//! 把模型导出成 llama.cpp 能加载的 GGUF 文件（`gpt2` 架构）。
//!
//! 张量名和形状以 llama.cpp 的 `src/models/gpt2.cpp` 为准。
//! 已知差异：llama.cpp 的 gpt2 用 tanh 近似的 GELU，本项目训练时用精确的 GELU。

use std::path::Path;

use burn::module::Param;
use burn::nn::{LayerNorm, Linear};
use burn::tensor::Tensor;

use crate::error::Error;
use crate::gguf::{self, Value};
use crate::model::{Block, Gpt, GptConfig};
use crate::tokenizer::Tokenizer;

/// 额外加在词表末尾的结束符。
///
/// llama.cpp 一定要有结束符，不指定时会拿某个普通字符顶替，生成到它就停了。
pub(crate) const END_OF_TEXT: &str = "<|endoftext|>";
/// 结束符的输出偏置：足够小，让它永远不会被采样到。
const NEVER_SAMPLED_BIAS: f32 = -1.0e9;

/// burn 的 `LayerNormConfig` 默认值，本项目没有改过。
const LAYER_NORM_EPSILON: f32 = 1e-5;

/// llama.cpp 里 token 类型的编号。
const TOKEN_TYPE_NORMAL: i32 = 1;
const TOKEN_TYPE_CONTROL: i32 = 3;

pub fn export(
    path: &Path,
    model: &Gpt,
    model_config: &GptConfig,
    tokenizer: &Tokenizer,
) -> Result<(), Error> {
    let tokens = token_strings(tokenizer)?;
    let metadata = metadata(model_config, tokens);
    let tensors = tensors(model, model_config);
    gguf::write(path, &metadata, &tensors).map_err(|error| Error::file(path, error))
}

/// 按 GPT-2 分词器的约定写出每个词：空格、换行等不可见字节换成可见的替身字符。
///
/// llama.cpp 按字节分词，一个非 ASCII 字符会被拆成多个字节，和按字符训练的模型对不上。
fn token_strings(tokenizer: &Tokenizer) -> Result<Vec<String>, Error> {
    let mut tokens = Vec::with_capacity(tokenizer.vocab_size() + 1);
    for &character in tokenizer.characters() {
        if !character.is_ascii() {
            return Err(Error::NonAsciiCharacter(character));
        }
        let code = u32::from(character);
        let visible = match code {
            0..=32 => 256 + code,
            // DEL 排在 0..=32 这 33 个替身之后。
            127 => 256 + 33,
            _ => code,
        };
        let visible = char::from_u32(visible).expect("替身字符的编号都是合法的");
        tokens.push(visible.to_string());
    }
    tokens.push(END_OF_TEXT.to_string());
    Ok(tokens)
}

fn metadata(config: &GptConfig, tokens: Vec<String>) -> Vec<(String, Value)> {
    let end_of_text_id = (tokens.len() - 1) as u32;
    let mut token_types = vec![TOKEN_TYPE_NORMAL; tokens.len()];
    token_types[tokens.len() - 1] = TOKEN_TYPE_CONTROL;

    let number = |value: usize| Value::U32(value as u32);
    [
        ("general.architecture", Value::String("gpt2".into())),
        ("general.name", Value::String("ai-rs char GPT".into())),
        // 0 表示权重全部是 F32。
        ("general.file_type", Value::U32(0)),
        ("gpt2.context_length", number(config.block_size)),
        ("gpt2.embedding_length", number(config.d_model)),
        ("gpt2.feed_forward_length", number(4 * config.d_model)),
        ("gpt2.block_count", number(config.n_layer)),
        ("gpt2.attention.head_count", number(config.n_head)),
        (
            "gpt2.attention.layer_norm_epsilon",
            Value::F32(LAYER_NORM_EPSILON),
        ),
        ("tokenizer.ggml.model", Value::String("gpt2".into())),
        ("tokenizer.ggml.pre", Value::String("default".into())),
        ("tokenizer.ggml.tokens", Value::StringArray(tokens)),
        ("tokenizer.ggml.token_type", Value::I32Array(token_types)),
        // 按字符分词，不需要任何合并规则，但这个键必须存在。
        ("tokenizer.ggml.merges", Value::StringArray(Vec::new())),
        ("tokenizer.ggml.bos_token_id", Value::U32(end_of_text_id)),
        ("tokenizer.ggml.eos_token_id", Value::U32(end_of_text_id)),
        ("tokenizer.ggml.add_bos_token", Value::Bool(false)),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_string(), value))
    .collect()
}

fn tensors(model: &Gpt, config: &GptConfig) -> Vec<gguf::Tensor> {
    let width = config.d_model;
    let vocab_size = config.vocab_size + 1;

    // 嵌入矩阵按行存放每个词的向量，正好是 ggml 要的顺序。结束符的向量全为零。
    let mut token_embedding = values(&model.token_embedding.weight);
    token_embedding.resize(vocab_size * width, 0.0);

    let mut tensors = vec![
        tensor("token_embd.weight", &[width, vocab_size], token_embedding),
        tensor(
            "position_embd.weight",
            &[width, config.block_size],
            values(&model.position_embedding.weight),
        ),
    ];

    for (index, block) in model.blocks.iter().enumerate() {
        push_block(&mut tensors, &format!("blk.{index}"), block, width);
    }

    push_norm(&mut tensors, "output_norm", &model.final_norm);

    let mut output_weight = transposed_weight(&model.head);
    output_weight.resize(vocab_size * width, 0.0);
    let mut output_bias = bias(&model.head);
    output_bias.push(NEVER_SAMPLED_BIAS);
    tensors.push(tensor("output.weight", &[width, vocab_size], output_weight));
    tensors.push(tensor("output.bias", &[vocab_size], output_bias));

    tensors
}

fn push_block(tensors: &mut Vec<gguf::Tensor>, prefix: &str, block: &Block, width: usize) {
    push_norm(
        tensors,
        &format!("{prefix}.attn_norm"),
        &block.attention_norm,
    );

    // llama.cpp 把 Q、K、V 三个投影合成一个矩阵，按这个顺序首尾相接。
    let projections = [
        &block.attention.query,
        &block.attention.key,
        &block.attention.value,
    ];
    tensors.push(tensor(
        &format!("{prefix}.attn_qkv.weight"),
        &[width, 3 * width],
        projections
            .iter()
            .flat_map(|linear| transposed_weight(linear))
            .collect(),
    ));
    tensors.push(tensor(
        &format!("{prefix}.attn_qkv.bias"),
        &[3 * width],
        projections.iter().flat_map(|linear| bias(linear)).collect(),
    ));
    push_linear(
        tensors,
        &format!("{prefix}.attn_output"),
        &block.attention.output,
    );

    push_norm(
        tensors,
        &format!("{prefix}.ffn_norm"),
        &block.feed_forward_norm,
    );
    // llama.cpp 的命名里 up 是放大的那一层，down 是缩回来的那一层。
    push_linear(tensors, &format!("{prefix}.ffn_up"), &block.expand);
    push_linear(tensors, &format!("{prefix}.ffn_down"), &block.shrink);
}

fn push_linear(tensors: &mut Vec<gguf::Tensor>, name: &str, linear: &Linear) {
    push_weight(tensors, name, linear);
    let outputs = linear.weight.dims()[1];
    tensors.push(tensor(&format!("{name}.bias"), &[outputs], bias(linear)));
}

/// 写出线性层的权重矩阵 `{name}.weight`。
pub(crate) fn push_weight(tensors: &mut Vec<gguf::Tensor>, name: &str, linear: &Linear) {
    let [inputs, outputs] = linear.weight.dims();
    tensors.push(tensor(
        &format!("{name}.weight"),
        &[inputs, outputs],
        transposed_weight(linear),
    ));
}

fn push_norm(tensors: &mut Vec<gguf::Tensor>, name: &str, norm: &LayerNorm) {
    let scale = values(&norm.gamma);
    let shift = values(norm.beta.as_ref().expect("本项目的 LayerNorm 都带偏置"));
    let width = scale.len();
    tensors.push(tensor(&format!("{name}.weight"), &[width], scale));
    tensors.push(tensor(&format!("{name}.bias"), &[width], shift));
}

pub(crate) fn tensor(name: &str, dimensions: &[usize], values: Vec<f32>) -> gguf::Tensor {
    gguf::Tensor {
        name: name.to_string(),
        dimensions: dimensions.to_vec(),
        values,
    }
}

/// burn 的线性层权重是 `[输入, 输出]`，ggml 要求每个输出的那一组权重连续存放。
fn transposed_weight(linear: &Linear) -> Vec<f32> {
    let transposed = linear.weight.val().transpose();
    tensor_values(transposed)
}

fn bias(linear: &Linear) -> Vec<f32> {
    values(linear.bias.as_ref().expect("本项目的线性层都带偏置"))
}

pub(crate) fn values<const D: usize>(parameter: &Param<Tensor<D>>) -> Vec<f32> {
    tensor_values(parameter.val())
}

/// 把张量读回内存，按行优先顺序展开。
fn tensor_values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .expect("刚转换成 f32 的数据一定能按 f32 读出")
}
