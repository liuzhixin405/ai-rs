//! 把代码模型导出成 llama.cpp 的 `llama` 架构 GGUF 文件。
//!
//! 张量名以 llama.cpp 的 `src/models/llama.cpp` 为准。burn 的 RoPE 按相邻两维旋转，
//! 和该架构一致，权重不用重排。不写 `output.weight`，llama.cpp 会复用词嵌入表。

use std::path::Path;

use burn::nn::RmsNorm;

use crate::bpe::Bpe;
use crate::code_model::{CodeModel, CodeModelConfig, NORM_EPSILON, ROPE_THETA};
use crate::error::Error;
use crate::export::{END_OF_TEXT, push_weight, tensor, values};
use crate::gguf::{self, Value};

/// llama.cpp 里 token 类型的编号。
const TOKEN_TYPE_NORMAL: i32 = 1;
const TOKEN_TYPE_CONTROL: i32 = 3;

pub fn export_code_model(
    path: &Path,
    model: &CodeModel,
    config: &CodeModelConfig,
    bpe: &Bpe,
) -> Result<(), Error> {
    if bpe.vocab_size() > config.vocab_size {
        return Err(Error::InvalidConfig("分词器的词表比模型的词表大"));
    }
    let metadata = metadata(config, bpe);
    let tensors = tensors(model, config);
    gguf::write(path, &metadata, &tensors).map_err(|error| Error::file(path, error))
}

/// GPT-2 分词器的约定：不可见的字节换成可见的替身字符，规则同 llama.cpp 的
/// `unicode_byte_to_utf8_map`。
fn visible_bytes() -> [char; 256] {
    let mut characters = ['\0'; 256];
    let mut substitutes = 256;
    for (byte, character) in (0..=u8::MAX).zip(&mut characters) {
        *character = if matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
            char::from(byte)
        } else {
            let substitute = char::from_u32(substitutes).expect("替身字符的编号都是合法的");
            substitutes += 1;
            substitute
        };
    }
    characters
}

fn metadata(config: &CodeModelConfig, bpe: &Bpe) -> Vec<(String, Value)> {
    let visible = visible_bytes();
    let text_of = |id: usize| -> String {
        bpe.piece(id)
            .iter()
            .map(|&byte| visible[usize::from(byte)])
            .collect()
    };

    // 模型的词表可能比分词器实际用到的大，多出来的位置放占位词。
    let mut tokens: Vec<String> = (0..bpe.end_of_text()).map(text_of).collect();
    tokens.push(END_OF_TEXT.to_string());
    let mut token_types = vec![TOKEN_TYPE_NORMAL; tokens.len() - 1];
    token_types.push(TOKEN_TYPE_CONTROL);
    for id in tokens.len()..config.vocab_size {
        tokens.push(format!("<|unused{id}|>"));
        token_types.push(TOKEN_TYPE_CONTROL);
    }

    let merges = bpe
        .merges()
        .iter()
        .map(|&(left, right)| format!("{} {}", text_of(left as usize), text_of(right as usize)))
        .collect();

    let number = |value: usize| Value::U32(value as u32);
    let end_of_text = number(bpe.end_of_text());
    let end_of_text_again = number(bpe.end_of_text());
    [
        ("general.architecture", Value::String("llama".into())),
        ("general.name", Value::String("ai-rs csharp".into())),
        // 0 表示权重全部是 F32。
        ("general.file_type", Value::U32(0)),
        ("llama.vocab_size", number(config.vocab_size)),
        ("llama.context_length", number(config.block_size)),
        ("llama.embedding_length", number(config.d_model)),
        ("llama.block_count", number(config.n_layer)),
        ("llama.feed_forward_length", number(config.ffn_size)),
        ("llama.attention.head_count", number(config.n_head)),
        ("llama.attention.head_count_kv", number(config.n_head)),
        (
            "llama.attention.layer_norm_rms_epsilon",
            Value::F32(NORM_EPSILON as f32),
        ),
        ("llama.rope.dimension_count", number(config.head_size())),
        ("llama.rope.freq_base", Value::F32(ROPE_THETA)),
        ("tokenizer.ggml.model", Value::String("gpt2".into())),
        ("tokenizer.ggml.pre", Value::String("gpt-2".into())),
        ("tokenizer.ggml.tokens", Value::StringArray(tokens)),
        ("tokenizer.ggml.token_type", Value::I32Array(token_types)),
        ("tokenizer.ggml.merges", Value::StringArray(merges)),
        ("tokenizer.ggml.bos_token_id", end_of_text),
        ("tokenizer.ggml.eos_token_id", end_of_text_again),
        ("tokenizer.ggml.add_bos_token", Value::Bool(false)),
        // 默认会在解码时删掉标点前的空格，代码不能这样改。
        ("tokenizer.ggml.clean_spaces", Value::Bool(false)),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_string(), value))
    .collect()
}

fn tensors(model: &CodeModel, config: &CodeModelConfig) -> Vec<gguf::Tensor> {
    let width = config.d_model;
    let mut tensors = vec![tensor(
        "token_embd.weight",
        &[width, config.vocab_size],
        values(&model.token_embedding.weight),
    )];

    for (index, block) in model.blocks.iter().enumerate() {
        let name = |part: &str| format!("blk.{index}.{part}");
        push_norm(&mut tensors, &name("attn_norm"), &block.attention_norm);
        push_weight(&mut tensors, &name("attn_q"), &block.query);
        push_weight(&mut tensors, &name("attn_k"), &block.key);
        push_weight(&mut tensors, &name("attn_v"), &block.value);
        push_weight(&mut tensors, &name("attn_output"), &block.output);
        push_norm(&mut tensors, &name("ffn_norm"), &block.feed_forward_norm);
        push_weight(&mut tensors, &name("ffn_gate"), &block.gated.linear_inner);
        push_weight(&mut tensors, &name("ffn_up"), &block.gated.linear_outer);
        push_weight(&mut tensors, &name("ffn_down"), &block.shrink);
    }

    push_norm(&mut tensors, "output_norm", &model.final_norm);
    tensors
}

fn push_norm(tensors: &mut Vec<gguf::Tensor>, name: &str, norm: &RmsNorm) {
    let scale = values(&norm.gamma);
    let width = scale.len();
    tensors.push(tensor(&format!("{name}.weight"), &[width], scale));
}
