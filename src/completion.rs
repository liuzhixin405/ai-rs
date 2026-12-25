//! 代码模型的续写，以及判断续写出的代码块有没有闭合。

use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::generate::sample;
use crate::rng::Rng;
use crate::train::LanguageModel;

#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    /// 0 表示每次取打分最高的词元（贪心）；否则越大越随机。
    pub temperature: f32,
    pub seed: u64,
    pub maximum_tokens: usize,
}

/// 在 `prompt` 后续写，返回新生成的词元。
///
/// 遇到 `end_of_text`、达到上限或 `is_done` 对已生成部分返回 `true` 时停止。
/// `prompt` 不能为空。
pub fn continue_tokens<M: LanguageModel>(
    model: &M,
    prompt: &[usize],
    end_of_text: usize,
    sampling: &Sampling,
    device: &Device,
    mut is_done: impl FnMut(&[usize]) -> bool,
) -> Vec<usize> {
    let mut rng = Rng::new(sampling.seed);
    let mut ids = prompt.to_vec();
    while ids.len() - prompt.len() < sampling.maximum_tokens {
        // 模型最多看 block_size 个词元，只把最近的那些送进去。
        let context = &ids[ids.len().saturating_sub(model.block_size())..];
        let length = context.len();
        let context: Vec<i64> = context.iter().map(|&id| id as i64).collect();
        let input = Tensor::<2, Int>::from_data(TensorData::new(context, [1, length]), device);
        let scores = model
            .logits(input)
            .narrow(1, length - 1, 1)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("刚转换成 f32 的数据一定能按 f32 读出");

        let next = if sampling.temperature == 0.0 {
            highest(&scores)
        } else {
            sample(&scores, sampling.temperature, &mut rng)
        };
        if next == end_of_text {
            break;
        }
        ids.push(next);
        if is_done(&ids[prompt.len()..]) {
            break;
        }
    }
    ids.split_off(prompt.len())
}

/// 打分最高的编号；并列时取靠前的。
fn highest(scores: &[f32]) -> usize {
    let mut best = 0;
    for (id, &score) in scores.iter().enumerate() {
        if score > scores[best] {
            best = id;
        }
    }
    best
}

/// 第一个 `{` 对应的 `}` 之后的字节位置；还没闭合时返回 `None`。
///
/// 字符串、字符和注释里的花括号不算。只用来决定续写到哪里为止，语法是否正确另外检查。
pub fn closed_block_end(code: &str) -> Option<usize> {
    let bytes = code.as_bytes();
    let mut depth = 0usize;
    let mut index = 0;
    while index < bytes.len() {
        let rest = &bytes[index..];
        if rest.starts_with(b"//") {
            index += rest.iter().position(|&byte| byte == b'\n')?;
        } else if rest.starts_with(b"/*") {
            index += 2 + code[index + 2..].find("*/")? + 2;
            continue;
        } else if rest.starts_with(b"@\"") || rest.starts_with(b"$@\"") || rest.starts_with(b"@$\"")
        {
            // 逐字字符串里两个引号表示一个引号，当成两段相邻的字符串处理结果相同。
            let open = index + code[index..].find('"')? + 1;
            index = open + code[open..].find('"')? + 1;
            continue;
        } else if bytes[index] == b'"' || bytes[index] == b'\'' {
            index = closing_quote(bytes, index)?;
        } else if bytes[index] == b'{' {
            depth += 1;
        } else if bytes[index] == b'}' && depth > 0 {
            depth -= 1;
            if depth == 0 {
                return Some(index + 1);
            }
        }
        index += 1;
    }
    None
}

/// 普通字符串或字符字面量结束引号的位置。
fn closing_quote(bytes: &[u8], open: usize) -> Option<usize> {
    let mut index = open + 1;
    while index < bytes.len() {
        match bytes[index] {
            b'\\' => index += 2,
            byte if byte == bytes[open] => return Some(index),
            // 这类字面量不能跨行，到行尾就算结束。
            b'\n' => return Some(index),
            _ => index += 1,
        }
    }
    None
}
