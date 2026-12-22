//! 训练集 / 验证集切分和随机取批。

use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::error::Error;
use crate::rng::Rng;

/// 语料前 90% 用于训练，其余用于验证。
pub struct Dataset {
    pub train: Vec<usize>,
    pub validation: Vec<usize>,
}

/// 一批样本，两个张量的形状都是 `[batch_size, block_size]`。
pub struct Batch {
    pub inputs: Tensor<2, Int>,
    /// 每个位置应该预测出的下一个字符，即 `inputs` 在原文中右移一位。
    pub targets: Tensor<2, Int>,
}

impl Dataset {
    pub fn split(tokens: Vec<usize>) -> Self {
        let train_length = tokens.len() * 9 / 10;
        let mut train = tokens;
        let validation = train.split_off(train_length);
        Dataset { train, validation }
    }
}

/// 从 `tokens` 中随机截取 `batch_size` 段长度为 `block_size` 的片段。
pub fn sample_batch(
    tokens: &[usize],
    batch_size: usize,
    block_size: usize,
    rng: &mut Rng,
    device: &Device,
) -> Result<Batch, Error> {
    // 目标比输入多往后看一个字符，所以至少要 block_size + 1 个。
    let needed = block_size + 1;
    if tokens.len() < needed {
        return Err(Error::TextTooShort {
            length: tokens.len(),
            needed,
        });
    }

    let mut inputs = Vec::with_capacity(batch_size * block_size);
    let mut targets = Vec::with_capacity(batch_size * block_size);
    for _ in 0..batch_size {
        let start = rng.below(tokens.len() - block_size);
        let window = &tokens[start..start + needed];
        inputs.extend(window[..block_size].iter().map(|&id| id as i64));
        targets.extend(window[1..].iter().map(|&id| id as i64));
    }

    let shape = [batch_size, block_size];
    Ok(Batch {
        inputs: Tensor::from_data(TensorData::new(inputs, shape), device),
        targets: Tensor::from_data(TensorData::new(targets, shape), device),
    })
}
