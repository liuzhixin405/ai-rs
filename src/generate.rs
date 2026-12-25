//! 按模型给出的概率逐字生成文本。

use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::error::Error;
use crate::model::{Gpt, GptConfig};
use crate::rng::Rng;
use crate::tokenizer::Tokenizer;

#[derive(Clone, Copy, Debug)]
pub struct GenerateConfig {
    /// 在开头之后新生成多少个字符。
    pub length: usize,
    /// 越小越保守，越大越随机，必须大于 0。
    pub temperature: f32,
    pub seed: u64,
}

/// 返回开头加上新生成的字符。
pub fn generate(
    model: &Gpt,
    model_config: &GptConfig,
    tokenizer: &Tokenizer,
    prompt: &str,
    config: &GenerateConfig,
    device: &Device,
) -> Result<String, Error> {
    let mut ids = tokenizer.encode(prompt)?;
    if ids.is_empty() {
        return Err(Error::EmptyPrompt);
    }

    let mut rng = Rng::new(config.seed);
    for _ in 0..config.length {
        // 模型最多看 block_size 个字符，只把最近的那些送进去。
        let start = ids.len().saturating_sub(model_config.block_size);
        let context: Vec<i64> = ids[start..].iter().map(|&id| id as i64).collect();
        let context_length = context.len();
        let input =
            Tensor::<2, Int>::from_data(TensorData::new(context, [1, context_length]), device);

        // 只需要最后一个位置的打分，它预测的是下一个字符。
        let logits = model
            .forward(input)
            .narrow(1, context_length - 1, 1)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("刚转换成 f32 的数据一定能按 f32 读出");

        ids.push(sample(&logits, config.temperature, &mut rng));
    }

    Ok(tokenizer.decode(&ids))
}

/// 对打分做带温度的 softmax，再按概率抽一个编号。
pub(crate) fn sample(logits: &[f32], temperature: f32, rng: &mut Rng) -> usize {
    // 减去最大值不改变概率，但能避免指数运算溢出。
    let largest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = logits
        .iter()
        .map(|&logit| ((logit - largest) / temperature).exp())
        .collect();

    let mut remaining = rng.unit() * weights.iter().sum::<f32>();
    for (id, &weight) in weights.iter().enumerate() {
        remaining -= weight;
        if remaining < 0.0 {
            return id;
        }
    }
    // 浮点舍入可能让 remaining 停在 0 附近，这时取最后一个。
    weights.len() - 1
}
