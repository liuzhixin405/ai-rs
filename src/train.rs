//! 训练循环和验证损失。

use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::{Device, Tensor};

use crate::data::{Batch, Dataset, sample_batch};
use crate::error::Error;
use crate::model::{Gpt, GptConfig};
use crate::rng::Rng;

/// 验证时平均多少批。批次固定，所以不同时刻的验证损失可以直接比较。
const EVALUATION_BATCHES: usize = 50;

#[derive(Clone, Copy, Debug)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    /// 预热结束时的学习率，之后按余弦曲线降到它的十分之一。
    pub learning_rate: f64,
    pub warmup_steps: usize,
    /// 每隔多少步打印一次进度。
    pub log_every: usize,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            steps: 5000,
            batch_size: 64,
            learning_rate: 1e-3,
            warmup_steps: 100,
            log_every: 250,
            seed: 1337,
        }
    }
}

pub struct TrainOutcome {
    /// 不带梯度的模型，可直接用于推理和保存。
    pub model: Gpt,
    /// 第一步（参数还没更新过）的训练损失。
    pub first_loss: f32,
    /// 最后一步的训练损失。
    pub last_loss: f32,
    pub validation_loss: f32,
}

pub fn train(
    model_config: &GptConfig,
    config: &TrainConfig,
    dataset: &Dataset,
    device: &Device,
) -> Result<TrainOutcome, Error> {
    if config.steps == 0 {
        return Err(Error::InvalidConfig("steps 必须大于 0"));
    }
    if config.log_every == 0 {
        return Err(Error::InvalidConfig("log_every 必须大于 0"));
    }

    // 验证要到训练结束才做。先检查两份数据都够长，免得训练完了才报错、模型也没存下来。
    let needed = model_config.block_size + 1;
    for tokens in [&dataset.train, &dataset.validation] {
        if tokens.len() < needed {
            return Err(Error::TextTooShort {
                length: tokens.len(),
                needed,
            });
        }
    }

    let training_device = device.clone().autodiff();
    training_device.seed(config.seed);

    let mut model = model_config.init(&training_device);
    let mut optimizer = AdamWConfig::new().init();
    let mut rng = Rng::new(config.seed);
    let mut first_loss = f32::NAN;
    let mut last_loss = f32::NAN;

    for step in 0..config.steps {
        let batch = sample_batch(
            &dataset.train,
            config.batch_size,
            model_config.block_size,
            &mut rng,
            &training_device,
        )?;
        let loss = batch_loss(&model, batch);

        // 读回损失要等 GPU 算完，会拖慢训练，所以只在需要的步读。
        let is_first = step == 0;
        let is_last = step + 1 == config.steps;
        let is_logged = step % config.log_every == 0;
        if is_first || is_last || is_logged {
            let value = loss.clone().into_scalar::<f32>();
            if is_first {
                first_loss = value;
            }
            if is_last {
                last_loss = value;
            }
            println!("step {step}/{}: train loss {value:.4}", config.steps);
        }

        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(learning_rate_at(step, config), model, gradients);
    }

    let model = model.valid();
    let validation_loss = evaluate(
        &model,
        &dataset.validation,
        model_config.block_size,
        config.batch_size,
        device,
    )?;

    Ok(TrainOutcome {
        model,
        first_loss,
        last_loss,
        validation_loss,
    })
}

/// 在固定的若干批数据上计算平均损失。
pub fn evaluate(
    model: &Gpt,
    tokens: &[usize],
    block_size: usize,
    batch_size: usize,
    device: &Device,
) -> Result<f32, Error> {
    let mut rng = Rng::new(0);
    let mut total = 0.0;
    for _ in 0..EVALUATION_BATCHES {
        let batch = sample_batch(tokens, batch_size, block_size, &mut rng, device)?;
        total += batch_loss(model, batch).into_scalar::<f32>();
    }
    Ok(total / EVALUATION_BATCHES as f32)
}

/// 一批数据上所有位置的平均交叉熵。
fn batch_loss(model: &Gpt, batch: Batch) -> Tensor<1> {
    let logits = model.forward(batch.inputs);
    let [batch_size, length, vocab_size] = logits.dims();
    let positions = batch_size * length;

    let loss_function = CrossEntropyLossConfig::new().init(&logits.device());
    loss_function.forward(
        logits.reshape([positions, vocab_size]),
        batch.targets.reshape([positions]),
    )
}

/// 先线性预热，再按余弦曲线下降到峰值的十分之一。
fn learning_rate_at(step: usize, config: &TrainConfig) -> f64 {
    let peak = config.learning_rate;
    if step < config.warmup_steps {
        return peak * (step + 1) as f64 / config.warmup_steps as f64;
    }

    let floor = peak / 10.0;
    let decay_steps = config.steps.saturating_sub(config.warmup_steps).max(1);
    let progress = (step - config.warmup_steps) as f64 / decay_steps as f64;
    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    floor + (peak - floor) * cosine
}
