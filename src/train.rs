//! 训练循环和验证损失。

use std::time::Instant;

use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{GradientsAccumulator, GradientsParams};
use burn::tensor::{Device, Int, Tensor};

use crate::data::{Batch, Dataset, sample_batch};
use crate::error::Error;
use crate::model::{Gpt, GptConfig};
use crate::optimizer::Optimizer;
use crate::resume::{self, Progress};
use crate::rng::Rng;

pub use crate::resume::ResumePolicy;

/// 验证时平均多少批。批次固定，所以不同时刻的验证损失可以直接比较。
const EVALUATION_BATCHES: usize = 50;

/// 能被这里的训练循环训练的模型。
pub trait LanguageModel: Module {
    /// 模型一次最多能看多少个词元。
    fn block_size(&self) -> usize;

    /// 输入 `[batch, length]` 的词元编号，输出 `[batch, length, vocab_size]` 的打分。
    fn logits(&self, inputs: Tensor<2, Int>) -> Tensor<3>;
}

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
    /// 每次更新参数前累积几批梯度。显存放不下大批量时用。
    pub accumulation_steps: usize,
    /// 只作用于矩阵参数。
    pub weight_decay: f32,
    /// AdamW 的二阶动量系数。
    pub beta_2: f32,
    /// 全部梯度合在一起的范数上限，超过时整体缩小。
    pub max_gradient_norm: f32,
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
            accumulation_steps: 1,
            weight_decay: 0.1,
            beta_2: 0.95,
            max_gradient_norm: 1.0,
        }
    }
}

pub struct TrainOutcome<M = Gpt> {
    /// 不带梯度的模型，可直接用于推理和保存。
    pub model: M,
    /// 第一步（参数还没更新过）的训练损失。
    pub first_loss: f32,
    /// 最后一步的训练损失。
    pub last_loss: f32,
    pub validation_loss: f32,
}

/// 从头训练字符模型，不保存断点。
pub fn train(
    model_config: &GptConfig,
    config: &TrainConfig,
    dataset: &Dataset,
    device: &Device,
) -> Result<TrainOutcome, Error> {
    train_model(
        |training_device| model_config.init(training_device),
        config,
        dataset,
        device,
        None,
    )
}

/// 训练 `init` 建出的模型。给了 `policy` 时定期保存断点，并从目录里已有的断点继续。
pub fn train_model<M: LanguageModel>(
    init: impl FnOnce(&Device) -> M,
    config: &TrainConfig,
    dataset: &Dataset,
    device: &Device,
    policy: Option<&ResumePolicy>,
) -> Result<TrainOutcome<M>, Error> {
    check_config(config, policy)?;

    let training_device = device.clone().autodiff();
    training_device.seed(config.seed);
    let mut model = init(&training_device);
    let block_size = model.block_size();

    // 验证要到训练结束才做。先检查两份数据都够长，免得训练完了才报错、模型也没存下来。
    let needed = block_size + 1;
    for tokens in [&dataset.train, &dataset.validation] {
        if tokens.len() < needed {
            return Err(Error::TextTooShort {
                length: tokens.len(),
                needed,
            });
        }
    }

    let mut optimizer =
        Optimizer::new(config.beta_2, config.weight_decay, config.max_gradient_norm);
    let mut progress = Progress {
        step: 0,
        rng_state: config.seed,
        first_loss: f32::NAN,
    };
    // 改了下面任何一项，从旧断点继续就不再是同一次训练。
    let run = format!(
        "steps={} batch={} accumulation={} lr={} warmup={} seed={} decay={} beta2={} clip={} \
         block={block_size} parameters={} tokens={}",
        config.steps,
        config.batch_size,
        config.accumulation_steps,
        config.learning_rate,
        config.warmup_steps,
        config.seed,
        config.weight_decay,
        config.beta_2,
        config.max_gradient_norm,
        model.num_params(),
        dataset.train.len(),
    );
    if let Some(policy) = policy {
        let (loaded_model, saved) = resume::load(&policy.directory, &run, model, &mut optimizer)?;
        model = loaded_model;
        if let Some(saved) = saved {
            println!("从第 {} 步继续训练", saved.step);
            progress = saved;
        }
    }

    let mut rng = Rng::new(progress.rng_state);
    let end = policy
        .and_then(|policy| policy.stop_after)
        .map_or(config.steps, |stop_after| stop_after.min(config.steps));
    let mut last_loss = f32::NAN;
    let mut last_report = (Instant::now(), progress.step);

    for step in progress.step..end {
        let is_logged = step % config.log_every == 0;
        // 读回损失要等显卡算完，会拖慢训练，所以只在需要的步读。
        let needs_loss = step == 0 || step + 1 == end || is_logged;
        let mut losses = Vec::new();
        let mut accumulator = GradientsAccumulator::new();
        for _ in 0..config.accumulation_steps {
            let batch = sample_batch(
                &dataset.train,
                config.batch_size,
                block_size,
                &mut rng,
                &training_device,
            )?;
            let loss = batch_loss(&model, batch) / config.accumulation_steps as f32;
            if needs_loss {
                losses.push(loss.clone().into_scalar::<f32>());
            }
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            accumulator.accumulate(&model, gradients);
        }

        if needs_loss {
            let value: f32 = losses.iter().sum();
            if step == 0 {
                progress.first_loss = value;
            }
            last_loss = value;
            let (since, from_step) = last_report;
            let tokens =
                (step + 1 - from_step) * config.accumulation_steps * config.batch_size * block_size;
            println!(
                "step {step}/{}: train loss {value:.4}，{:.0} 词元/秒",
                config.steps,
                tokens as f64 / since.elapsed().as_secs_f64()
            );
            last_report = (Instant::now(), step + 1);
        }

        model = optimizer
            .step(learning_rate_at(step, config), model, accumulator.grads())
            .ok_or(Error::NonFiniteGradient { step })?;

        if let Some(policy) = policy {
            let completed = step + 1;
            if completed % policy.save_every == 0 || completed == end {
                progress.step = completed;
                progress.rng_state = rng.state();
                resume::save(&policy.directory, &run, &progress, &model, &optimizer)?;
            }
        }
    }

    let model = model.valid();
    let validation_loss = evaluate(
        &model,
        &dataset.validation,
        block_size,
        config.batch_size,
        device,
    )?;

    Ok(TrainOutcome {
        model,
        first_loss: progress.first_loss,
        last_loss,
        validation_loss,
    })
}

fn check_config(config: &TrainConfig, policy: Option<&ResumePolicy>) -> Result<(), Error> {
    let rules = [
        (config.steps > 0, "steps 必须大于 0"),
        (config.batch_size > 0, "batch_size 必须大于 0"),
        (config.log_every > 0, "log_every 必须大于 0"),
        (
            config.accumulation_steps > 0,
            "accumulation_steps 必须大于 0",
        ),
        (
            config.max_gradient_norm > 0.0,
            "max_gradient_norm 必须大于 0",
        ),
        (
            policy.is_none_or(|policy| policy.save_every > 0),
            "save_every 必须大于 0",
        ),
    ];
    match rules.into_iter().find(|(holds, _)| !holds) {
        Some((_, reason)) => Err(Error::InvalidConfig(reason)),
        None => Ok(()),
    }
}

/// 在固定的若干批数据上计算平均损失。
pub fn evaluate<M: LanguageModel>(
    model: &M,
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
fn batch_loss<M: LanguageModel>(model: &M, batch: Batch) -> Tensor<1> {
    let logits = model.logits(batch.inputs);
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
