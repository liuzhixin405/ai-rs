//! 训练循环的验收测试：AC-12 断点续训，AC-18 异常停训。

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, MutexGuard, PoisonError};

use ai_rs::code_model::{CodeModel, CodeModelConfig};
use ai_rs::data::Dataset;
use ai_rs::default_device;
use ai_rs::error::Error;
use ai_rs::tokenizer::Tokenizer;
use ai_rs::train::{ResumePolicy, TrainConfig, TrainOutcome, train_model};
use burn::module::Module;
use burn::tensor::{Int, Tensor, TensorData};

/// 设了这个环境变量时，测试进程只做训练的一段，用来模拟“退出后重新启动”。
const PHASE_DIRECTORY: &str = "AI_RS_RESUME_DIRECTORY";
const PHASE_STOP_AFTER: &str = "AI_RS_RESUME_STOP_AFTER";

/// 显卡的随机种子是整个进程共用的，同时训练会打乱彼此的参数初始化，所以逐个进行。
static TRAINING: Mutex<()> = Mutex::new(());

fn train_exclusively() -> MutexGuard<'static, ()> {
    // 另一个测试失败后锁会被标记为中毒，这里照常使用即可。
    TRAINING.lock().unwrap_or_else(PoisonError::into_inner)
}

fn dataset_and_config() -> (Dataset, CodeModelConfig) {
    let text = "To be, or not to be, that is the question. ".repeat(40);
    let tokenizer = Tokenizer::from_text(&text);
    let dataset = Dataset::split(tokenizer.encode(&text).unwrap());
    let model_config = CodeModelConfig {
        vocab_size: tokenizer.vocab_size(),
        block_size: 32,
        n_layer: 2,
        n_head: 4,
        d_model: 64,
        ffn_size: 128,
    };
    (dataset, model_config)
}

fn train_config() -> TrainConfig {
    TrainConfig {
        steps: 20,
        batch_size: 8,
        learning_rate: 1e-2,
        warmup_steps: 4,
        log_every: 5,
        accumulation_steps: 2,
        ..TrainConfig::default()
    }
}

/// 训练并保存断点；`stop_after` 之后停下。
fn run_phase(directory: &Path, stop_after: Option<usize>) -> TrainOutcome<CodeModel> {
    let (dataset, model_config) = dataset_and_config();
    let policy = ResumePolicy {
        directory: directory.to_path_buf(),
        save_every: 7,
        stop_after,
    };
    train_model(
        |device| model_config.init(device),
        &train_config(),
        &dataset,
        &default_device(),
        Some(&policy),
    )
    .unwrap()
}

fn outputs(model: &CodeModel) -> Vec<f32> {
    let ids: Vec<i64> = (0..16).map(|index| index % 10).collect();
    let input = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, 16]), &default_device());
    let mut values = model
        .forward(input)
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap();
    // 参数总数也对上，免得比较了两个不同结构的模型。
    values.push(model.num_params() as f32);
    values
}

fn temporary_directory(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("ai-rs-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&path);
    path
}

/// 子进程入口：没有设环境变量时什么也不做。
#[test]
fn resume_phase() {
    let Ok(directory) = std::env::var(PHASE_DIRECTORY) else {
        return;
    };
    let stop_after = std::env::var(PHASE_STOP_AFTER).unwrap().parse().unwrap();
    run_phase(Path::new(&directory), Some(stop_after));
}

#[test]
fn ac12_resume_matches_uninterrupted() {
    let _guard = train_exclusively();
    let continuous_directory = temporary_directory("ac12-continuous");
    let resumed_directory = temporary_directory("ac12-resumed");

    let continuous = run_phase(&continuous_directory, None);
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["resume_phase", "--exact", "--nocapture"])
        .env(PHASE_DIRECTORY, &resumed_directory)
        .env(PHASE_STOP_AFTER, "10")
        .status()
        .unwrap();
    assert!(status.success());
    assert!(resumed_directory.join("state.json").exists());
    let resumed = run_phase(&resumed_directory, None);

    assert!(
        (continuous.last_loss - resumed.last_loss).abs() < 1e-5,
        "最终损失不同：{} 与 {}",
        continuous.last_loss,
        resumed.last_loss
    );
    assert_eq!(continuous.first_loss, resumed.first_loss);
    for (expected, actual) in outputs(&continuous.model)
        .iter()
        .zip(outputs(&resumed.model))
    {
        assert!((expected - actual).abs() < 1e-5, "{expected} 与 {actual}");
    }

    fs::remove_dir_all(continuous_directory).unwrap();
    fs::remove_dir_all(resumed_directory).unwrap();
}

#[test]
fn ac18_nonfinite_gradient_stops_training() {
    let _guard = train_exclusively();
    let (dataset, model_config) = dataset_and_config();
    // 这么大的学习率一步就让参数超出 f32 的范围。
    let config = TrainConfig {
        learning_rate: 1e39,
        warmup_steps: 0,
        ..train_config()
    };

    let result = train_model(
        |device| model_config.init(device),
        &config,
        &dataset,
        &default_device(),
        None,
    );

    match result {
        Err(Error::NonFiniteGradient { step }) => assert!(step > 0 && step < 5, "第 {step} 步"),
        Err(other) => panic!("应当因为梯度异常停训，实际是 {other}"),
        Ok(outcome) => panic!("应当停训，实际跑完了，损失 {}", outcome.last_loss),
    }
}
