//! 用真实语料和训练好的模型做的验收：AC-15 速度，AC-16 质量，AC-17 语法通过率。
//!
//! 需要先准备数据并训练，所以默认忽略。准备好 `data/code` 和 `out-code` 后运行：
//! `cargo test --release --test quality -- --ignored --test-threads=1 --nocapture`
//! 数据和模型在别处时用环境变量 `AI_RS_DATA`、`AI_RS_MODEL` 指定。

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ai_rs::baseline::bigram_loss;
use ai_rs::code_model::CodeModelConfig;
use ai_rs::method_eval::{check_syntax, write_method_samples};
use ai_rs::train::{TrainConfig, evaluate, train_model};
use ai_rs::{code_checkpoint, corpus, default_device};

const BATCH_SIZE: usize = 32;

fn directory(variable: &str, default: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    root.join(std::env::var(variable).unwrap_or_else(|_| default.to_string()))
}

#[test]
#[ignore = "需要准备好的语料"]
fn ac15_training_speed() {
    let (bpe, dataset) = corpus::load(&directory("AI_RS_DATA", "data/code")).unwrap();
    let model_config = CodeModelConfig::ten_million(bpe.vocab_size());
    let config = TrainConfig {
        steps: 200,
        batch_size: BATCH_SIZE,
        learning_rate: 6e-4,
        warmup_steps: 20,
        log_every: 50,
        ..TrainConfig::default()
    };

    let started = Instant::now();
    train_model(
        |device| model_config.init(device),
        &config,
        &dataset,
        &default_device(),
        None,
    )
    .unwrap();
    // 包含首次编译计算核和最后的验证，所以是偏保守的估计。
    let seconds = started.elapsed().as_secs_f64();
    let tokens = (config.steps * BATCH_SIZE * model_config.block_size) as f64;
    let hours = seconds * 100_000_000.0 / tokens / 3600.0;
    println!("200 步用时 {seconds:.0} 秒，推算 1 亿词元需要 {hours:.1} 小时");
    assert!(hours <= 14.0, "推算 {hours:.1} 小时，超过 14 小时");
}

#[test]
#[ignore = "需要训练好的模型"]
fn ac16_beats_bigram() {
    let device = default_device();
    let (model, config, _) =
        code_checkpoint::load(&directory("AI_RS_MODEL", "out-code"), &device).unwrap();
    let (_, dataset) = corpus::load(&directory("AI_RS_DATA", "data/code")).unwrap();

    let loss = evaluate(
        &model,
        &dataset.validation,
        config.block_size,
        BATCH_SIZE,
        &device,
    )
    .unwrap();
    let baseline = bigram_loss(&dataset.train, &dataset.validation, config.vocab_size);
    println!("验证损失 {loss:.4}，bigram 基线 {baseline:.4}");
    assert!(f64::from(loss) < baseline);
}

#[test]
#[ignore = "需要训练好的模型和 .NET SDK"]
fn ac17_syntax_pass_rate() {
    let device = default_device();
    let model_directory = directory("AI_RS_MODEL", "out-code");
    let (model, _, bpe) = code_checkpoint::load(&model_directory, &device).unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let signatures = fs::read_to_string(root.join("eval/method-signatures.txt")).unwrap();
    let signatures: Vec<&str> = signatures.lines().filter(|line| !line.is_empty()).collect();
    assert_eq!(signatures.len(), 100);

    let samples = model_directory.join("samples");
    write_method_samples(&model, &bpe, &signatures, &samples, &device).unwrap();
    let (passed, total) = check_syntax(root, &samples).unwrap();
    println!("语法通过 {passed}/{total}");
    assert_eq!(total, 100);
    assert!(passed >= 30, "只通过 {passed} 个");
}
