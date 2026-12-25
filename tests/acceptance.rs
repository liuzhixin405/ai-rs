//! 验收测试，每个测试对应一条验收标准（AC-n）。
//!
//! 单条运行：`cargo test --release <测试名>`

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ai_rs::data::{Dataset, sample_batch};
use ai_rs::error::Error;
use ai_rs::generate::{GenerateConfig, generate};
use ai_rs::model::{Gpt, GptConfig};
use ai_rs::rng::Rng;
use ai_rs::tokenizer::Tokenizer;
use ai_rs::train::{TrainConfig, train};
use ai_rs::{checkpoint, default_device};
use burn::tensor::{Device, Int, Tensor, TensorData};

#[test]
fn ac1_tokenizer() {
    let tokenizer = Tokenizer::from_text("hello");

    assert_eq!(tokenizer.characters(), ['e', 'h', 'l', 'o']);
    let ids = tokenizer.encode("hello").unwrap();
    assert_eq!(tokenizer.decode(&ids), "hello");
    assert!(matches!(
        tokenizer.encode("z"),
        Err(Error::UnknownCharacter('z'))
    ));
}

#[test]
fn ac2_batch() {
    let device = default_device();
    // 编号就是下标，便于检查切分位置和右移关系。
    let dataset = Dataset::split((0..1000).collect());
    assert_eq!(dataset.train, (0..900).collect::<Vec<_>>());
    assert_eq!(dataset.validation, (900..1000).collect::<Vec<_>>());

    let batch = sample_batch(&dataset.train, 4, 8, &mut Rng::new(1), &device).unwrap();

    assert_eq!(batch.inputs.dims(), [4, 8]);
    assert_eq!(batch.targets.dims(), [4, 8]);
    let inputs = integers(batch.inputs);
    let targets = integers(batch.targets);
    for (input, target) in inputs.iter().zip(&targets) {
        assert_eq!(*target, input + 1);
    }
}

#[test]
fn ac3_causal() {
    let device = default_device();
    let config = tiny_config(10);
    let model = config.init(&device);

    let first = logits(&model, &[1, 2, 3, 4, 5, 6, 7, 8], &device);
    let second = logits(&model, &[1, 2, 3, 4, 5, 9, 0, 9], &device);

    let shared = 5 * config.vocab_size;
    assert_close(&first[..shared], &second[..shared]);
    // 反过来确认模型确实在看输入，否则上面的断言没有意义。
    assert_ne!(first[shared..], second[shared..]);
}

#[test]
fn ac4_overfit() {
    let text = "To be, or not to be, that is the question. ".repeat(20);
    let tokenizer = Tokenizer::from_text(&text);
    let dataset = Dataset::split(tokenizer.encode(&text).unwrap());
    let model_config = tiny_config(tokenizer.vocab_size());
    let config = TrainConfig {
        steps: 200,
        batch_size: 16,
        learning_rate: 1e-2,
        warmup_steps: 10,
        log_every: 50,
        seed: 1,
        ..TrainConfig::default()
    };

    let outcome = train(&model_config, &config, &dataset, &default_device()).unwrap();

    let uniform_loss = (tokenizer.vocab_size() as f32).ln();
    assert!(
        (outcome.first_loss - uniform_loss).abs() < 1.0,
        "初始损失 {} 应接近 {uniform_loss}",
        outcome.first_loss
    );
    assert!(outcome.last_loss < 0.1, "最终损失 {}", outcome.last_loss);
}

#[test]
fn ac5_checkpoint() {
    let device = default_device();
    let directory = TemporaryDirectory::new("ac5");
    let tokenizer = Tokenizer::from_text("abcdefghij");
    let config = tiny_config(tokenizer.vocab_size());
    let model = config.init(&device);
    let input = [1, 2, 3, 4];
    let before = logits(&model, &input, &device);

    checkpoint::save(&directory.path, &model, &config, &tokenizer).unwrap();
    let loaded = checkpoint::load(&directory.path, &device).unwrap();

    assert_eq!(loaded.model_config, config);
    assert_eq!(loaded.tokenizer.characters(), tokenizer.characters());
    assert_close(&before, &logits(&loaded.model, &input, &device));

    let missing = directory.path.join("missing");
    let message = match checkpoint::load(&missing, &device) {
        Ok(_) => panic!("不存在的目录应当报错"),
        Err(error) => error.to_string(),
    };
    assert!(message.contains("missing"), "错误信息缺少路径：{message}");
}

#[test]
fn ac6_generate() {
    let device = default_device();
    let tokenizer = Tokenizer::from_text("ROMEO: abcdefg\n");
    let model_config = GptConfig {
        block_size: 128,
        ..tiny_config(tokenizer.vocab_size())
    };
    let model = model_config.init(&device);
    // 开头 6 个字符加 200 个新字符，会超过 128 的上下文长度。
    let config = GenerateConfig {
        length: 200,
        temperature: 1.0,
        seed: 7,
    };
    let run = || {
        generate(
            &model,
            &model_config,
            &tokenizer,
            "ROMEO:",
            &config,
            &device,
        )
        .unwrap()
    };

    let text = run();

    assert!(text.starts_with("ROMEO:"));
    assert_eq!(text.chars().count(), 206);
    assert!(tokenizer.encode(&text).is_ok());
    assert_eq!(text, run());
}

#[test]
#[ignore = "需要 data/input.txt，训练耗时长"]
fn ac7_train_quality() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data_path = root.join("data/input.txt");
    let text = fs::read_to_string(&data_path)
        .unwrap_or_else(|error| panic!("读不了 {}：{error}", data_path.display()));
    let tokenizer = Tokenizer::from_text(&text);
    let dataset = Dataset::split(tokenizer.encode(&text).unwrap());
    let model_config = GptConfig::small(tokenizer.vocab_size());

    let started = Instant::now();
    let outcome = train(
        &model_config,
        &TrainConfig::default(),
        &dataset,
        &default_device(),
    )
    .unwrap();
    let elapsed = started.elapsed();

    // 训练很贵，保留结果供 generate 子命令使用。
    checkpoint::save(&root.join("out"), &outcome.model, &model_config, &tokenizer).unwrap();
    println!(
        "验证损失 {:.4}，用时 {:.0} 秒",
        outcome.validation_loss,
        elapsed.as_secs_f64()
    );
    assert!(
        outcome.validation_loss < 1.70,
        "验证损失 {}",
        outcome.validation_loss
    );
    assert!(elapsed < Duration::from_secs(60 * 60), "用时 {elapsed:?}");
}

/// 测试用的小模型，几秒内就能算完。
fn tiny_config(vocab_size: usize) -> GptConfig {
    GptConfig {
        vocab_size,
        block_size: 32,
        n_layer: 2,
        n_head: 4,
        d_model: 64,
    }
}

fn integers(tensor: Tensor<2, Int>) -> Vec<i64> {
    tensor
        .into_data()
        .convert::<i64>()
        .try_into_vec::<i64>()
        .unwrap()
}

/// 单条序列的全部打分，按位置依次排列。
fn logits(model: &Gpt, ids: &[i64], device: &Device) -> Vec<f32> {
    let input = Tensor::<2, Int>::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), device);
    model
        .forward(input)
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

fn assert_close(expected: &[f32], actual: &[f32]) {
    assert_eq!(expected.len(), actual.len());
    for (index, (left, right)) in expected.iter().zip(actual).enumerate() {
        assert!(
            (left - right).abs() < 1e-4,
            "第 {index} 个值不同：{left} 与 {right}"
        );
    }
}

/// 系统临时目录下的专用子目录，离开作用域时删除。
struct TemporaryDirectory {
    path: PathBuf,
}

impl TemporaryDirectory {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("ai-rs-{name}-{}", std::process::id()));
        TemporaryDirectory { path }
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        // 清理失败不影响测试结论。
        let _ = fs::remove_dir_all(&self.path);
    }
}
