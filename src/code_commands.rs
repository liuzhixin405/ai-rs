//! 代码模型的命令行子命令。

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ai_rs::baseline::bigram_loss;
use ai_rs::code_model::CodeModelConfig;
use ai_rs::completion::{Sampling, continue_tokens};
use ai_rs::corpus::{self, CorpusOptions};
use ai_rs::method_eval::{check_syntax, write_method_samples};
use ai_rs::train::{ResumePolicy, TrainConfig, evaluate, train_model};
use ai_rs::{code_checkpoint, code_export, default_device};

use crate::Options;

const BATCH_SIZE: usize = 32;

pub(crate) fn prepare(options: Options) -> Result<(), Box<dyn Error>> {
    let repositories = options.required("repositories")?;
    let output = options.text("out", "data/code");
    let corpus_options = CorpusOptions {
        repositories: PathBuf::from(repositories),
        validation: options
            .required("validation")?
            .split(',')
            .map(str::to_string)
            .collect(),
        vocab_size: options.value("vocab", 8000)?,
        tokenizer_sample_bytes: 100 * 1024 * 1024,
        maximum_train_tokens: options.value("train-tokens", 100_000_000)?,
        maximum_validation_tokens: options.value("validation-tokens", 5_000_000)?,
    };

    let summary = corpus::prepare(&corpus_options, Path::new(&output))?;
    println!(
        "训练 {} 个文件 {} 词元，验证 {} 个文件 {} 词元；排除生成代码 {} 个、重复文件 {} 个。\
         已写入 {output}/",
        summary.train_files,
        summary.train_tokens,
        summary.validation_files,
        summary.validation_tokens,
        summary.generated_files,
        summary.duplicate_files,
    );
    Ok(())
}

pub(crate) fn train(options: Options) -> Result<(), Box<dyn Error>> {
    let data = options.text("data", "data/code");
    let output = options.text("out", "out-code");
    let (bpe, dataset) = corpus::load(Path::new(&data))?;
    let model_config = CodeModelConfig::ten_million(bpe.vocab_size());

    let tokens: usize = options.value("tokens", 100_000_000)?;
    let tokens_per_step = BATCH_SIZE * model_config.block_size;
    let steps = options.value("steps", tokens.div_ceil(tokens_per_step))?;
    let config = TrainConfig {
        steps,
        batch_size: BATCH_SIZE,
        learning_rate: 6e-4,
        warmup_steps: (steps / 20).min(500),
        log_every: 50,
        ..TrainConfig::default()
    };
    let policy = ResumePolicy {
        directory: Path::new(&output).join("checkpoint"),
        save_every: options.value("save-every", 200)?,
        stop_after: None,
    };

    let started = Instant::now();
    let outcome = train_model(
        |device| model_config.init(device),
        &config,
        &dataset,
        &default_device(),
        Some(&policy),
    )?;
    code_checkpoint::save(Path::new(&output), &outcome.model, &model_config, &bpe)?;
    println!(
        "训练完成，本次用时 {:.0} 秒，验证损失 {:.4}，模型已写入 {output}/",
        started.elapsed().as_secs_f64(),
        outcome.validation_loss
    );
    Ok(())
}

pub(crate) fn evaluate_model(options: Options) -> Result<(), Box<dyn Error>> {
    let directory = options.text("model", "out-code");
    let data = options.text("data", "data/code");
    let device = default_device();
    let (model, config, bpe) = code_checkpoint::load(Path::new(&directory), &device)?;
    let (_, dataset) = corpus::load(Path::new(&data))?;

    let loss = evaluate(
        &model,
        &dataset.validation,
        config.block_size,
        BATCH_SIZE,
        &device,
    )?;
    let baseline = bigram_loss(&dataset.train, &dataset.validation, config.vocab_size);
    println!("验证损失 {loss:.4}，bigram 基线 {baseline:.4}");

    let signatures = options.text("signatures", "eval/method-signatures.txt");
    let signatures =
        fs::read_to_string(&signatures).map_err(|error| format!("读不了 {signatures}：{error}"))?;
    let samples = Path::new(&directory).join("samples");
    let lines: Vec<&str> = signatures.lines().filter(|line| !line.is_empty()).collect();
    write_method_samples(&model, &bpe, &lines, &samples, &device)?;
    let (passed, total) = check_syntax(Path::new("."), &samples)?;
    println!(
        "语法通过 {passed}/{total}，生成结果在 {}",
        samples.display()
    );
    Ok(())
}

pub(crate) fn generate(options: Options) -> Result<(), Box<dyn Error>> {
    let directory = options.text("model", "out-code");
    let prompt = options.required("prompt")?;
    let sampling = Sampling {
        temperature: options.value("temperature", 0.6)?,
        seed: options.value("seed", 42)?,
        maximum_tokens: options.value("length", 200)?,
    };
    if !(sampling.temperature.is_finite() && sampling.temperature >= 0.0) {
        return Err("--temperature 不能是负数".into());
    }

    let device = default_device();
    let (model, _, bpe) = code_checkpoint::load(Path::new(&directory), &device)?;
    let ids = bpe.encode(&prompt);
    if ids.is_empty() {
        return Err(ai_rs::error::Error::EmptyPrompt.into());
    }
    let generated = continue_tokens(&model, &ids, bpe.end_of_text(), &sampling, &device, |_| {
        false
    });
    println!("{prompt}{}", bpe.decode(&generated));
    Ok(())
}

pub(crate) fn export(options: Options) -> Result<(), Box<dyn Error>> {
    let directory = options.text("model", "out-code");
    let output = options.text("out", &format!("{directory}/model.gguf"));
    let (model, config, bpe) = code_checkpoint::load(Path::new(&directory), &default_device())?;
    code_export::export_code_model(Path::new(&output), &model, &config, &bpe)?;
    println!("已写出 {output}");
    Ok(())
}
