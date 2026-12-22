//! 命令行入口：`train` 训练模型，`generate` 用训练好的模型写文本，
//! `export` 导出给 llama.cpp 用的 GGUF 文件。

use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Instant;

use ai_rs::data::Dataset;
use ai_rs::export::export;
use ai_rs::generate::{GenerateConfig, generate};
use ai_rs::model::GptConfig;
use ai_rs::tokenizer::Tokenizer;
use ai_rs::train::{TrainConfig, train};
use ai_rs::{checkpoint, default_device};

const USAGE: &str = "用法：
  ai-rs train    [--data data/input.txt] [--out out] [--steps 5000]
  ai-rs generate [--out out] [--prompt ROMEO:] [--length 200] [--temperature 0.8] [--seed 42]
  ai-rs export   [--out out] [--gguf out/model.gguf]";

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("错误：{error}\n\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let Some((command, rest)) = arguments.split_first() else {
        return Err("缺少子命令".into());
    };
    match command.as_str() {
        "train" => run_train(Options::parse(rest, &["data", "out", "steps"])?),
        "generate" => run_generate(Options::parse(
            rest,
            &["out", "prompt", "length", "temperature", "seed"],
        )?),
        "export" => run_export(Options::parse(rest, &["out", "gguf"])?),
        other => Err(format!("未知子命令 {other}").into()),
    }
}

fn run_train(options: Options) -> Result<(), Box<dyn Error>> {
    let data_path = options.text("data", "data/input.txt");
    let output = options.text("out", "out");
    let config = TrainConfig {
        steps: options.value("steps", TrainConfig::default().steps)?,
        ..TrainConfig::default()
    };
    if config.steps == 0 {
        return Err("--steps 必须大于 0".into());
    }

    let text = fs::read_to_string(&data_path)
        .map_err(|error| format!("读不了语料 {data_path}：{error}"))?;
    let tokenizer = Tokenizer::from_text(&text);
    let dataset = Dataset::split(tokenizer.encode(&text)?);
    let model_config = GptConfig::small(tokenizer.vocab_size());

    let started = Instant::now();
    let outcome = train(&model_config, &config, &dataset, &default_device())?;
    checkpoint::save(
        Path::new(&output),
        &outcome.model,
        &model_config,
        &tokenizer,
    )?;

    println!(
        "训练完成：验证损失 {:.4}，用时 {:.0} 秒，已保存到 {output}",
        outcome.validation_loss,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run_generate(options: Options) -> Result<(), Box<dyn Error>> {
    let output = options.text("out", "out");
    let prompt = options.text("prompt", "ROMEO:");
    let config = GenerateConfig {
        length: options.value("length", 200)?,
        temperature: options.value("temperature", 0.8)?,
        seed: options.value("seed", 42)?,
    };
    if config.temperature.is_nan() || config.temperature <= 0.0 {
        return Err("--temperature 必须大于 0".into());
    }

    let device = default_device();
    let loaded = checkpoint::load(Path::new(&output), &device)?;
    let text = generate(
        &loaded.model,
        &loaded.model_config,
        &loaded.tokenizer,
        &prompt,
        &config,
        &device,
    )?;
    println!("{text}");
    Ok(())
}

fn run_export(options: Options) -> Result<(), Box<dyn Error>> {
    let output = options.text("out", "out");
    let default_gguf = Path::new(&output).join("model.gguf");
    let gguf_path = options.text("gguf", &default_gguf.to_string_lossy());

    let loaded = checkpoint::load(Path::new(&output), &default_device())?;
    export(
        Path::new(&gguf_path),
        &loaded.model,
        &loaded.model_config,
        &loaded.tokenizer,
    )?;
    println!("已导出到 {gguf_path}");
    Ok(())
}

/// 形如 `--名字 值` 的命令行选项。
struct Options {
    values: HashMap<String, String>,
}

impl Options {
    fn parse(arguments: &[String], allowed: &[&str]) -> Result<Self, String> {
        let mut values = HashMap::new();
        let mut remaining = arguments.iter();
        while let Some(flag) = remaining.next() {
            let name = flag
                .strip_prefix("--")
                .filter(|name| allowed.contains(name))
                .ok_or_else(|| format!("未知选项 {flag}"))?;
            let value = remaining
                .next()
                .ok_or_else(|| format!("选项 {flag} 缺少值"))?;
            values.insert(name.to_string(), value.clone());
        }
        Ok(Options { values })
    }

    fn text(&self, name: &str, default: &str) -> String {
        self.values
            .get(name)
            .map_or(default, String::as_str)
            .to_string()
    }

    fn value<T: FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        match self.values.get(name) {
            None => Ok(default),
            Some(text) => text
                .parse()
                .map_err(|_| format!("选项 --{name} 的值 {text} 无法解析")),
        }
    }
}
