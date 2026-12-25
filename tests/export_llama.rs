//! AC-14：导出的 GGUF 在 llama.cpp 里分词和续写都要和本项目一致。
//!
//! 需要本机有 llama.cpp，所以默认忽略。运行方法：
//! `LLAMA_CPP_DIR=<llama.cpp 可执行文件目录> cargo test --release --test export_llama -- --ignored`

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use ai_rs::bpe::Bpe;
use ai_rs::code_export::export_code_model;
use ai_rs::code_model::CodeModelConfig;
use ai_rs::completion::{Sampling, continue_tokens};
use ai_rs::data::Dataset;
use ai_rs::default_device;
use ai_rs::train::{TrainConfig, train_model};

const NEW_TOKENS: usize = 32;
const PROMPT: &str = "public int Add(int a, int b)\n{\n";

const CODE: &str = "namespace Demo;\n\n// 示例：加法和问候。\npublic static class Sample\n{\n\
    \tpublic static int Add(int a, int b)\n\t{\n\t\treturn a + b;\n\t}\n\n\
    public static string Hello(string name) => $\"Hello, {name} !\";  \n}\n";

fn tool(name: &str) -> PathBuf {
    let directory = std::env::var("LLAMA_CPP_DIR")
        .expect("请把环境变量 LLAMA_CPP_DIR 设为 llama.cpp 可执行文件所在目录");
    PathBuf::from(directory).join(name)
}

fn run(command: &mut Command) -> String {
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n")
}

#[test]
#[ignore = "需要 llama.cpp"]
fn ac14_llama_cpp_matches() {
    let text = CODE.repeat(20);
    let bpe = Bpe::train([text.as_str()], 450);
    let device = default_device();

    // 稍微训练一下，让续写结果不是一串重复的同一个词元。
    let config = CodeModelConfig {
        vocab_size: bpe.vocab_size(),
        block_size: 128,
        n_layer: 2,
        n_head: 4,
        d_model: 64,
        ffn_size: 128,
    };
    let train_config = TrainConfig {
        steps: 150,
        batch_size: 8,
        learning_rate: 3e-3,
        warmup_steps: 10,
        ..TrainConfig::default()
    };
    let dataset = Dataset::split(bpe.encode(&text.repeat(3)));
    let model = train_model(
        |device| config.init(device),
        &train_config,
        &dataset,
        &device,
        None,
    )
    .unwrap()
    .model;

    let directory = std::env::temp_dir().join(format!("ai-rs-ac14-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let gguf = directory.join("model.gguf");
    export_code_model(&gguf, &model, &config, &bpe).unwrap();

    // 分词：编号逐个相同。
    let sample = "\tvar 名字 = \"x\" ;  // it's 123abc ?\n\n    return .5;\n";
    let sample_path = directory.join("sample.cs");
    fs::write(&sample_path, sample).unwrap();
    let listed = run(Command::new(tool("llama-tokenize"))
        .arg("-m")
        .arg(&gguf)
        .arg("-f")
        .arg(&sample_path)
        .args(["--ids", "--log-disable"]));
    assert_eq!(listed.trim(), format!("{:?}", bpe.encode(sample)));

    // 续写：贪心生成，文本逐字节相同。
    let sampling = Sampling {
        temperature: 0.0,
        seed: 0,
        maximum_tokens: NEW_TOKENS,
    };
    let generated = continue_tokens(
        &model,
        &bpe.encode(PROMPT),
        bpe.end_of_text(),
        &sampling,
        &device,
        |_| false,
    );
    assert!(!generated.is_empty());
    let expected = format!("{PROMPT}{}", bpe.decode(&generated));

    let prompt_path = directory.join("prompt.cs");
    // llama-completion 读文件时会去掉末尾的一个换行，这里多补一个。
    fs::write(&prompt_path, format!("{PROMPT}\n")).unwrap();
    let actual = run(Command::new(tool("llama-completion"))
        .arg("-m")
        .arg(&gguf)
        .arg("-f")
        .arg(&prompt_path)
        .args(["-n", &NEW_TOKENS.to_string()])
        .args(["--temp", "0", "-ngl", "0", "-no-cnv"]));
    assert!(
        actual.starts_with(&expected),
        "llama.cpp：{actual:?}\n本项目：{expected:?}"
    );

    fs::remove_dir_all(directory).unwrap();
}
