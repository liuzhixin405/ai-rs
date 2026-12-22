//! GGUF 导出的验收测试（AC-8、AC-9）。

use std::fs;
use std::path::Path;
use std::process::Command;

use ai_rs::error::Error;
use ai_rs::export::export;
use ai_rs::generate::{GenerateConfig, generate};
use ai_rs::model::GptConfig;
use ai_rs::tokenizer::Tokenizer;
use ai_rs::{checkpoint, default_device};

#[test]
fn ac8_gguf_export() {
    let device = default_device();
    let path = std::env::temp_dir().join(format!("ai-rs-ac8-{}.gguf", std::process::id()));
    let tokenizer = Tokenizer::from_text("hello world\n");
    let config = GptConfig {
        vocab_size: tokenizer.vocab_size(),
        block_size: 16,
        n_layer: 2,
        n_head: 4,
        d_model: 32,
    };
    let model = config.init(&device);

    export(&path, &model, &config, &tokenizer).unwrap();
    let bytes = fs::read(&path).unwrap();
    fs::remove_file(&path).unwrap();

    assert_eq!(&bytes[..4], b"GGUF");
    assert_eq!(bytes[4..8], 3u32.to_le_bytes());
    // 两个嵌入、最后的归一化和输出层各 2 个，每层 12 个。
    assert_eq!(bytes[8..16], (6 + 2 * 12u64).to_le_bytes());

    let chinese = Tokenizer::from_text("你好");
    assert!(matches!(
        export(&path, &model, &config, &chinese),
        Err(Error::NonAsciiCharacter(_))
    ));
}

/// 用 llama.cpp 和本项目分别做贪心生成，结果应当逐字相同。
///
/// 需要训练好的 `out/`，并用环境变量 `LLAMA_CPP_DIR` 指明 llama.cpp 所在目录。
#[test]
#[ignore = "需要 llama.cpp 和训练好的 out/"]
fn ac9_llama_cpp_matches() {
    let llama_directory = std::env::var("LLAMA_CPP_DIR").expect("请设置 LLAMA_CPP_DIR");
    let program = Path::new(&llama_directory).join("llama-completion");
    let device = default_device();
    let trained = Path::new(env!("CARGO_MANIFEST_DIR")).join("out");
    let loaded = checkpoint::load(&trained, &device).unwrap();
    let path = std::env::temp_dir().join(format!("ai-rs-ac9-{}.gguf", std::process::id()));
    export(
        &path,
        &loaded.model,
        &loaded.model_config,
        &loaded.tokenizer,
    )
    .unwrap();

    for prompt in ["ROMEO:", "JULIET:\nO ", "The king is "] {
        // 温度接近 0 时总是选概率最高的字符，即贪心生成。
        let config = GenerateConfig {
            length: 100,
            temperature: 1e-6,
            seed: 0,
        };
        let expected = generate(
            &loaded.model,
            &loaded.model_config,
            &loaded.tokenizer,
            prompt,
            &config,
            &device,
        )
        .unwrap();

        let output = Command::new(&program)
            .arg("-m")
            .arg(&path)
            .args(["-p", prompt, "-n", "100", "--temp", "0", "-no-cnv"])
            .output()
            .unwrap_or_else(|error| panic!("运行不了 {}：{error}", program.display()));
        assert!(
            output.status.success(),
            "llama.cpp 失败：{}",
            String::from_utf8_lossy(&output.stderr)
        );
        // Windows 上标准输出会把换行写成 \r\n。
        let actual = String::from_utf8_lossy(&output.stdout).replace('\r', "");

        assert!(
            actual.starts_with(&expected),
            "开头 {prompt:?}\n本项目：{expected:?}\nllama.cpp：{actual:?}"
        );
    }

    fs::remove_file(&path).unwrap();
}
