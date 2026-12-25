//! AC-17：让模型续写一批方法签名的方法体，再用 Roslyn 检查语法。

use std::fs;
use std::path::Path;
use std::process::Command;

use burn::tensor::Device;

use crate::bpe::Bpe;
use crate::completion::{Sampling, closed_block_end, continue_tokens};
use crate::error::Error;
use crate::train::LanguageModel;

/// 一个方法最多生成多少个词元。
const MAXIMUM_METHOD_TOKENS: usize = 200;
/// 语法检查工具的工程目录，相对于仓库根目录。
const CHECKER_PROJECT: &str = "tools/SyntaxCheck";

/// 为每个签名写出一个 `.cs` 文件到 `directory`。
pub fn write_method_samples<M: LanguageModel>(
    model: &M,
    bpe: &Bpe,
    signatures: &[&str],
    directory: &Path,
    device: &Device,
) -> Result<(), Error> {
    // 上一轮留下的样本也会被语法检查数进去，先清掉。
    if directory.exists() {
        fs::remove_dir_all(directory).map_err(|error| Error::file(directory, error))?;
    }
    fs::create_dir_all(directory).map_err(|error| Error::file(directory, error))?;
    let sampling = Sampling {
        temperature: 0.0,
        seed: 0,
        maximum_tokens: MAXIMUM_METHOD_TOKENS,
    };

    for (index, signature) in signatures.iter().enumerate() {
        // 提示词停在左花括号上，换行和缩进交给模型：训练数据里它们和后面的缩进是一起切分的。
        let prompt = format!(
            "namespace Example;\n\npublic static class Sample\n{{\n    {signature}\n    {{"
        );
        // 提示词里方法体的左花括号已经写好，判断闭合时要算上它。
        let is_closed = |generated: &[usize]| {
            closed_block_end(&format!("{{{}", bpe.decode(generated))).is_some()
        };
        let generated = continue_tokens(
            model,
            &bpe.encode(&prompt),
            bpe.end_of_text(),
            &sampling,
            device,
            is_closed,
        );
        let text = bpe.decode(&generated);
        let body = match closed_block_end(&format!("{{{text}")) {
            Some(end) => &text[..end - 1],
            None => &text,
        };

        let path = directory.join(format!("method{index:03}.cs"));
        fs::write(&path, format!("{prompt}{body}\n}}\n"))
            .map_err(|error| Error::file(&path, error))?;
    }
    Ok(())
}

/// 返回 (没有语法错误的文件数, 文件总数)。需要本机装有 .NET SDK。
pub fn check_syntax(repository_root: &Path, directory: &Path) -> Result<(usize, usize), Error> {
    let project = repository_root.join(CHECKER_PROJECT);
    let output = Command::new("dotnet")
        .args(["run", "--project"])
        .arg(&project)
        .arg("--")
        .arg(directory)
        .output()
        .map_err(|error| Error::file(&project, format!("运行 dotnet 失败：{error}")))?;
    let text = String::from_utf8_lossy(&output.stdout);
    let counts = text
        .lines()
        .last()
        .and_then(|line| line.trim().split_once('/'))
        .and_then(|(passed, total)| Some((passed.parse().ok()?, total.parse().ok()?)));
    match counts {
        Some(counts) if output.status.success() => Ok(counts),
        _ => Err(Error::file(
            &project,
            format!(
                "语法检查失败：{text}{}",
                String::from_utf8_lossy(&output.stderr)
            ),
        )),
    }
}
