//! 把若干 C# 仓库整理成训练数据。
//!
//! 输入目录下的每个子目录算一个仓库。整仓划给训练集或验证集，这样验证时看到的项目
//! 在训练时完全没出现过。排除生成代码和过大的文件，内容相同的文件只留一份。
//! 输出 `tokenizer.json`、`train.bin`、`validation.bin`（词元编号，u16 小端序）。

use std::collections::{HashMap, HashSet};
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

use crate::bpe::Bpe;
use crate::data::Dataset;
use crate::error::Error;
use crate::rng::Rng;

pub const TOKENIZER_FILE: &str = "tokenizer.json";
pub const TRAIN_FILE: &str = "train.bin";
pub const VALIDATION_FILE: &str = "validation.bin";

/// 超过这个大小的源文件多半是数据表或生成的测试，不收。
const MAXIMUM_FILE_BYTES: u64 = 256 * 1024;
/// 生成代码的文件名后缀。
const GENERATED_SUFFIXES: [&str; 4] = [".g.cs", ".g.i.cs", ".designer.cs", ".generated.cs"];
/// 不进去找源文件的目录。
const SKIPPED_DIRECTORIES: [&str; 4] = [".git", "bin", "obj", "artifacts"];

#[derive(Clone, Debug)]
pub struct CorpusOptions {
    /// 放各个仓库的目录。
    pub repositories: PathBuf,
    /// 整个划给验证集的仓库目录名。
    pub validation: Vec<String>,
    pub vocab_size: usize,
    /// 学习分词规则最多用多少字节的训练文本。
    pub tokenizer_sample_bytes: usize,
    pub maximum_train_tokens: usize,
    pub maximum_validation_tokens: usize,
}

#[derive(Debug, Default)]
pub struct CorpusSummary {
    pub train_files: usize,
    pub validation_files: usize,
    pub generated_files: usize,
    pub duplicate_files: usize,
    pub train_tokens: usize,
    pub validation_tokens: usize,
}

pub fn prepare(options: &CorpusOptions, output: &Path) -> Result<CorpusSummary, Error> {
    // 词元编号用 u16 存。
    if options.vocab_size > usize::from(u16::MAX) + 1 {
        return Err(Error::InvalidConfig("vocab_size 不能超过 65536"));
    }
    let repositories = list(&options.repositories)?;
    for name in &options.validation {
        if !repositories
            .iter()
            .any(|path| path.is_dir() && is_named(path, name))
        {
            return Err(Error::file(
                &options.repositories,
                format!("没有验证仓库 {name}"),
            ));
        }
    }
    let (validation, train): (Vec<PathBuf>, Vec<PathBuf>) = repositories
        .into_iter()
        .filter(|path| path.is_dir())
        .partition(|path| options.validation.iter().any(|name| is_named(path, name)));

    let mut summary = CorpusSummary::default();
    // 训练仓库先读：两边都有的文件只留在训练集，不会漏进验证集。
    let mut seen = HashSet::new();
    let train = read_sources(&train, &mut seen, &mut summary)?;
    let validation = read_sources(&validation, &mut seen, &mut summary)?;

    let mut sampled = 0;
    let sample = train
        .iter()
        .take_while(|text| {
            let take = sampled < options.tokenizer_sample_bytes;
            sampled += text.len();
            take
        })
        .map(String::as_str);
    let bpe = Bpe::train(sample, options.vocab_size);

    fs::create_dir_all(output).map_err(|error| Error::file(output, error))?;
    bpe.save(&output.join(TOKENIZER_FILE))?;
    (summary.train_files, summary.train_tokens) = write_tokens(
        &output.join(TRAIN_FILE),
        &bpe,
        &train,
        options.maximum_train_tokens,
    )?;
    (summary.validation_files, summary.validation_tokens) = write_tokens(
        &output.join(VALIDATION_FILE),
        &bpe,
        &validation,
        options.maximum_validation_tokens,
    )?;
    Ok(summary)
}

/// 读回 [`prepare`] 写出的训练数据。
pub fn load(directory: &Path) -> Result<(Bpe, Dataset), Error> {
    let bpe = Bpe::load(&directory.join(TOKENIZER_FILE))?;
    let dataset = Dataset {
        train: read_tokens(&directory.join(TRAIN_FILE))?,
        validation: read_tokens(&directory.join(VALIDATION_FILE))?,
    };
    // 两个词元文件和分词器对不上时（比如预处理中途失败过），在这里就报错，不要带着错的数据训练。
    let check = |file: &str, tokens: &[usize]| {
        if tokens.iter().all(|&id| id < bpe.vocab_size()) {
            Ok(())
        } else {
            Err(Error::file(
                &directory.join(file),
                "有超出分词器词表的编号，请重新运行 prepare-code",
            ))
        }
    };
    check(TRAIN_FILE, &dataset.train)?;
    check(VALIDATION_FILE, &dataset.validation)?;
    Ok((bpe, dataset))
}

pub fn read_tokens(path: &Path) -> Result<Vec<usize>, Error> {
    let bytes = fs::read(path).map_err(|error| Error::file(path, error))?;
    let (pairs, _) = bytes.as_chunks::<2>();
    Ok(pairs
        .iter()
        .map(|&pair| usize::from(u16::from_le_bytes(pair)))
        .collect())
}

fn is_named(path: &Path, name: &str) -> bool {
    path.file_name().is_some_and(|found| found == name)
}

/// 目录内容按名字排序，保证每次处理顺序相同。
fn list(directory: &Path) -> Result<Vec<PathBuf>, Error> {
    let failed = |error| Error::file(directory, error);
    let mut paths = fs::read_dir(directory)
        .map_err(failed)?
        .map(|entry| entry.map(|entry| entry.path()).map_err(failed))
        .collect::<Result<Vec<_>, _>>()?;
    paths.sort();
    Ok(paths)
}

/// 读出这些仓库里要用的源文件，打乱顺序返回。换行统一成 `\n`。
fn read_sources(
    repositories: &[PathBuf],
    seen: &mut HashSet<(usize, u64)>,
    summary: &mut CorpusSummary,
) -> Result<Vec<String>, Error> {
    let mut paths = Vec::new();
    for repository in repositories {
        find_sources(repository, &mut paths)?;
    }

    let mut texts = Vec::new();
    for path in paths {
        let size = fs::metadata(&path)
            .map_err(|error| Error::file(&path, error))?
            .len();
        if size > MAXIMUM_FILE_BYTES {
            continue;
        }
        let bytes = fs::read(&path).map_err(|error| Error::file(&path, error))?;
        // 少数旧文件不是 UTF-8，直接跳过。
        let Ok(text) = String::from_utf8(bytes) else {
            continue;
        };
        let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n");
        if is_generated(&path, &text) {
            summary.generated_files += 1;
            continue;
        }
        let mut hasher = DefaultHasher::new();
        text.hash(&mut hasher);
        if !seen.insert((text.len(), hasher.finish())) {
            summary.duplicate_files += 1;
            continue;
        }
        texts.push(text);
    }

    // 打乱后，按数量截断时各个仓库都能取到。
    let mut rng = Rng::new(0);
    for index in (1..texts.len()).rev() {
        texts.swap(index, rng.below(index + 1));
    }
    Ok(texts)
}

fn find_sources(directory: &Path, found: &mut Vec<PathBuf>) -> Result<(), Error> {
    for path in list(directory)? {
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        // 不跟随符号链接，避免绕圈。
        if path.is_symlink() {
            continue;
        }
        if path.is_dir() {
            if !SKIPPED_DIRECTORIES.contains(&name.as_str()) {
                find_sources(&path, found)?;
            }
        } else if name.ends_with(".cs") {
            found.push(path);
        }
    }
    Ok(())
}

fn is_generated(path: &Path, text: &str) -> bool {
    let name = path.to_string_lossy().to_lowercase();
    if GENERATED_SUFFIXES
        .iter()
        .any(|suffix| name.ends_with(suffix))
    {
        return true;
    }
    let beginning: String = text.chars().take(1024).collect::<String>().to_lowercase();
    beginning.contains("<auto-generated") || beginning.contains("<autogenerated")
}

/// 写出词元，每个文件后面跟一个结束符。返回写入的文件数和词元数。
fn write_tokens(
    path: &Path,
    bpe: &Bpe,
    texts: &[String],
    maximum_tokens: usize,
) -> Result<(usize, usize), Error> {
    let mut cache = HashMap::new();
    let mut ids = Vec::new();
    let mut files = 0;
    for text in texts {
        if ids.len() >= maximum_tokens {
            break;
        }
        bpe.encode_into(text, &mut cache, &mut ids);
        ids.push(bpe.end_of_text());
        files += 1;
    }
    let bytes: Vec<u8> = ids
        .iter()
        .flat_map(|&id| (id as u16).to_le_bytes())
        .collect();
    fs::write(path, bytes).map_err(|error| Error::file(path, error))?;
    Ok((files, ids.len()))
}
