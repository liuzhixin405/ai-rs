//! 把训练结果存到一个目录：`model.bpk` 是权重，`meta.json` 是模型结构和词表。

use std::fs;
use std::path::Path;

use burn::module::Module;
use burn::tensor::Device;
use serde_json::{Value, json};

use crate::error::Error;
use crate::model::{Gpt, GptConfig};
use crate::tokenizer::Tokenizer;

const WEIGHTS_FILE: &str = "model.bpk";
const META_FILE: &str = "meta.json";

pub struct Checkpoint {
    pub model: Gpt,
    pub model_config: GptConfig,
    pub tokenizer: Tokenizer,
}

pub fn save(
    directory: &Path,
    model: &Gpt,
    model_config: &GptConfig,
    tokenizer: &Tokenizer,
) -> Result<(), Error> {
    fs::create_dir_all(directory).map_err(|error| Error::file(directory, error))?;

    let meta = json!({
        "block_size": model_config.block_size,
        "n_layer": model_config.n_layer,
        "n_head": model_config.n_head,
        "d_model": model_config.d_model,
        "vocab": tokenizer.characters().iter().collect::<String>(),
    });
    let meta_path = directory.join(META_FILE);
    let weights_path = directory.join(WEIGHTS_FILE);
    let meta_temp = directory.join(format!("{META_FILE}.tmp"));
    let weights_temp = directory.join(format!("{WEIGHTS_FILE}.tmp"));

    // 先写到临时文件，再改名替换，避免留下“新 meta + 旧权重”这种不一致的组合。
    model
        .clone()
        .save_file(&weights_temp)
        .map_err(|error| Error::file(&weights_path, error))?;
    fs::write(&meta_temp, meta.to_string()).map_err(|error| Error::file(&meta_path, error))?;
    fs::rename(&weights_temp, &weights_path)
        .map_err(|error| Error::file(&weights_path, error))?;
    fs::rename(&meta_temp, &meta_path).map_err(|error| Error::file(&meta_path, error))?;
    Ok(())
}

pub fn load(directory: &Path, device: &Device) -> Result<Checkpoint, Error> {
    let meta_path = directory.join(META_FILE);
    let text = fs::read_to_string(&meta_path).map_err(|error| Error::file(&meta_path, error))?;
    let meta: Value =
        serde_json::from_str(&text).map_err(|error| Error::file(&meta_path, error))?;

    let number = |field: &str| {
        meta[field]
            .as_u64()
            .map(|value| value as usize)
            .ok_or_else(|| Error::file(&meta_path, format!("缺少数字字段 {field}")))
    };
    let vocab = meta["vocab"]
        .as_str()
        .ok_or_else(|| Error::file(&meta_path, "缺少字符串字段 vocab"))?;
    let tokenizer = Tokenizer::from_characters(vocab.chars().collect());

    let model_config = GptConfig {
        vocab_size: tokenizer.vocab_size(),
        block_size: number("block_size")?,
        n_layer: number("n_layer")?,
        n_head: number("n_head")?,
        d_model: number("d_model")?,
    };

    // 注意力头数不影响权重形状，加载权重时发现不了，非法值会让计算过程崩溃。
    if model_config.n_head == 0 || !model_config.d_model.is_multiple_of(model_config.n_head) {
        return Err(Error::file(&meta_path, "d_model 必须能被 n_head 整除"));
    }

    let weights_path = directory.join(WEIGHTS_FILE);
    let model = model_config
        .init(device)
        .try_load_file(&weights_path)
        .map_err(|error| Error::file(&weights_path, error))?;

    Ok(Checkpoint {
        model,
        model_config,
        tokenizer,
    })
}
