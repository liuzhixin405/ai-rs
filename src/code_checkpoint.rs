//! 代码模型的存取：`model.bpk`（权重）、`config.json`（结构）、`tokenizer.json`。

use std::fs;
use std::path::Path;

use burn::module::Module;
use burn::tensor::Device;
use serde_json::{Value, json};

use crate::bpe::Bpe;
use crate::code_model::{CodeModel, CodeModelConfig};
use crate::corpus::TOKENIZER_FILE;
use crate::error::Error;

const MODEL_FILE: &str = "model.bpk";
const CONFIG_FILE: &str = "config.json";

pub fn save(
    directory: &Path,
    model: &CodeModel,
    config: &CodeModelConfig,
    bpe: &Bpe,
) -> Result<(), Error> {
    fs::create_dir_all(directory).map_err(|error| Error::file(directory, error))?;

    let model_path = directory.join(MODEL_FILE);
    model
        .clone()
        .save_file(&model_path)
        .map_err(|error| Error::file(&model_path, error))?;

    let config_path = directory.join(CONFIG_FILE);
    let config = json!({
        "vocab_size": config.vocab_size,
        "block_size": config.block_size,
        "n_layer": config.n_layer,
        "n_head": config.n_head,
        "d_model": config.d_model,
        "ffn_size": config.ffn_size,
    });
    fs::write(&config_path, config.to_string())
        .map_err(|error| Error::file(&config_path, error))?;

    bpe.save(&directory.join(TOKENIZER_FILE))
}

pub fn load(directory: &Path, device: &Device) -> Result<(CodeModel, CodeModelConfig, Bpe), Error> {
    let config_path = directory.join(CONFIG_FILE);
    let text =
        fs::read_to_string(&config_path).map_err(|error| Error::file(&config_path, error))?;
    let value: Value =
        serde_json::from_str(&text).map_err(|error| Error::file(&config_path, error))?;
    let number = |key: &str| {
        value[key]
            .as_u64()
            .map(|number| number as usize)
            .ok_or_else(|| Error::file(&config_path, format!("缺少 {key}")))
    };
    let config = CodeModelConfig {
        vocab_size: number("vocab_size")?,
        block_size: number("block_size")?,
        n_layer: number("n_layer")?,
        n_head: number("n_head")?,
        d_model: number("d_model")?,
        ffn_size: number("ffn_size")?,
    };

    let model_path = directory.join(MODEL_FILE);
    let model = config
        .init(device)
        .try_load_file(&model_path)
        .map_err(|error| Error::file(&model_path, error))?;
    let bpe = Bpe::load(&directory.join(TOKENIZER_FILE))?;
    Ok((model, config, bpe))
}
