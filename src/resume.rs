//! 断点续训：把模型、优化器状态和取批位置存到一个目录，下次从原处继续。
//!
//! 每次保存先写带步数后缀的新文件，最后用改名替换 `state.json`。中途断电时，
//! `state.json` 仍然指向上一次完整保存的那组文件。

use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};

use burn::module::Module;
use serde_json::{Value, json};

use crate::error::Error;
use crate::optimizer::Optimizer;

const STATE_FILE: &str = "state.json";
const FILE_KINDS: [&str; 3] = ["model", "matrices", "vectors"];

#[derive(Clone, Debug)]
pub struct ResumePolicy {
    /// 断点目录。里面已有断点时训练从断点继续。
    pub directory: PathBuf,
    /// 每隔多少步保存一次，必须大于 0。训练结束时另外保存一次。
    pub save_every: usize,
    /// 做到第几步就保存并停下，用于分几次训练。`None` 表示一直做完。
    pub stop_after: Option<usize>,
}

/// 除模型和优化器外，续训需要记住的东西。
pub(crate) struct Progress {
    /// 已经完成的步数。
    pub(crate) step: usize,
    pub(crate) rng_state: u64,
    pub(crate) first_loss: f32,
}

fn weights_path(directory: &Path, kind: &str, step: usize) -> PathBuf {
    directory.join(format!("{kind}-{step}.bpk"))
}

/// `run` 描述这次训练的设置，续训时必须一致。
pub(crate) fn save<M: Module>(
    directory: &Path,
    run: &str,
    progress: &Progress,
    model: &M,
    optimizer: &Optimizer,
) -> Result<(), Error> {
    fs::create_dir_all(directory).map_err(|error| Error::file(directory, error))?;
    let previous_step = read_state(directory)?.map(|state| state["step"].as_u64());
    let [model_path, matrices_path, vectors_path] =
        FILE_KINDS.map(|kind| weights_path(directory, kind, progress.step));

    model
        .clone()
        .save_file(&model_path)
        .map_err(|error| Error::file(&model_path, error))?;
    optimizer
        .matrices
        .save(&matrices_path)
        .map_err(|error| Error::file(&matrices_path, error))?;
    optimizer
        .vectors
        .save(&vectors_path)
        .map_err(|error| Error::file(&vectors_path, error))?;

    // 删掉上一份断点之前，新文件的内容必须已经写到磁盘上，否则断电后两份都用不了。
    for path in [&model_path, &matrices_path, &vectors_path] {
        sync(path)?;
    }

    let state = json!({
        "run": run,
        "step": progress.step,
        "rng_state": progress.rng_state,
        "first_loss": progress.first_loss,
    });
    let state_path = directory.join(STATE_FILE);
    let temporary_path = directory.join(format!("{STATE_FILE}.tmp"));
    fs::write(&temporary_path, state.to_string())
        .map_err(|error| Error::file(&temporary_path, error))?;
    sync(&temporary_path)?;
    fs::rename(&temporary_path, &state_path).map_err(|error| Error::file(&state_path, error))?;

    if let Some(Some(previous)) = previous_step
        && previous != progress.step as u64
    {
        for kind in FILE_KINDS {
            // 删不掉旧文件只是多占磁盘，不影响续训。
            let _ = fs::remove_file(weights_path(directory, kind, previous as usize));
        }
    }
    Ok(())
}

/// 目录里没有断点时返回 `None`，模型和优化器保持原样。
pub(crate) fn load<M: Module>(
    directory: &Path,
    run: &str,
    model: M,
    optimizer: &mut Optimizer,
) -> Result<(M, Option<Progress>), Error> {
    let Some(state) = read_state(directory)? else {
        return Ok((model, None));
    };
    let state_path = directory.join(STATE_FILE);
    if state["run"].as_str() != Some(run) {
        return Err(Error::file(
            &state_path,
            format!("断点来自另一套设置（{}），当前是 {run}", state["run"]),
        ));
    }
    let missing = || Error::file(&state_path, "断点记录缺少字段");
    let progress = Progress {
        step: state["step"].as_u64().ok_or_else(missing)? as usize,
        rng_state: state["rng_state"].as_u64().ok_or_else(missing)?,
        first_loss: state["first_loss"].as_f64().ok_or_else(missing)? as f32,
    };

    let [model_path, matrices_path, vectors_path] =
        FILE_KINDS.map(|kind| weights_path(directory, kind, progress.step));
    let model = model
        .try_load_file(&model_path)
        .map_err(|error| Error::file(&model_path, error))?;
    optimizer.matrices = optimizer
        .matrices
        .clone()
        .load(&matrices_path)
        .map_err(|error| Error::file(&matrices_path, error))?;
    optimizer.vectors = optimizer
        .vectors
        .clone()
        .load(&vectors_path)
        .map_err(|error| Error::file(&vectors_path, error))?;
    Ok((model, Some(progress)))
}

/// 要求操作系统把文件内容写到磁盘。Windows 上需要以可写方式打开。
fn sync(path: &Path) -> Result<(), Error> {
    OpenOptions::new()
        .write(true)
        .open(path)
        .and_then(|file| file.sync_all())
        .map_err(|error| Error::file(path, error))
}

fn read_state(directory: &Path) -> Result<Option<Value>, Error> {
    let path = directory.join(STATE_FILE);
    if !path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(&path).map_err(|error| Error::file(&path, error))?;
    serde_json::from_str(&text)
        .map(Some)
        .map_err(|error| Error::file(&path, error))
}
