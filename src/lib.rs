//! 字符级小型 GPT：分词、取批、模型、训练、生成和权重读写。

pub mod baseline;
pub mod bpe;
pub mod checkpoint;
pub mod code_checkpoint;
pub mod code_export;
pub mod code_model;
pub mod completion;
pub mod corpus;
pub mod data;
pub mod error;
pub mod export;
pub mod generate;
pub mod gguf;
pub mod method_eval;
pub mod model;
mod optimizer;
mod resume;
pub mod rng;
pub mod tokenizer;
pub mod train;

use burn::tensor::{Device, DeviceKind};

/// 训练和推理使用的默认设备：性能最好的显卡（Windows 上经 wgpu 走 Vulkan）。
///
/// 显卡后端在 cpu上出过“不报错但结果错误”的问题：Cargo.toml 里启用
/// autotune、改走 DX12、或改用 `Device::vulkan`（SPIR-V 编译路径）时都测到过。
/// 改动这些配置后请跑 `tests/backend.rs`。
pub fn default_device() -> Device {
    Device::wgpu(DeviceKind::DefaultDevice)
}
