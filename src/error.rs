//! 本项目统一的错误类型。

use std::fmt;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub enum Error {
    /// 要编码的字符不在词表里。
    UnknownCharacter(char),
    /// 词表里有 GGUF 导出不支持的非 ASCII 字符。
    NonAsciiCharacter(char),
    /// 生成文本时没有给开头。
    EmptyPrompt,
    /// 语料太短，连一个训练样本都切不出来。
    TextTooShort { length: usize, needed: usize },
    /// 训练参数不合法。
    InvalidConfig(&'static str),
    /// 梯度里出现了 NaN 或无穷大，继续更新会毁掉模型。
    NonFiniteGradient { step: usize },
    /// 读写某个文件失败。
    File { path: PathBuf, reason: String },
}

impl Error {
    /// 把任意底层错误包装成带文件路径的错误。
    pub fn file(path: &Path, reason: impl fmt::Display) -> Self {
        Error::File {
            path: path.to_path_buf(),
            reason: reason.to_string(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnknownCharacter(character) => {
                write!(formatter, "字符 {character:?} 不在词表里")
            }
            Error::NonAsciiCharacter(character) => {
                write!(
                    formatter,
                    "导出 GGUF 只支持 ASCII 词表，遇到了 {character:?}"
                )
            }
            Error::EmptyPrompt => write!(formatter, "开头文本不能为空"),
            Error::TextTooShort { length, needed } => write!(
                formatter,
                "语料太短：切分后的一份数据只有 {length} 个字符，至少需要 {needed} 个"
            ),
            Error::InvalidConfig(reason) => {
                write!(formatter, "训练参数不合法：{reason}")
            }
            Error::NonFiniteGradient { step } => write!(
                formatter,
                "第 {step} 步的梯度不是有限数，训练已停止（检查学习率，并跑显卡对比测试）"
            ),
            Error::File { path, reason } => {
                write!(formatter, "文件 {} 出错：{reason}", path.display())
            }
        }
    }
}

impl std::error::Error for Error {}
