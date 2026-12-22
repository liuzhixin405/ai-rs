//! GGUF v3 文件写入器，只实现本项目用到的部分。
//!
//! 格式说明见 <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>。

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"GGUF";
const VERSION: u32 = 3;
/// 张量数据的对齐字节数（规范规定的默认值）。
const ALIGNMENT: usize = 32;

/// 元数据值类型的编号。
const TYPE_UINT32: u32 = 4;
const TYPE_INT32: u32 = 5;
const TYPE_FLOAT32: u32 = 6;
const TYPE_BOOL: u32 = 7;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;

/// 张量元素类型 F32 的编号。
const TENSOR_TYPE_F32: u32 = 0;

pub enum Value {
    U32(u32),
    F32(f32),
    Bool(bool),
    String(String),
    I32Array(Vec<i32>),
    StringArray(Vec<String>),
}

pub struct Tensor {
    pub name: String,
    /// 按 ggml 的顺序排列：第一个维度在内存中变化最快。
    pub dimensions: Vec<usize>,
    pub values: Vec<f32>,
}

pub fn write(path: &Path, metadata: &[(String, Value)], tensors: &[Tensor]) -> io::Result<()> {
    // 文件头和张量目录先在内存里拼好，才知道数据区之前要补多少字节。
    let mut header = Vec::new();
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&VERSION.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

    for (key, value) in metadata {
        push_string(&mut header, key);
        push_value(&mut header, value);
    }

    // 每个张量的偏移量相对数据区开头，并且要对齐。
    let mut offset = 0;
    for tensor in tensors {
        push_string(&mut header, &tensor.name);
        header.extend_from_slice(&(tensor.dimensions.len() as u32).to_le_bytes());
        for &dimension in &tensor.dimensions {
            header.extend_from_slice(&(dimension as u64).to_le_bytes());
        }
        header.extend_from_slice(&TENSOR_TYPE_F32.to_le_bytes());
        header.extend_from_slice(&(offset as u64).to_le_bytes());
        offset += aligned(size_of_val(tensor.values.as_slice()));
    }
    header.resize(aligned(header.len()), 0);

    let mut file = BufWriter::new(File::create(path)?);
    file.write_all(&header)?;
    for tensor in tensors {
        let mut data: Vec<u8> = tensor
            .values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        data.resize(aligned(data.len()), 0);
        file.write_all(&data)?;
    }
    file.flush()
}

/// 向上取整到对齐字节数的整数倍。
fn aligned(length: usize) -> usize {
    length.next_multiple_of(ALIGNMENT)
}

fn push_string(buffer: &mut Vec<u8>, text: &str) {
    buffer.extend_from_slice(&(text.len() as u64).to_le_bytes());
    buffer.extend_from_slice(text.as_bytes());
}

/// 写入“值类型编号 + 值”。
fn push_value(buffer: &mut Vec<u8>, value: &Value) {
    match value {
        Value::U32(number) => {
            buffer.extend_from_slice(&TYPE_UINT32.to_le_bytes());
            buffer.extend_from_slice(&number.to_le_bytes());
        }
        Value::F32(number) => {
            buffer.extend_from_slice(&TYPE_FLOAT32.to_le_bytes());
            buffer.extend_from_slice(&number.to_le_bytes());
        }
        Value::Bool(flag) => {
            buffer.extend_from_slice(&TYPE_BOOL.to_le_bytes());
            buffer.push(u8::from(*flag));
        }
        Value::String(text) => {
            buffer.extend_from_slice(&TYPE_STRING.to_le_bytes());
            push_string(buffer, text);
        }
        Value::I32Array(numbers) => {
            push_array_header(buffer, TYPE_INT32, numbers.len());
            for number in numbers {
                buffer.extend_from_slice(&number.to_le_bytes());
            }
        }
        Value::StringArray(texts) => {
            push_array_header(buffer, TYPE_STRING, texts.len());
            for text in texts {
                push_string(buffer, text);
            }
        }
    }
}

fn push_array_header(buffer: &mut Vec<u8>, element_type: u32, length: usize) {
    buffer.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
    buffer.extend_from_slice(&element_type.to_le_bytes());
    buffer.extend_from_slice(&(length as u64).to_le_bytes());
}
