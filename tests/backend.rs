//! 显卡计算结果必须和 CPU 一致。
//!
//! 显卡后端出过“不报错但结果错误”的问题，而且只在部分张量形状上出现，
//! 所以这里用默认规模的模型试几种批大小和序列长度（生成文本时会用到短序列）。

use ai_rs::default_device;
use ai_rs::model::{Gpt, GptConfig};
use burn::module::Module;
use burn::tensor::{Device, Int, Tensor, TensorData};

#[test]
fn gpu_matches_cpu() {
    let cpu = Device::flex();
    let gpu = default_device();
    let config = GptConfig::small(65);
    let cpu_model = config.init(&cpu);
    let gpu_model = config
        .init(&gpu)
        .load_record(cpu_model.clone().into_record());

    let full_length = config.block_size;
    let shapes = [
        [1, 2],
        [1, 4],
        [1, 64],
        [1, full_length],
        [2, full_length],
        [8, full_length],
        [64, full_length],
    ];
    for shape in shapes {
        let [batch_size, length] = shape;
        let ids: Vec<i64> = (0..batch_size * length)
            .map(|index| (index * 7 % config.vocab_size) as i64)
            .collect();

        let expected = logits(&cpu_model, TensorData::new(ids.clone(), shape), &cpu);
        let actual = logits(&gpu_model, TensorData::new(ids, shape), &gpu);

        assert_eq!(expected.len(), actual.len());
        // 逐项比较：NaN 和任何数比较都为假，所以也会被当成不一致。
        for (index, (left, right)) in expected.iter().zip(&actual).enumerate() {
            assert!(
                (left - right).abs() < 1e-3,
                "批大小 {batch_size}、长度 {length}，第 {index} 个值：CPU {left}，显卡 {right}"
            );
        }
    }
}

fn logits(model: &Gpt, ids: TensorData, device: &Device) -> Vec<f32> {
    model
        .forward(Tensor::<2, Int>::from_data(ids, device))
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}
