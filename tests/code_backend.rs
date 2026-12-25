//! AC-13：代码模型在显卡上的输出和梯度必须和 CPU 一致，短序列也要试。

use ai_rs::code_model::{CodeModel, CodeModelConfig};
use ai_rs::default_device;
use burn::module::{Module, ModuleVisitor, Param};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::GradientsParams;
use burn::tensor::{Device, Int, Tensor, TensorData};

/// 每个梯度张量允许的最大差值，相对于它自身的最大绝对值。
const GRADIENT_TOLERANCE: f32 = 1e-2;

#[test]
fn ac13_code_model_gpu_matches_cpu() {
    let cpu = Device::flex().autodiff();
    let gpu = default_device().autodiff();
    let config = CodeModelConfig::ten_million(8000);
    let cpu_model = config.init(&cpu);
    let gpu_model = config
        .init(&gpu)
        .load_record(cpu_model.clone().into_record());

    let parameters = cpu_model.num_params();
    assert!(
        (9_500_000..10_500_000).contains(&parameters),
        "参数量 {parameters}"
    );

    for shape in [[1, 2], [1, 4], [1, 64], [1, 512], [4, 512]] {
        let [batch_size, length] = shape;
        let ids: Vec<i64> = (0..=batch_size * length)
            .map(|index| (index * 7919 % config.vocab_size) as i64)
            .collect();
        let inputs = &ids[..batch_size * length];
        let targets = &ids[1..];

        let expected = run(&cpu_model, inputs, targets, shape, &cpu);
        let actual = run(&gpu_model, inputs, targets, shape, &gpu);

        assert_close("打分", shape, &expected.logits, &actual.logits, 2e-3);
        assert_eq!(expected.gradients.len(), actual.gradients.len());
        for (index, (left, right)) in expected.gradients.iter().zip(&actual.gradients).enumerate() {
            let largest = left.iter().fold(0.0f32, |largest, x| largest.max(x.abs()));
            assert_close(
                &format!("第 {index} 个参数的梯度"),
                shape,
                left,
                right,
                largest * GRADIENT_TOLERANCE + 1e-7,
            );
        }
    }
}

struct Outputs {
    logits: Vec<f32>,
    gradients: Vec<Vec<f32>>,
}

fn run(
    model: &CodeModel,
    inputs: &[i64],
    targets: &[i64],
    shape: [usize; 2],
    device: &Device,
) -> Outputs {
    let inputs = Tensor::<2, Int>::from_data(TensorData::new(inputs.to_vec(), shape), device);
    let targets =
        Tensor::<1, Int>::from_data(TensorData::new(targets.to_vec(), [targets.len()]), device);
    let logits = model.forward(inputs);
    let values = floats(logits.clone());

    let vocab_size = logits.dims()[2];
    let loss = CrossEntropyLossConfig::new()
        .init(device)
        .forward(logits.reshape([shape[0] * shape[1], vocab_size]), targets);
    let gradients = GradientsParams::from_grads(loss.backward(), model);
    let mut collector = Collector {
        gradients: &gradients,
        values: Vec::new(),
    };
    model.visit(&mut collector);

    Outputs {
        logits: values,
        gradients: collector.values,
    }
}

struct Collector<'a> {
    gradients: &'a GradientsParams,
    values: Vec<Vec<f32>>,
}

impl ModuleVisitor for Collector<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let gradient = self.gradients.get::<D>(param.id).expect("参数应当有梯度");
        self.values.push(floats(gradient));
    }
}

fn floats<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

/// 逐项比较：NaN 和任何数比较都为假，所以也会被当成不一致。
fn assert_close(what: &str, shape: [usize; 2], expected: &[f32], actual: &[f32], tolerance: f32) {
    assert_eq!(expected.len(), actual.len());
    for (index, (left, right)) in expected.iter().zip(actual).enumerate() {
        assert!(
            (left - right).abs() <= tolerance,
            "{what}，形状 {shape:?}，第 {index} 个值：CPU {left}，显卡 {right}"
        );
    }
}
