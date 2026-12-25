//! 一次参数更新：检查梯度、按全局范数裁剪，再分两组交给 AdamW。
//!
//! 分两组是因为权重衰减只该作用在矩阵（线性层权重、嵌入表）上；偏置和归一化层的缩放系数
//! 是一维参数，衰减它们只会伤害训练。burn 的优化器对收到的所有梯度一视同仁，所以这里分开喂。
//! burn 自带的按范数裁剪是逐个张量做的，这里要的是整个模型合在一起的范数，也得自己算。

use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::Tensor;

/// AdamW 的一阶动量系数。
const BETA_1: f32 = 0.9;

pub(crate) struct Optimizer {
    /// 二维及以上参数用，带权重衰减。
    pub(crate) matrices: ModuleOptimizer,
    /// 一维参数用，不衰减。
    pub(crate) vectors: ModuleOptimizer,
    max_gradient_norm: f32,
}

impl Optimizer {
    pub(crate) fn new(beta_2: f32, weight_decay: f32, max_gradient_norm: f32) -> Self {
        let adam = AdamWConfig::new().with_beta_1(BETA_1).with_beta_2(beta_2);
        Optimizer {
            matrices: adam.clone().with_weight_decay(weight_decay).init(),
            vectors: adam.with_weight_decay(0.0).init(),
            max_gradient_norm,
        }
    }

    /// 返回更新后的模型。梯度里出现 NaN 或无穷大时返回 `None`，这样的更新会毁掉所有参数。
    pub(crate) fn step<M: Module>(
        &mut self,
        learning_rate: f64,
        model: M,
        mut gradients: GradientsParams,
    ) -> Option<M> {
        let mut squared_norm = SquaredNorm {
            gradients: &gradients,
            total: None,
        };
        model.visit(&mut squared_norm);
        // 读回这个数要等显卡算完；每步只读这一次。
        let norm = match squared_norm.total {
            Some(total) => total.into_scalar::<f32>().sqrt(),
            None => 0.0,
        };
        if !norm.is_finite() {
            return None;
        }

        let scale = if norm > self.max_gradient_norm {
            self.max_gradient_norm / norm
        } else {
            1.0
        };
        let mut split = SplitByRank {
            source: &mut gradients,
            scale,
            matrices: GradientsParams::new(),
            vectors: GradientsParams::new(),
        };
        model.visit(&mut split);
        let SplitByRank {
            matrices, vectors, ..
        } = split;

        let model = self.matrices.step(learning_rate, model, matrices);
        Some(self.vectors.step(learning_rate, model, vectors))
    }
}

/// 累加所有参数梯度的平方和。
struct SquaredNorm<'a> {
    gradients: &'a GradientsParams,
    total: Option<Tensor<1>>,
}

impl ModuleVisitor for SquaredNorm<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(gradient) = self.gradients.get::<D>(param.id) {
            let sum = gradient.square().sum();
            self.total = Some(match self.total.take() {
                Some(total) => total + sum,
                None => sum,
            });
        }
    }
}

/// 把梯度按参数维数分成两组，同时乘上裁剪系数。
struct SplitByRank<'a> {
    source: &'a mut GradientsParams,
    scale: f32,
    matrices: GradientsParams,
    vectors: GradientsParams,
}

impl ModuleVisitor for SplitByRank<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let Some(mut gradient) = self.source.remove::<D>(param.id) else {
            return;
        };
        if self.scale < 1.0 {
            gradient = gradient.mul_scalar(self.scale);
        }
        let group = if D >= 2 {
            &mut self.matrices
        } else {
            &mut self.vectors
        };
        group.register(param.id, gradient);
    }
}
