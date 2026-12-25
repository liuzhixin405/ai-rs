//! 可复现的伪随机数（SplitMix64），用于取批和按概率采样。
//!
//! 放在 CPU 上自己实现，是为了让同一个种子的结果不受 GPU 后端影响。

pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { state: seed }
    }

    /// 当前内部状态；`Rng::new(state)` 会从这里接着产生同样的序列。
    pub fn state(&self) -> u64 {
        self.state
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// 返回 `0..bound` 内的整数。`bound` 必须大于 0。
    pub fn below(&mut self, bound: usize) -> usize {
        // 语料长度远小于 2^64，取模带来的偏差可以忽略。
        (self.next_u64() % bound as u64) as usize
    }

    /// 返回 `[0, 1)` 内的小数。
    pub fn unit(&mut self) -> f32 {
        // 取高 24 位，正好是 f32 能精确表示的尾数位数。
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}
