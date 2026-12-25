//! AC-16 的对照基线：只看前一个词元就预测下一个（bigram）。

use std::collections::HashMap;

/// 在 `train` 上统计，返回它在 `validation` 上的平均交叉熵（nat / 词元）。
///
/// 没见过的组合按 Witten-Bell 方法退回到单词元频率：前一个词元后面出现过的种类越多，
/// 分给“没见过”的概率越大。
pub fn bigram_loss(train: &[usize], validation: &[usize], vocab_size: usize) -> f64 {
    let mut unigrams = vec![0u64; vocab_size];
    for &id in train {
        unigrams[id] += 1;
    }
    let mut pairs: HashMap<(usize, usize), u64> = HashMap::new();
    for window in train.windows(2) {
        *pairs.entry((window[0], window[1])).or_insert(0) += 1;
    }
    // 每个前词元：后面总共出现几次、几种。
    let mut totals = vec![0u64; vocab_size];
    let mut kinds = vec![0u64; vocab_size];
    for (&(previous, _), &count) in &pairs {
        totals[previous] += count;
        kinds[previous] += 1;
    }

    let mut loss = 0.0;
    for window in validation.windows(2) {
        let (previous, next) = (window[0], window[1]);
        let frequency = (unigrams[next] + 1) as f64 / (train.len() + vocab_size) as f64;
        let seen = pairs.get(&(previous, next)).copied().unwrap_or(0) as f64;
        let probability = if totals[previous] == 0 {
            frequency
        } else {
            let weight = kinds[previous] as f64;
            (seen + weight * frequency) / (totals[previous] as f64 + weight)
        };
        loss -= probability.ln();
    }
    loss / validation.len().saturating_sub(1).max(1) as f64
}
