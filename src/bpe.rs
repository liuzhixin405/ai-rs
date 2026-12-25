//! 字节级 BPE 分词器，切分规则和 llama.cpp 的 `gpt-2` 预分词完全一致。
//!
//! 先按固定规则把文本切成“词”（字母串、数字串、符号串、空白串），再在每个词内部
//! 按学到的顺序两两合并字节。编号 0..=255 是单个字节，之后每条合并规则占一个编号，
//! 最后一个编号是文件结束符。任何文本（包括中文）都能编码并原样解码。

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Value, json};

use crate::error::Error;

/// 单个字节占用的编号个数。
const BYTE_TOKENS: usize = 256;
/// 一对符号至少出现这么多次才值得合并。
const MINIMUM_PAIR_COUNT: i64 = 2;

type Pair = (u32, u32);

#[derive(Clone, Debug)]
pub struct Bpe {
    /// 合并规则，越靠前越先合并。
    merges: Vec<Pair>,
    /// 规则的左右编号 -> (排名, 合并出的编号)。
    ranks: HashMap<Pair, (u32, u32)>,
    vocabulary: Vocabulary,
}

/// 编号和字节串的对照表。同样的字节串只占一个编号：两条不同的规则可能拼出相同的
/// 内容，而 llama.cpp 是按内容查编号的。
#[derive(Clone, Debug)]
struct Vocabulary {
    /// 每个编号对应的字节串，不含结束符。
    pieces: Vec<Vec<u8>>,
    ids: HashMap<Vec<u8>, u32>,
}

impl Vocabulary {
    /// 初始时只有 256 个单字节。
    fn bytes() -> Self {
        let pieces: Vec<Vec<u8>> = (0..=u8::MAX).map(|byte| vec![byte]).collect();
        let ids = pieces.iter().cloned().zip(0..).collect();
        Vocabulary { pieces, ids }
    }

    /// 返回两个编号拼起来后的编号，没有就新增一个。
    fn join(&mut self, (left, right): Pair) -> u32 {
        let mut piece = self.pieces[left as usize].clone();
        piece.extend_from_slice(&self.pieces[right as usize]);
        if let Some(&id) = self.ids.get(&piece) {
            return id;
        }
        let id = self.pieces.len() as u32;
        self.pieces.push(piece.clone());
        self.ids.insert(piece, id);
        id
    }
}

impl Bpe {
    /// 规则引用了还不存在的编号时返回 `None`。
    fn from_merges(merges: Vec<Pair>) -> Option<Self> {
        let mut vocabulary = Vocabulary::bytes();
        let mut ranks = HashMap::with_capacity(merges.len());
        for (rank, &(left, right)) in merges.iter().enumerate() {
            if left.max(right) as usize >= vocabulary.pieces.len() {
                return None;
            }
            let joined = vocabulary.join((left, right));
            ranks.insert((left, right), (rank as u32, joined));
        }
        Some(Bpe {
            merges,
            ranks,
            vocabulary,
        })
    }

    /// 从语料中学习合并规则，词表总大小（含结束符）不超过 `vocab_size`。
    pub fn train<'a>(texts: impl IntoIterator<Item = &'a str>, vocab_size: usize) -> Self {
        let mut word_counts: HashMap<&str, i64> = HashMap::new();
        for text in texts {
            for word in split_words(text) {
                *word_counts.entry(word).or_insert(0) += 1;
            }
        }
        let merge_limit = vocab_size.saturating_sub(BYTE_TOKENS + 1);
        Bpe::from_merges(learn_merges(word_counts, merge_limit))
            .expect("学出的规则只引用已有的编号")
    }

    /// 词表大小，含结束符。
    pub fn vocab_size(&self) -> usize {
        self.vocabulary.pieces.len() + 1
    }

    /// 文件结束符的编号。
    pub fn end_of_text(&self) -> usize {
        self.vocabulary.pieces.len()
    }

    pub fn merges(&self) -> &[Pair] {
        &self.merges
    }

    /// 某个编号代表的字节串；结束符返回空串。
    pub fn piece(&self, id: usize) -> &[u8] {
        self.vocabulary.pieces.get(id).map_or(&[], Vec::as_slice)
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut cache = HashMap::new();
        let mut ids = Vec::new();
        self.encode_into(text, &mut cache, &mut ids);
        ids
    }

    /// 编码大量文本时复用 `cache`：同一个词只需要合并一次。
    pub fn encode_into<'a>(
        &self,
        text: &'a str,
        cache: &mut HashMap<&'a str, Vec<usize>>,
        ids: &mut Vec<usize>,
    ) {
        for word in split_words(text) {
            let encoded = cache.entry(word).or_insert_with(|| self.encode_word(word));
            ids.extend_from_slice(encoded);
        }
    }

    /// 反复合并当前排名最靠前的相邻对，同排名时先合并左边的。
    fn encode_word(&self, word: &str) -> Vec<usize> {
        let mut symbols: Vec<u32> = word.bytes().map(u32::from).collect();
        loop {
            let best = symbols
                .windows(2)
                .enumerate()
                .filter_map(|(index, pair)| {
                    let &(rank, joined) = self.ranks.get(&(pair[0], pair[1]))?;
                    Some((rank, index, joined))
                })
                .min();
            let Some((_, index, joined)) = best else {
                break;
            };
            symbols[index] = joined;
            symbols.remove(index + 1);
        }
        symbols.into_iter().map(|id| id as usize).collect()
    }

    /// 结束符和超出词表的编号不输出任何内容。模型可能生成不完整的多字节字符，
    /// 这种地方用替换符号表示。
    pub fn decode(&self, ids: &[usize]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.piece(id)).copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let merges: Vec<Value> = self
            .merges
            .iter()
            .map(|&(left, right)| json!([left, right]))
            .collect();
        fs::write(path, json!({ "merges": merges }).to_string())
            .map_err(|error| Error::file(path, error))
    }

    pub fn load(path: &Path) -> Result<Self, Error> {
        let text = fs::read_to_string(path).map_err(|error| Error::file(path, error))?;
        let value: Value = serde_json::from_str(&text).map_err(|error| Error::file(path, error))?;
        let invalid = || Error::file(path, "分词器文件格式不对");
        let mut merges = Vec::new();
        for pair in value["merges"].as_array().ok_or_else(invalid)? {
            let side = |index: usize| {
                pair[index]
                    .as_u64()
                    .and_then(|id| u32::try_from(id).ok())
                    .ok_or_else(invalid)
            };
            merges.push((side(0)?, side(1)?));
        }
        Bpe::from_merges(merges).ok_or_else(invalid)
    }
}

/// 经典 BPE 学习：每次合并出现最多的相邻对，只更新受影响的词。
fn learn_merges(word_counts: HashMap<&str, i64>, merge_limit: usize) -> Vec<Pair> {
    let mut sorted: Vec<(&str, i64)> = word_counts.into_iter().collect();
    // 固定顺序，同样的语料每次学出同样的规则。
    sorted.sort_unstable();
    let mut words: Vec<(Vec<u32>, i64)> = sorted
        .into_iter()
        .map(|(word, count)| (word.bytes().map(u32::from).collect(), count))
        .collect();

    let mut pair_counts: HashMap<Pair, i64> = HashMap::new();
    let mut pair_words: HashMap<Pair, HashSet<usize>> = HashMap::new();
    for (index, (symbols, count)) in words.iter().enumerate() {
        for pair in symbols.windows(2) {
            let pair = (pair[0], pair[1]);
            *pair_counts.entry(pair).or_insert(0) += count;
            pair_words.entry(pair).or_default().insert(index);
        }
    }
    // 堆里可能有过期的条目，取出时和 `pair_counts` 核对。
    let mut queue: BinaryHeap<(i64, Reverse<Pair>)> = pair_counts
        .iter()
        .map(|(&pair, &count)| (count, Reverse(pair)))
        .collect();

    let mut vocabulary = Vocabulary::bytes();
    let mut merges = Vec::new();
    while merges.len() < merge_limit {
        let Some((count, Reverse(best))) = queue.pop() else {
            break;
        };
        if pair_counts.get(&best) != Some(&count) {
            continue;
        }
        if count < MINIMUM_PAIR_COUNT {
            break;
        }
        let merged = vocabulary.join(best);
        merges.push(best);

        let mut changed = HashSet::new();
        for index in pair_words.remove(&best).unwrap_or_default() {
            let (symbols, word_count) = &mut words[index];
            for pair in symbols.windows(2) {
                let pair = (pair[0], pair[1]);
                *pair_counts.entry(pair).or_insert(0) -= *word_count;
                changed.insert(pair);
            }
            merge_in_place(symbols, best, merged);
            for pair in symbols.windows(2) {
                let pair = (pair[0], pair[1]);
                *pair_counts.entry(pair).or_insert(0) += *word_count;
                pair_words.entry(pair).or_default().insert(index);
                changed.insert(pair);
            }
        }
        for pair in changed {
            match pair_counts.get(&pair) {
                Some(&count) if count > 0 => queue.push((count, Reverse(pair))),
                _ => {
                    pair_counts.remove(&pair);
                }
            }
        }
    }
    merges
}

fn merge_in_place(symbols: &mut Vec<u32>, pair: Pair, merged: u32) {
    let mut write = 0;
    let mut read = 0;
    while read < symbols.len() {
        if read + 1 < symbols.len() && (symbols[read], symbols[read + 1]) == pair {
            symbols[write] = merged;
            read += 2;
        } else {
            symbols[write] = symbols[read];
            read += 1;
        }
        write += 1;
    }
    symbols.truncate(write);
}

#[derive(Clone, Copy, PartialEq)]
enum Class {
    Letter,
    Number,
    Whitespace,
    Other,
    /// Unicode 里还没有分配的码位。
    Unassigned,
}

fn classify(character: char) -> Class {
    static NON_ASCII: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?:(\p{L})|(\p{N})|(\s)|(\p{Cn}))").expect("固定的正则一定合法")
    });

    if character.is_ascii() {
        return match character {
            'a'..='z' | 'A'..='Z' => Class::Letter,
            '0'..='9' => Class::Number,
            '\t'..='\r' | ' ' => Class::Whitespace,
            _ => Class::Other,
        };
    }
    let mut buffer = [0; 4];
    match NON_ASCII.captures(character.encode_utf8(&mut buffer)) {
        Some(found) if found.get(1).is_some() => Class::Letter,
        Some(found) if found.get(2).is_some() => Class::Number,
        Some(found) if found.get(3).is_some() => Class::Whitespace,
        Some(_) => Class::Unassigned,
        None => Class::Other,
    }
}

/// 移植自 llama.cpp `unicode.cpp` 的 `unicode_regex_split_custom_gpt2`，对应正则
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`。
pub fn split_words(text: &str) -> Vec<&str> {
    let characters: Vec<(usize, char)> = text.char_indices().collect();
    let class_at = |index: usize| {
        characters
            .get(index)
            .map(|&(_, character)| classify(character))
    };
    let is_at = |index: usize, expected: char| {
        characters
            .get(index)
            .is_some_and(|&(_, character)| character == expected)
    };

    let mut words = Vec::new();
    let mut start = 0;
    while start < characters.len() {
        let end = word_end(start, &class_at, &is_at, characters.len());
        let from = characters[start].0;
        let to = characters
            .get(end)
            .map_or(text.len(), |&(offset, _)| offset);
        words.push(&text[from..to]);
        start = end;
    }
    words
}

/// 从第 `start` 个字符开始的词在哪里结束（不含）。
fn word_end(
    start: usize,
    class_at: &impl Fn(usize) -> Option<Class>,
    is_at: &impl Fn(usize, char) -> bool,
    length: usize,
) -> usize {
    if is_at(start, '\'') {
        if ['s', 't', 'm', 'd']
            .iter()
            .any(|&next| is_at(start + 1, next))
        {
            return start + 2;
        }
        let two_letters = [('r', 'e'), ('v', 'e'), ('l', 'l')];
        if two_letters
            .iter()
            .any(|&(first, second)| is_at(start + 1, first) && is_at(start + 2, second))
        {
            return start + 3;
        }
    }

    // 开头的单个空格归给后面的词。
    let body = if is_at(start, ' ') { start + 1 } else { start };
    if let Some(class @ (Class::Letter | Class::Number | Class::Other)) = class_at(body) {
        let mut end = body + 1;
        while class_at(end) == Some(class) {
            end += 1;
        }
        return end;
    }

    let mut end = start;
    while class_at(end) == Some(Class::Whitespace) {
        end += 1;
    }
    // 一串空白后面还有内容时，把最后一个空白留给下一个词。
    if end - start > 1 && end < length {
        return end - 1;
    }
    end.max(start + 1)
}
