//! 字符级分词器：语料里出现过的每个字符是一个词。

use std::collections::{BTreeSet, HashMap};

use crate::error::Error;

pub struct Tokenizer {
    /// 按字符排序的词表，下标就是编号。
    characters: Vec<char>,
    ids: HashMap<char, usize>,
}

impl Tokenizer {
    /// 用一段文本里出现过的字符建立词表。
    pub fn from_text(text: &str) -> Self {
        let unique: BTreeSet<char> = text.chars().collect();
        Self::from_characters(unique.into_iter().collect())
    }

    /// 用已经排好序的词表恢复分词器。
    pub fn from_characters(characters: Vec<char>) -> Self {
        let ids = characters
            .iter()
            .enumerate()
            .map(|(id, &character)| (character, id))
            .collect();
        Tokenizer { characters, ids }
    }

    pub fn characters(&self) -> &[char] {
        &self.characters
    }

    pub fn vocab_size(&self) -> usize {
        self.characters.len()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<usize>, Error> {
        text.chars()
            .map(|character| {
                self.ids
                    .get(&character)
                    .copied()
                    .ok_or(Error::UnknownCharacter(character))
            })
            .collect()
    }

    /// 编号必须来自本词表（即小于 `vocab_size`）。
    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter().map(|&id| self.characters[id]).collect()
    }
}
