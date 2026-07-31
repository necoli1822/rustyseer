// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! Ordered sample index.
//!
//! pyseer leans on `pandas.Index` throughout, and crucially the *order* of the
//! phenotype index defines the column order of every presence/absence vector
//! (`input.py:450`, `k = np.array([d[x] for x in p.index ...])`). A plain
//! `HashMap` would lose that, so order is kept explicitly.

use crate::error::{Error, Result};
use rustc_hash::FxHashMap;

#[derive(Debug, Clone, Default)]
pub struct SampleIndex {
    names: Vec<String>,
    pos: FxHashMap<String, usize>,
}

impl SampleIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build from an ordered name list, rejecting duplicates.
    ///
    /// pyseer treats a duplicated sample name as fatal for phenotypes,
    /// structure and covariates (but *not* for lineage — see
    /// [`SampleIndex::from_names_dedup`]).
    pub fn from_names(names: Vec<String>, what: &str) -> Result<Self> {
        let mut pos = FxHashMap::default();
        pos.reserve(names.len());
        for (i, n) in names.iter().enumerate() {
            if pos.insert(n.clone(), i).is_some() {
                return Err(Error::input(format!(
                    "{what} contains duplicated sample names"
                )));
            }
        }
        Ok(Self { names, pos })
    }

    /// Build keeping the *first* occurrence of each name.
    ///
    /// Mirrors `load_lineage`, which silently drops later duplicates
    /// (`input.py:158`) rather than erroring.
    pub fn from_names_dedup(names: Vec<String>) -> (Self, Vec<usize>) {
        let mut pos = FxHashMap::default();
        let mut kept_names = Vec::with_capacity(names.len());
        let mut kept_idx = Vec::with_capacity(names.len());
        for (i, n) in names.into_iter().enumerate() {
            if !pos.contains_key(&n) {
                pos.insert(n.clone(), kept_names.len());
                kept_names.push(n);
                kept_idx.push(i);
            }
        }
        (
            Self {
                names: kept_names,
                pos,
            },
            kept_idx,
        )
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    pub fn get(&self, name: &str) -> Option<usize> {
        self.pos.get(name).copied()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.pos.contains_key(name)
    }

    pub fn name(&self, i: usize) -> &str {
        &self.names[i]
    }

    /// Names present in both, in *self*'s order.
    ///
    /// `pandas.Index.intersection` does not promise input order in general, but
    /// pyseer always applies it as `p.index.intersection(other)` and then
    /// reindexes by the result, so self-order is the behaviour that matters.
    pub fn intersection(&self, other: &SampleIndex) -> Vec<String> {
        self.names
            .iter()
            .filter(|n| other.contains(n))
            .cloned()
            .collect()
    }

    /// Names in self that are absent from other, in self's order.
    pub fn difference(&self, other: &SampleIndex) -> Vec<String> {
        self.names
            .iter()
            .filter(|n| !other.contains(n))
            .cloned()
            .collect()
    }

    /// Restrict to `keep` (which must be a subset), preserving `keep`'s order.
    pub fn subset(&self, keep: &[String]) -> Result<(SampleIndex, Vec<usize>)> {
        let mut rows = Vec::with_capacity(keep.len());
        for n in keep {
            let i = self
                .get(n)
                .ok_or_else(|| Error::input(format!("sample {n} not present")))?;
            rows.push(i);
        }
        let idx = SampleIndex::from_names(keep.to_vec(), "subset")?;
        Ok((idx, rows))
    }
}
