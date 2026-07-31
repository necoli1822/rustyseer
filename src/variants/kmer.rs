// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! k-mer input (fsm-lite / unitig-caller style).
//!
//! Line shape:
//! ```text
//! ACGT...ACGT | sample_a:1 sample_b:1 sample_c:1
//! ```
//! The variant name is the first whitespace field; everything after the first
//! `|` is a whitespace-separated list of `sample:count` entries, of which only
//! the part before `:` is used (`input.py:380-388`).

use crate::error::{Error, Result};
use crate::io::reader::{open, trim_eol};
use crate::io::samples::SampleIndex;
use crate::variants::{Variant, VariantBuilder, VariantSource};
use rustc_hash::FxHashSet;
use std::io::BufRead;
use std::path::{Path, PathBuf};

pub struct KmerSource {
    rdr: Box<dyn BufRead + Send>,
    path: PathBuf,
    samples: SampleIndex,
    builder: VariantBuilder,
    keep: Option<FxHashSet<String>>,
    line: String,
    lineno: usize,
}

impl KmerSource {
    pub fn open(path: &Path, samples: SampleIndex, keep: Option<FxHashSet<String>>) -> Result<Self> {
        let rdr = open(path)?;
        let builder = VariantBuilder::new(samples.len());
        Ok(Self {
            rdr,
            path: path.to_path_buf(),
            samples,
            builder,
            keep,
            line: String::new(),
            lineno: 0,
        })
    }
}

impl VariantSource for KmerSource {
    fn next_variant(&mut self) -> Result<Option<Option<Variant>>> {
        self.line.clear();
        self.lineno += 1;
        let n = self
            .rdr
            .read_line(&mut self.line)
            .map_err(|e| Error::io(&self.path, e))?;
        if n == 0 {
            return Ok(None);
        }
        let l = trim_eol(&self.line);
        if l.is_empty() {
            return Ok(Some(None));
        }

        let name = l
            .split_whitespace()
            .next()
            .ok_or_else(|| Error::parse(&self.path, self.lineno, "empty k-mer line"))?;

        if let Some(keep) = &self.keep {
            if !keep.contains(name) {
                return Ok(Some(None));
            }
        }

        let strains = l.split('|').nth(1).ok_or_else(|| {
            Error::parse(
                &self.path,
                self.lineno,
                "missing '|' separator; is this a k-mer file?",
            )
        })?;

        self.builder.reset();
        for entry in strains.split_whitespace() {
            // `sample:count` -> `sample`; entries without ':' are taken whole,
            // matching Python's `split(':')[0]`.
            let sample = entry.split(':').next().unwrap_or(entry);
            if let Some(i) = self.samples.get(sample) {
                self.builder.set(i, 1.0);
            }
        }

        Ok(Some(Some(self.builder.finish(name.to_string()))))
    }
}
