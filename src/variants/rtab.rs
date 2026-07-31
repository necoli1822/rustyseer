// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! Rtab presence/absence input (Roary/Panaroo gene P/A matrices).
//!
//! A header row names the samples; each subsequent row is
//! `variant<TAB>0<TAB>1<TAB>.` aligned to that header. `1` is present,
//! `.`/empty is missing, `0` is absent. Anything else is an error — pyseer
//! raises `Rtab file not binary` (`input.py:431`).
//!
//! Fields are split on single tabs, not on whitespace runs: an empty field
//! carries meaning (missing) and must not be collapsed.

use crate::error::{Error, Result};
use crate::io::reader::{open, trim_eol};
use crate::io::samples::SampleIndex;
use crate::variants::{Variant, VariantBuilder, VariantSource};
use rustc_hash::FxHashSet;
use std::io::BufRead;
use std::path::{Path, PathBuf};

pub struct RtabSource {
    rdr: Box<dyn BufRead + Send>,
    path: PathBuf,
    /// Column -> phenotype-index position, or None when the column's sample is
    /// not phenotyped (such columns are read and discarded).
    col_to_sample: Vec<Option<usize>>,
    /// Sample names in file-column order, as pyseer's `sample_order`.
    pub sample_order: Vec<String>,
    builder: VariantBuilder,
    keep: Option<FxHashSet<String>>,
    line: String,
    lineno: usize,
}

impl RtabSource {
    pub fn open(path: &Path, samples: SampleIndex, keep: Option<FxHashSet<String>>) -> Result<Self> {
        let mut rdr = open(path)?;
        let mut header = String::new();
        if rdr
            .read_line(&mut header)
            .map_err(|e| Error::io(path, e))?
            == 0
        {
            return Err(Error::input("Rtab file is empty"));
        }
        // pyseer reads the header with `split()` (whitespace runs), so a sample
        // name containing spaces was never supported here either.
        let sample_order: Vec<String> = trim_eol(&header)
            .split_whitespace()
            .skip(1)
            .map(|s| s.to_string())
            .collect();
        if sample_order.is_empty() {
            return Err(Error::input(
                "No sample data found; is this a Rtab file?",
            ));
        }
        let col_to_sample = sample_order.iter().map(|s| samples.get(s)).collect();
        let builder = VariantBuilder::new(samples.len());
        Ok(Self {
            rdr,
            path: path.to_path_buf(),
            col_to_sample,
            sample_order,
            builder,
            keep,
            line: String::new(),
            lineno: 1,
        })
    }
}

impl VariantSource for RtabSource {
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

        let mut it = l.split('\t');
        let name = it
            .next()
            .ok_or_else(|| Error::parse(&self.path, self.lineno, "empty Rtab row"))?;

        if let Some(keep) = &self.keep {
            if !keep.contains(name) {
                return Ok(Some(None));
            }
        }

        self.builder.reset();
        let mut ncell = 0usize;
        for cell in it {
            let slot = match self.col_to_sample.get(ncell) {
                Some(s) => *s,
                None => {
                    // More cells than header columns; report with pyseer's wording.
                    return Err(Error::parse(
                        &self.path,
                        self.lineno,
                        "Unexpected mismatch between header and data row",
                    ));
                }
            };
            match cell {
                "1" => {
                    if let Some(i) = slot {
                        self.builder.set(i, 1.0);
                    }
                }
                "." | "" => {
                    if let Some(i) = slot {
                        self.builder.set(i, f64::NAN);
                    }
                }
                "0" => {}
                other => {
                    return Err(Error::parse(
                        &self.path,
                        self.lineno,
                        format!("Rtab file not binary (found {other:?})"),
                    ));
                }
            }
            ncell += 1;
        }
        if ncell != self.col_to_sample.len() {
            return Err(Error::parse(
                &self.path,
                self.lineno,
                "Unexpected mismatch between header and data row",
            ));
        }

        Ok(Some(Some(self.builder.finish(name.to_string()))))
    }
}
