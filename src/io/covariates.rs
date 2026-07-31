// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust; the
// categorical reference level is now chosen deterministically (see below).

//! Covariate loading and encoding.
//!
//! Port of `input.py:load_covariates`. A spec is a 1-based *file* column number
//! optionally suffixed with `q`: `2q` is quantitative, `2` is categorical and
//! gets dummy-encoded. Column 1 is the sample name and is rejected.
//!
//! # Deliberate divergence from pyseer
//!
//! pyseer drops the reference level with `set(...).pop()` — an arbitrary
//! element of a Python set. For string categories Python's hash randomisation
//! makes that vary *between runs of the same input*, so which level becomes the
//! reference, and what `<name>_0`/`<name>_1` refer to, is not reproducible.
//! (Integer categories happen to be stable because `hash(int) == int`, which is
//! why pyseer's own test fixtures never surface this.)
//!
//! We sort the levels and drop the first. For integer-valued categories this
//! reproduces pyseer exactly; for string categories it replaces unpredictable
//! behaviour with a fixed rule.

use crate::error::{Error, Result};
use crate::io::samples::SampleIndex;
use crate::io::table::{is_na, read_table};
use std::path::Path;

/// Encoded covariates: `samples.len()` rows x `names.len()` columns, row-major.
#[derive(Debug, Clone, Default)]
pub struct Covariates {
    pub names: Vec<String>,
    pub values: Vec<f64>,
    pub nrows: usize,
}

impl Covariates {
    pub fn ncols(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    pub fn get(&self, row: usize, col: usize) -> f64 {
        self.values[row * self.names.len() + col]
    }
}

/// A single `--use-covariates` entry.
#[derive(Debug, Clone, Copy)]
struct Spec {
    /// 1-based column number as the user wrote it (column 1 = sample names).
    file_col: usize,
    quantitative: bool,
}

fn parse_spec(s: &str, ncols_data: usize) -> Result<Spec> {
    let (num_part, quantitative) = match s.strip_suffix('q') {
        Some(rest) => (rest, true),
        None => (s, false),
    };
    let file_col: usize = num_part.parse().map_err(|_| {
        Error::input(format!("Could not parse covariate column spec {s:?}"))
    })?;
    // pyseer: `if cnum == 1 or cnum > c.shape[1] + 1` where shape[1] excludes
    // the index column, so the inclusive upper bound is ncols_data + 1.
    if file_col <= 1 || file_col > ncols_data + 1 {
        return Err(Error::input(format!(
            "Covariates columns values should be > 1 and less than or equal to \
             total number of columns ({})",
            ncols_data + 1
        )));
    }
    Ok(Spec {
        file_col,
        quantitative,
    })
}

/// Load covariates, subset to `phenotype_samples` (in that order) and encode.
///
/// Every phenotyped sample must appear in the covariate file; pyseer treats a
/// gap as fatal (`input.py:212`).
pub fn load_covariates(
    path: &Path,
    specs: Option<&[String]>,
    phenotype_samples: &SampleIndex,
) -> Result<Covariates> {
    let t = read_table(path, "Covariate file", true)?;

    let missing = phenotype_samples.difference(&t.index);
    if !missing.is_empty() {
        return Err(Error::input(
            "All samples with a phenotype must be present in covariate file",
        ));
    }

    // Reindex to phenotype order.
    let rows: Vec<usize> = phenotype_samples
        .names()
        .iter()
        .map(|n| t.index.get(n).expect("checked above"))
        .collect();
    let nrows = rows.len();

    let specs = match specs {
        None => return Ok(Covariates::default()),
        Some(s) if s.is_empty() => return Ok(Covariates::default()),
        Some(s) => s,
    };

    let mut names: Vec<String> = Vec::new();
    let mut columns: Vec<Vec<f64>> = Vec::new();

    for spec_str in specs {
        let spec = parse_spec(spec_str, t.ncols())?;
        // File column N (1-based, incl. index) is data column N-2 (0-based).
        let data_col = spec.file_col - 2;
        let col_name = &t.columns[data_col];

        if spec.quantitative {
            names.push(col_name.clone());
            columns.push(rows.iter().map(|&r| t.get(r, data_col)).collect());
        } else {
            let raw: Vec<&str> = rows.iter().map(|&r| t.raw_at(r, data_col)).collect();

            // Deterministic level order: numeric categories sort numerically so
            // that we match pyseer on its integer fixtures; otherwise sort as
            // strings.
            let mut levels: Vec<&str> = {
                let mut seen: Vec<&str> = raw.clone();
                seen.sort_unstable();
                seen.dedup();
                seen
            };
            let all_numeric = levels
                .iter()
                .all(|l| is_na(l) || l.parse::<f64>().is_ok());
            if all_numeric {
                levels.sort_by(|a, b| {
                    let x = a.parse::<f64>().unwrap_or(f64::NAN);
                    let y = b.parse::<f64>().unwrap_or(f64::NAN);
                    x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal)
                });
            }

            if levels.len() < 2 {
                return Err(Error::input(format!(
                    "Categorical covariate {col_name} has fewer than two levels"
                )));
            }
            // Drop the first as the reference level (pyseer: an arbitrary one).
            for (i, level) in levels.iter().skip(1).enumerate() {
                names.push(format!("{col_name}_{i}"));
                columns.push(
                    raw.iter()
                        .map(|v| if v == level { 1.0 } else { 0.0 })
                        .collect(),
                );
            }
        }
    }

    // Flatten column-major staging into the row-major block.
    let ncols = columns.len();
    let mut values = vec![0.0; nrows * ncols];
    for (c, col) in columns.iter().enumerate() {
        for (r, &v) in col.iter().enumerate() {
            values[r * ncols + c] = v;
        }
    }

    Ok(Covariates {
        names,
        values,
        nrows,
    })
}
