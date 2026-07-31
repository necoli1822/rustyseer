// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! Minimal `pandas.read_csv(index_col=0, sep='\t')` equivalent.
//!
//! Phenotypes, distances, similarity and covariates all arrive as a tab table
//! with a header row and sample names in column 0. Rather than pull in a
//! DataFrame crate we keep exactly what pyseer uses: an ordered row index,
//! column names, and a dense row-major `f64` block with NaN for missing.

use crate::error::{Error, Result};
use crate::io::reader::{open, trim_eol};
use crate::io::samples::SampleIndex;
use std::path::Path;

/// Strings pandas reads as NA by default (the subset that shows up in practice).
const NA: &[&str] = &[
    "", "NA", "N/A", "n/a", "NaN", "nan", "NAN", "null", "NULL", "None", "-", "#N/A", "1.#QNAN",
];

pub fn is_na(s: &str) -> bool {
    NA.contains(&s)
}

/// A parsed tab table: `index` (row names) x `columns`, values row-major.
#[derive(Debug, Clone)]
pub struct Table {
    pub index: SampleIndex,
    pub columns: Vec<String>,
    /// row-major, `index.len() * columns.len()`
    pub values: Vec<f64>,
    /// Raw (unparsed) cells, kept only when `keep_raw` was requested — the
    /// covariate loader needs the original strings to dummy-encode categoricals.
    pub raw: Option<Vec<String>>,
}

impl Table {
    pub fn nrows(&self) -> usize {
        self.index.len()
    }

    pub fn ncols(&self) -> usize {
        self.columns.len()
    }

    pub fn get(&self, row: usize, col: usize) -> f64 {
        self.values[row * self.columns.len() + col]
    }

    pub fn raw_at(&self, row: usize, col: usize) -> &str {
        &self.raw.as_ref().expect("raw not retained")[row * self.columns.len() + col]
    }

    pub fn column(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|c| c == name)
    }

    /// Extract one column as a dense vector (NaN for missing).
    pub fn col_values(&self, col: usize) -> Vec<f64> {
        (0..self.nrows()).map(|r| self.get(r, col)).collect()
    }
}

/// Read a tab table with a header row and row names in column 0.
///
/// `what` names the file in error messages, matching pyseer's wording where it
/// has one. `keep_raw` retains the original cell strings for categorical use.
pub fn read_table(path: &Path, what: &str, keep_raw: bool) -> Result<Table> {
    let mut rdr = open(path)?;
    let mut line = String::new();

    if rdr
        .read_line(&mut line)
        .map_err(|e| Error::io(path, e))?
        == 0
    {
        return Err(Error::input(format!("{what} is empty")));
    }
    // Header: drop the (possibly blank) index-column label.
    //
    // A trailing tab is tolerated. `tests/similarity.tsv.gz` ends its header
    // line with one, giving 1839 fields against 1838 in each data row; pandas
    // absorbs that silently, and rejecting it would refuse a file the reference
    // reads fine.
    let mut columns: Vec<String> = trim_eol(&line)
        .split('\t')
        .skip(1)
        .map(|s| s.trim().to_string())
        .collect();
    if columns.len() > 1 && columns.last().is_some_and(|c| c.is_empty()) {
        columns.pop();
    }

    let ncol = columns.len();
    let mut names = Vec::new();
    let mut values = Vec::new();
    let mut raw = if keep_raw { Some(Vec::new()) } else { None };

    let mut lineno = 1usize;
    loop {
        line.clear();
        lineno += 1;
        if rdr
            .read_line(&mut line)
            .map_err(|e| Error::io(path, e))?
            == 0
        {
            break;
        }
        let l = trim_eol(&line);
        // Skip blank rows, including a line that is nothing but separators.
        // `tests/similarity.tsv.gz` ends with a bare "\t\n"; pandas drops such
        // a row, and treating it as data would report a column-count mismatch
        // on a file the reference reads without complaint.
        if l.is_empty() || l.chars().all(|c| c == '\t' || c.is_whitespace()) {
            continue;
        }
        let mut it = l.split('\t');
        let name = it
            .next()
            .ok_or_else(|| Error::parse(path, lineno, "missing row name"))?;
        names.push(name.trim().to_string());

        let mut seen = 0usize;
        for cell in it {
            let c = cell.trim();
            values.push(if is_na(c) {
                f64::NAN
            } else {
                c.parse::<f64>().unwrap_or(f64::NAN)
            });
            if let Some(r) = raw.as_mut() {
                r.push(c.to_string());
            }
            seen += 1;
        }
        if seen != ncol {
            return Err(Error::parse(
                path,
                lineno,
                format!("expected {ncol} value columns, found {seen}"),
            ));
        }
    }

    let index = SampleIndex::from_names(names, what)?;
    Ok(Table {
        index,
        columns,
        values,
        raw,
    })
}

/// Load the phenotype vector.
///
/// Port of `input.py:load_phenotypes`. Order of operations is load-bearing:
/// pick the column *first*, then drop missing — so a sample missing only in an
/// unselected column survives.
pub fn load_phenotypes(path: &Path, column: Option<&str>) -> Result<Phenotypes> {
    let t = read_table(path, "Phenotype file", true)?;
    if t.ncols() < 1 {
        return Err(Error::input(
            "Phenotype file must contain at least one phenotype column",
        ));
    }
    let col = match column {
        None => t.ncols() - 1,
        Some(name) => t
            .column(name)
            .ok_or_else(|| Error::input(format!("Phenotype column {name} not found")))?,
    };

    // pandas would raise on a non-numeric column; we detect a cell that is
    // neither NA nor parseable and report it the same way.
    for r in 0..t.nrows() {
        let cell = t.raw_at(r, col);
        if !is_na(cell) && cell.parse::<f64>().is_err() {
            return Err(Error::input("Phenotypes must be numeric"));
        }
    }

    let mut names = Vec::new();
    let mut values = Vec::new();
    for r in 0..t.nrows() {
        let v = t.get(r, col);
        if v.is_nan() {
            continue; // dropna()
        }
        names.push(t.index.name(r).to_string());
        values.push(v);
    }

    let samples = SampleIndex::from_names(names, "Phenotype file")?;
    Ok(Phenotypes {
        samples,
        values,
        name: t.columns[col].clone(),
    })
}

#[derive(Debug, Clone)]
pub struct Phenotypes {
    pub samples: SampleIndex,
    pub values: Vec<f64>,
    pub name: String,
}

impl Phenotypes {
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// True when every observed value is 0 or 1.
    ///
    /// pyseer applies the same test to decide binary vs continuous when the
    /// user has not forced it with `--continuous`.
    pub fn looks_binary(&self) -> bool {
        self.values.iter().all(|&v| v == 0.0 || v == 1.0)
    }
}
