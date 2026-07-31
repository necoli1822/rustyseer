// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! Variant input: k-mers, Rtab presence/absence, and VCF.
//!
//! Port of `input.py:read_variant`. Each format only decides *which samples
//! carry the variant*; everything downstream of that (allele frequency, the
//! ordered presence vector, missingness) is shared and lives in
//! [`VariantBuilder`].

pub mod kmer;
pub mod rtab;
pub mod vcf;

use crate::error::Result;
use crate::io::samples::SampleIndex;

/// A parsed variant, in phenotype-index order.
#[derive(Debug, Clone)]
pub struct Variant {
    pub name: String,
    /// Presence/absence in `samples` order. 1.0 present, 0.0 absent, NaN missing.
    pub k: Vec<f64>,
    /// Allele frequency. NOTE: pyseer counts *missing* calls as present here
    /// (`input.py:446`, `af = len(kstrains) / len(all_strains)` where kstrains
    /// includes NaN entries). Preserved deliberately.
    pub af: f64,
    /// Fraction of samples with a missing call.
    pub missing: f64,
}

impl Variant {
    /// Samples carrying the variant, sorted by name (pyseer's `kstrains`).
    pub fn kstrains(&self, order: &NameOrder, samples: &SampleIndex) -> Vec<String> {
        order
            .by_name
            .iter()
            .filter(|&&i| self.k[i] != 0.0)
            .map(|&i| samples.name(i).to_string())
            .collect()
    }

    /// Samples not carrying the variant, sorted by name (pyseer's `nkstrains`).
    pub fn nkstrains(&self, order: &NameOrder, samples: &SampleIndex) -> Vec<String> {
        order
            .by_name
            .iter()
            .filter(|&&i| self.k[i] == 0.0)
            .map(|&i| samples.name(i).to_string())
            .collect()
    }
}

/// Sample positions sorted by name.
///
/// `kstrains`/`nkstrains` are `sorted(...)` in pyseer, i.e. lexicographic by
/// sample name rather than phenotype-file order. Computing that once and
/// reusing it keeps the per-variant path free of allocation and sorting.
#[derive(Debug, Clone)]
pub struct NameOrder {
    pub by_name: Vec<usize>,
}

impl NameOrder {
    pub fn new(samples: &SampleIndex) -> Self {
        let mut by_name: Vec<usize> = (0..samples.len()).collect();
        by_name.sort_by(|&a, &b| samples.name(a).cmp(samples.name(b)));
        Self { by_name }
    }
}

/// Accumulates per-sample calls for one variant, then finalises them the way
/// `read_variant`'s shared tail does.
///
/// Reused across variants (`reset` between records) so the hot loop does not
/// reallocate.
pub struct VariantBuilder {
    n: usize,
    /// Value recorded for a sample, meaningful only where `present` is set.
    vals: Vec<f64>,
    /// Whether the sample appeared in pyseer's dict `d` at all.
    present: Vec<bool>,
    /// Samples touched this record, so `reset` is O(touched) not O(n).
    touched: Vec<usize>,
}

impl VariantBuilder {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            vals: vec![0.0; n],
            present: vec![false; n],
            touched: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        for &i in &self.touched {
            self.present[i] = false;
            self.vals[i] = 0.0;
        }
        self.touched.clear();
    }

    /// Record a call. `d[sample] = value` in pyseer terms.
    pub fn set(&mut self, i: usize, value: f64) {
        if !self.present[i] {
            self.present[i] = true;
            self.touched.push(i);
        }
        self.vals[i] = value;
    }

    /// True if the sample already has a call (pyseer's `sample in d`).
    pub fn has(&self, i: usize) -> bool {
        self.present[i]
    }

    pub fn value(&self, i: usize) -> f64 {
        self.vals[i]
    }

    /// Undo a call (pyseer's `del d[sample]`), used by the VCF hom-ref path.
    pub fn unset(&mut self, i: usize) {
        if self.present[i] {
            self.present[i] = false;
            self.vals[i] = 0.0;
        }
    }

    /// Materialise the variant.
    ///
    /// Absent samples default to 0 (`input.py:443`), `af` is the fraction of
    /// samples that appeared in `d` — missing calls included — and `missing`
    /// is the NaN fraction.
    pub fn finish(&self, name: String) -> Variant {
        let mut k = vec![0.0f64; self.n];
        let mut n_present = 0usize;
        let mut n_missing = 0usize;
        for i in 0..self.n {
            if self.present[i] {
                n_present += 1;
                let v = self.vals[i];
                k[i] = v;
                if v.is_nan() {
                    n_missing += 1;
                }
            }
        }
        Variant {
            name,
            k,
            af: n_present as f64 / self.n as f64,
            missing: n_missing as f64 / self.n as f64,
        }
    }

    pub fn n_samples(&self) -> usize {
        self.n
    }
}

/// Streaming source of variants.
///
/// Returning `Ok(None)` means end of input; a record that exists but is skipped
/// (filtered VCF site, name not in `keep_list`) yields `Ok(Some(None))` so the
/// caller can keep the variant *index* aligned with pyseer, which emits a row
/// for filtered variants too.
pub trait VariantSource {
    fn next_variant(&mut self) -> Result<Option<Option<Variant>>>;
}

/// Variant file kind, mirroring pyseer's `--kmers` / `--vcf` / `--pres`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarType {
    Kmers,
    Vcf,
    Rtab,
}
