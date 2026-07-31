// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: rayon over a streamed block
// instead of `multiprocessing.Pool.starmap`.

//! Parallel driver for the fixed-effects scan.
//!
//! pyseer parallelises with `multiprocessing.Pool` (`__main__.py:519`), which
//! pickles the phenotype vector, the MDS matrix and the covariates into every
//! worker and forces numpy down to one thread to avoid oversubscription
//! (`model.py:8-12` sets `OMP_NUM_THREADS=1`). Here the shared inputs are
//! borrowed, so there is nothing to copy and no reason to disable threading in
//! the linear algebra.
//!
//! Variants are read serially — the input is a stream — and fitted in blocks so
//! that reading overlaps with computing. Output order matches input order
//! regardless of thread count, which the test suite asserts.

use crate::error::Result;
use crate::model::seer::{fit_variant, SeerContext, SeerResult};
use crate::variants::{Variant, VariantSource};
use rayon::prelude::*;

/// Variants fitted per rayon batch.
///
/// Large enough to amortise the join, small enough that a scan streams rather
/// than buffering the whole file.
pub const BLOCK: usize = 4096;

/// A variant paired with whether the allele-frequency filter rejected it.
struct Pending {
    variant: Variant,
    af_filtered: bool,
}

/// Allele-frequency and missingness filter applied before fitting
/// (`__main__.py` `--min-af` / `--max-af` / `--max-missing`).
#[derive(Debug, Clone, Copy)]
pub struct AfFilter {
    pub min_af: f64,
    pub max_af: f64,
    pub max_missing: f64,
}

impl Default for AfFilter {
    fn default() -> Self {
        Self {
            min_af: 0.01,
            max_af: 0.99,
            max_missing: 0.05,
        }
    }
}

impl AfFilter {
    fn rejects(&self, v: &Variant) -> bool {
        v.af < self.min_af || v.af > self.max_af || v.missing > self.max_missing
    }
}

/// Fit every variant from `source`, in input order.
///
/// `sink` is called with each block's results as they complete, so a long scan
/// streams output instead of accumulating it.
///
/// `keep_k` retains each variant's presence vector on the result, which
/// `--output-patterns` and `--print-samples` need. It is off by default: the
/// vector is `n` doubles per variant and nothing else reads it.
pub fn run<S, F>(
    source: &mut S,
    ctx: &SeerContext,
    af: &AfFilter,
    keep_k: bool,
    mut sink: F,
) -> Result<RunStats>
where
    // `?Sized` so a `&mut dyn VariantSource` works: the CLI picks the source at
    // runtime from --kmers / --pres / --vcf.
    S: VariantSource + ?Sized,
    F: FnMut(&[SeerResult]),
{
    let mut stats = RunStats::default();
    let mut block: Vec<Pending> = Vec::with_capacity(BLOCK);

    loop {
        // Fill a block from the stream.
        let eof = loop {
            if block.len() >= BLOCK {
                break false;
            }
            match source.next_variant()? {
                None => break true,
                Some(None) => {
                    stats.skipped += 1;
                }
                Some(Some(variant)) => {
                    let af_filtered = af.rejects(&variant);
                    block.push(Pending {
                        variant,
                        af_filtered,
                    });
                }
            }
        };

        if !block.is_empty() {
            // `map` on an indexed parallel iterator preserves order, so results
            // are reproducible and independent of thread count.
            let mut results: Vec<SeerResult> = block
                .par_iter()
                .map(|p| {
                    fit_variant(
                        ctx,
                        &p.variant.name,
                        &p.variant.k,
                        p.variant.af,
                        p.af_filtered,
                    )
                })
                .collect();
            if keep_k {
                for (r, p) in results.iter_mut().zip(block.iter()) {
                    r.k = p.variant.k.clone();
                }
            }

            for r in &results {
                stats.total += 1;
                if r.prefilter {
                    stats.prefiltered += 1;
                } else if r.filter {
                    stats.filtered += 1;
                } else {
                    stats.passed += 1;
                }
            }
            sink(&results);
            block.clear();
        }

        if eof {
            break;
        }
    }

    Ok(stats)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RunStats {
    pub total: usize,
    /// Rejected before the regression (AF filter or pre-filter).
    pub prefiltered: usize,
    /// Rejected after the regression (p-value threshold, fit failure).
    pub filtered: usize,
    pub passed: usize,
    /// Records the source declined to parse (not in `keep`, filtered VCF site).
    pub skipped: usize,
}
