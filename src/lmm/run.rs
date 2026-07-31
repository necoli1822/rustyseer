// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0); mixed-model machinery follows FaST-LMM
// (Copyright 2014 Microsoft Corporation, Apache-2.0). Notice of changes:
// reimplemented in Rust; rayon over blocks instead of multiprocessing.

//! Block-wise LMM association scan.
//!
//! Port of `lmm.py:fit_lmm` and `fit_lmm_block`.
//!
//! # The test is a Wald test, not a likelihood-ratio test
//!
//! Despite the option being spelled `--lrt-pvalue`, `fit_lmm_block` computes
//! `beta^2 / var(beta)` and reads it off an F distribution
//! (`lmm.py:238-241`). `h2` is estimated once under the null and held fixed for
//! every variant, which is what makes the scan O(n) per variant.
//!
//! # Two thresholds that differ from the fixed-effects scan
//!
//! * pre-filter: `prep >= filter_pvalue` here, but `prep > pret` in
//!   `model.py:266`. A variant whose naive p-value lands exactly on the
//!   threshold is dropped by one model and kept by the other.
//! * `variant_h2` is the **square root** of the reported fraction of variance
//!   explained (`lmm.py:246`).

use crate::lmm::likelihood::{find_h2_for_variant, nll_eval, LmmResult};
use rayon::prelude::*;
use crate::lmm::spectral::Spectral;
use crate::model::prefilter::pre_filtering;
use crate::model::seer::Note;
use statrs::distribution::{ContinuousCDF, FisherSnedecor};

/// One row of LMM output (`classes.LMM`).
#[derive(Debug, Clone)]
pub struct LmmRow {
    /// Position of this variant in the block it was fitted with.
    ///
    /// Rows come back pre-filtered-first, not in input order (as they do
    /// upstream), so the caller needs this to find the variant's `k` again for
    /// `--output-patterns`, `--print-samples` and `--lineage`.
    pub index: usize,
    pub variant: String,
    pub af: f64,
    pub prep: f64,
    pub pvalue: f64,
    pub kbeta: f64,
    pub bse: f64,
    pub variant_h2: f64,
    /// Background `h2` this variant was tested against.
    ///
    /// The null estimate for every row in the default mode; the variant's own
    /// re-estimate under `--exact-h2`, where the gap between the two is what
    /// the flag exists to show.
    pub h2_used: f64,
    pub notes: Vec<Note>,
    pub prefilter: bool,
    pub filter: bool,
}

impl LmmRow {
    pub fn notes_string(&self) -> String {
        let mut v: Vec<&str> = self.notes.iter().map(|n| n.as_str()).collect();
        v.sort_unstable();
        v.join(",")
    }
}

/// A variant handed to the scan.
pub struct LmmInput {
    pub name: String,
    pub k: Vec<f64>,
    pub af: f64,
    /// Rejected by the allele-frequency filter upstream.
    pub af_filtered: bool,
}

/// Shared read-only context for the scan.
pub struct LmmContext<'a> {
    pub spectral: &'a Spectral,
    /// Rotated phenotype `U'y`.
    pub uy: &'a [f64],
    /// Raw phenotype, for the naive pre-filter.
    pub p: &'a [f64],
    pub h2: f64,
    pub continuous: bool,
    pub pret: f64,
    pub lrtt: f64,
    /// Re-estimate `h2` for each variant instead of reusing the null's
    /// (`--exact-h2`). See [`find_h2_for_variant`].
    pub exact_h2: bool,
}

/// Fit one block of variants.
///
/// The block is what makes this efficient: rotating a whole `n x m` matrix at
/// once amortises the pass over `U`, which is the only part that touches the
/// eigenvectors.
pub fn fit_block(ctx: &LmmContext, block: &[LmmInput]) -> Vec<LmmRow> {
    let mut out: Vec<LmmRow> = Vec::with_capacity(block.len());
    // Positions in `block` that survive the pre-filter, and their rotations.
    let mut kept: Vec<usize> = Vec::new();
    let mut kept_prep: Vec<f64> = Vec::new();
    let mut kept_notes: Vec<Vec<Note>> = Vec::new();
    let mut usnps: Vec<Vec<f64>> = Vec::new();

    for (i, v) in block.iter().enumerate() {
        if v.af_filtered {
            out.push(LmmRow {
                index: i,
                variant: v.name.clone(),
                af: v.af,
                prep: f64::NAN,
                pvalue: f64::NAN,
                kbeta: f64::NAN,
                bse: f64::NAN,
                variant_h2: f64::NAN,
                h2_used: f64::NAN,
                notes: vec![Note::AfFilter],
                prefilter: true,
                filter: false,
            });
            continue;
        }

        let pf = pre_filtering(ctx.p, &v.k, ctx.continuous);
        let mut notes = Vec::new();
        if pf.bad_chisq {
            notes.push(Note::BadChisq);
        }
        // `>=` here; the fixed-effects scan uses `>`.
        if pf.p >= ctx.pret || !pf.p.is_finite() {
            notes.push(Note::PreFilteringFailed);
            out.push(LmmRow {
                index: i,
                variant: v.name.clone(),
                af: v.af,
                prep: pf.p,
                pvalue: f64::NAN,
                kbeta: f64::NAN,
                bse: f64::NAN,
                variant_h2: f64::NAN,
                h2_used: f64::NAN,
                notes,
                prefilter: true,
                filter: false,
            });
            continue;
        }

        kept.push(i);
        kept_prep.push(pf.p);
        kept_notes.push(notes);
        usnps.push(ctx.spectral.rotate(&v.k));
    }

    if kept.is_empty() {
        return out;
    }

    // Populated only under `--exact-h2`; reported so the user can see how far
    // each variant moved the variance component.
    let mut variant_h2_used: Vec<f64> = Vec::new();

    // The shared-`h2` path fits the whole block against one covariance, which
    // is the entire point of the FaST-LMM factorisation. `--exact-h2` gives up
    // that sharing: each variant gets its own `h2`, its own `Sd`, and therefore
    // its own single-variant evaluation.
    let res = if ctx.exact_h2 {
        let mut merged = LmmResult {
            nll: f64::NAN,
            sigma2: f64::NAN,
            beta: Vec::with_capacity(usnps.len()),
            variance_beta: Vec::with_capacity(usnps.len()),
            fraction_variance_explained_beta: Vec::with_capacity(usnps.len()),
        };
        let per: Vec<(f64, LmmResult)> = usnps
            .par_iter()
            .map(|u| {
                let h2 = find_h2_for_variant(ctx.spectral, ctx.uy, u, ctx.h2);
                (
                    h2,
                    nll_eval(ctx.spectral, ctx.uy, h2, 1.0, 0.0, std::slice::from_ref(u)),
                )
            })
            .collect();
        for (h2, r) in &per {
            merged.beta.push(r.beta[0]);
            merged.variance_beta.push(r.variance_beta[0]);
            merged
                .fraction_variance_explained_beta
                .push(r.fraction_variance_explained_beta[0]);
            variant_h2_used.push(*h2);
        }
        merged
    } else {
        nll_eval(ctx.spectral, ctx.uy, ctx.h2, 1.0, 0.0, &usnps)
    };

    // F(1, n - (D + 1)); note the extra 1 for the variant itself.
    let dof2 = (ctx.spectral.n - (ctx.spectral.d + 1)) as f64;
    let fdist = FisherSnedecor::new(1.0, dof2.max(1.0)).ok();

    for (slot, &bi) in kept.iter().enumerate() {
        let v = &block[bi];
        let beta = res.beta[slot];
        let vbeta = res.variance_beta[slot];
        let stat = beta * beta / vbeta;
        let pvalue = match (&fdist, stat.is_finite()) {
            (Some(d), true) if stat >= 0.0 => d.sf(stat),
            _ => f64::NAN,
        };
        // Reported as a standard deviation, and `variant_h2` as a square root.
        let bse = vbeta.sqrt();
        let vh2 = res.fraction_variance_explained_beta[slot].sqrt();

        let mut notes = kept_notes[slot].clone();
        // A per-variant h2 that stops at an endpoint is the optimiser leaving
        // the interval, not an estimate: h2 = 1 says the residual has no
        // environmental component at all. The test still runs, but the row is
        // marked so the p-value is not read at face value.
        if let Some(&h2v) = variant_h2_used.get(slot) {
            if h2v <= 1e-6 || h2v >= 0.9999 {
                notes.push(Note::H2Boundary);
            }
        }
        let filtered = pvalue >= ctx.lrtt || !pvalue.is_finite();
        if filtered {
            notes.push(Note::LrtFilteringFailed);
        }
        out.push(LmmRow {
            index: bi,
            variant: v.name.clone(),
            af: v.af,
            prep: kept_prep[slot],
            pvalue,
            kbeta: beta,
            bse,
            variant_h2: vh2,
            h2_used: variant_h2_used.get(slot).copied().unwrap_or(ctx.h2),
            notes,
            prefilter: false,
            filter: filtered,
        });
    }

    // Restore input order: pre-filtered rows were emitted as encountered, the
    // rest appended after the block fit.
    let mut order: Vec<(usize, LmmRow)> = Vec::with_capacity(out.len());
    let mut pre_iter = 0usize;
    let mut kept_iter = 0usize;
    let n_pre = out.len() - kept.len();
    for (i, v) in block.iter().enumerate() {
        let is_kept = kept.get(kept_iter) == Some(&i);
        if is_kept {
            order.push((i, out[n_pre + kept_iter].clone()));
            kept_iter += 1;
        } else {
            order.push((i, out[pre_iter].clone()));
            pre_iter += 1;
        }
        let _ = v;
    }
    order.sort_by_key(|(i, _)| *i);
    order.into_iter().map(|(_, r)| r).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lmm::spectral::decompose;
    use crate::model::linalg::Design;

    fn setup(n: usize) -> (Spectral, Vec<f64>, Vec<f64>) {
        let mut k = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                k[i * n + j] = if i == j {
                    1.0
                } else if i / 8 == j / 8 {
                    0.4
                } else {
                    0.05
                };
            }
        }
        let mut cov = Design::zeros(n, 1);
        for i in 0..n {
            cov.set(i, 0, 1.0);
        }
        let sp = decompose(&k, n, &cov).unwrap();
        let p: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
        let uy = sp.rotate(&p);
        (sp, p, uy)
    }

    #[test]
    fn output_order_matches_input_order() {
        let n = 32;
        let (sp, p, uy) = setup(n);
        let ctx = LmmContext {
            spectral: &sp,
            uy: &uy,
            p: &p,
            h2: 0.5,
            continuous: false,
            pret: 1.0,
            lrtt: 1.0,
            exact_h2: false,
        };
        // Alternate af-filtered and real variants so the two output paths
        // interleave.
        let block: Vec<LmmInput> = (0..6)
            .map(|j| LmmInput {
                name: format!("v{j}"),
                k: (0..n).map(|i| ((i + j) % 3 == 0) as u8 as f64).collect(),
                af: 0.33,
                af_filtered: j % 2 == 0,
            })
            .collect();
        let rows = fit_block(&ctx, &block);
        assert_eq!(rows.len(), block.len());
        for (j, r) in rows.iter().enumerate() {
            assert_eq!(r.variant, format!("v{j}"), "row {j} out of order");
        }
        for (j, r) in rows.iter().enumerate() {
            if j % 2 == 0 {
                assert!(r.prefilter, "row {j} should be af-filtered");
                assert_eq!(r.notes_string(), "af-filter");
            }
        }
    }

    #[test]
    fn prefilter_threshold_is_inclusive() {
        let n = 32;
        let (sp, p, uy) = setup(n);
        let mut ctx = LmmContext {
            spectral: &sp,
            uy: &uy,
            p: &p,
            h2: 0.5,
            continuous: false,
            pret: 1.0,
            lrtt: 1.0,
            exact_h2: false,
        };
        // A variant with no association gives prep near 1; with pret = 1 the
        // `>=` comparison must reject it, unlike the fixed-effects `>`.
        let block = vec![LmmInput {
            name: "flat".into(),
            k: vec![1.0; n],
            af: 1.0,
            af_filtered: false,
        }];
        let rows = fit_block(&ctx, &block);
        assert!(rows[0].prefilter, "prep >= pret must pre-filter");

        ctx.pret = 2.0;
        let rows = fit_block(&ctx, &block);
        assert!(!rows[0].prefilter || rows[0].prep.is_nan());
    }

    #[test]
    fn variant_h2_is_a_square_root() {
        let n = 40;
        let (sp, p, uy) = setup(n);
        let ctx = LmmContext {
            spectral: &sp,
            uy: &uy,
            p: &p,
            h2: 0.4,
            continuous: false,
            pret: 1.0,
            lrtt: 1.0,
            exact_h2: false,
        };
        let k: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
        let block = vec![LmmInput {
            name: "assoc".into(),
            k: k.clone(),
            af: 0.5,
            af_filtered: false,
        }];
        let rows = fit_block(&ctx, &block);
        if !rows[0].prefilter {
            let usnps = vec![sp.rotate(&k)];
            let r = nll_eval(&sp, &uy, 0.4, 1.0, 0.0, &usnps);
            let want = r.fraction_variance_explained_beta[0].sqrt();
            assert!(
                (rows[0].variant_h2 - want).abs() < 1e-12,
                "{} vs {want}",
                rows[0].variant_h2
            );
        }
    }
}
