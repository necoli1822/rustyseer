// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust; the
// per-variant loop is rayon rather than multiprocessing.

//! The original SEER fixed-effects model, assembled.
//!
//! Port of `model.py:fit_null` and `model.py:fixed_effects_regression`. The
//! branch structure is the part that matters: which of pre-filter, plain
//! logistic, or Firth a variant ends up in decides both the reported numbers
//! and the `notes` column, so it is reproduced verbatim rather than tidied.

use crate::model::firth;
use crate::model::linalg::Design;
use crate::model::logit::{self, LogitError};
use crate::model::ols;
use crate::model::prefilter::pre_filtering;
use statrs::distribution::{ChiSquared, ContinuousCDF};

/// pyseer abandons a logistic fit whose variant standard error exceeds this and
/// refits with Firth (`model.py:332`).
const HIGH_BSE: f64 = 3.0;

/// Annotations pyseer writes to the `notes` column.
///
/// Kept as an ordered set so output is deterministic; pyseer uses a Python
/// `set`, whose iteration order is arbitrary, and formats it with
/// `",".join(sorted(notes))` at output time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Note {
    AfFilter,
    BadChisq,
    PreFilteringFailed,
    HighBse,
    PerfectlySeparableData,
    MatrixInversionError,
    FirthFail,
    MissingDataError,
    LrtFilteringFailed,
    /// `--exact-h2` only: the per-variant search stopped at an endpoint of
    /// `[0, 1]`, so the variance component is unidentified rather than
    /// estimated at that value.
    H2Boundary,
}

impl Note {
    pub fn as_str(self) -> &'static str {
        match self {
            Note::AfFilter => "af-filter",
            Note::BadChisq => "bad-chisq",
            Note::PreFilteringFailed => "pre-filtering-failed",
            Note::HighBse => "high-bse",
            Note::PerfectlySeparableData => "perfectly-separable-data",
            Note::MatrixInversionError => "matrix-inversion-error",
            Note::FirthFail => "firth-fail",
            Note::MissingDataError => "missing-data-error",
            Note::LrtFilteringFailed => "lrt-filtering-failed",
            Note::H2Boundary => "h2-at-boundary",
        }
    }
}

/// One row of SEER output (`classes.Seer`).
#[derive(Debug, Clone)]
pub struct SeerResult {
    pub variant: String,
    pub af: f64,
    pub prep: f64,
    pub pvalue: f64,
    pub kbeta: f64,
    pub bse: f64,
    pub intercept: f64,
    pub betas: Vec<f64>,
    pub max_lineage: Option<usize>,
    pub notes: Vec<Note>,
    /// Discarded before the regression ran.
    pub prefilter: bool,
    /// Discarded after the regression ran.
    pub filter: bool,
    /// Presence/absence vector, retained only when `--output-patterns` or
    /// `--print-samples` needs it. Left empty otherwise so the common path
    /// does not carry an `n`-length copy per variant.
    pub k: Vec<f64>,
}

impl SeerResult {
    fn early(variant: String, af: f64, prep: f64, notes: Vec<Note>, prefilter: bool, filter: bool) -> Self {
        Self {
            variant,
            af,
            prep,
            pvalue: f64::NAN,
            kbeta: f64::NAN,
            bse: f64::NAN,
            intercept: f64::NAN,
            betas: Vec::new(),
            max_lineage: None,
            notes,
            prefilter,
            filter,
            k: Vec::new(),
        }
    }

    /// Samples carrying the variant, sorted by name — pyseer's `kstrains`.
    ///
    /// Requires `k` to have been retained (see [`SeerResult::k`]).
    pub fn kstrains(
        &self,
        order: &crate::variants::NameOrder,
        samples: &crate::io::samples::SampleIndex,
    ) -> Vec<String> {
        strains(&self.k, order, samples, true)
    }

    /// Samples not carrying the variant, sorted by name.
    pub fn nkstrains(
        &self,
        order: &crate::variants::NameOrder,
        samples: &crate::io::samples::SampleIndex,
    ) -> Vec<String> {
        strains(&self.k, order, samples, false)
    }

    pub fn notes_string(&self) -> String {
        let mut v: Vec<&str> = self.notes.iter().map(|n| n.as_str()).collect();
        v.sort_unstable();
        v.join(",")
    }
}

/// Sample names carrying (`carrying = true`) or not carrying a variant, sorted
/// by name — pyseer's `kstrains` / `nkstrains`.
///
/// A missing call counts as carrying, because `NaN != 0.0` holds — matching
/// `input.py:439`, whose comment says as much ("This will include missing").
pub fn strains(
    k: &[f64],
    order: &crate::variants::NameOrder,
    samples: &crate::io::samples::SampleIndex,
    carrying: bool,
) -> Vec<String> {
    order
        .by_name
        .iter()
        .filter(|&&i| {
            k.get(i)
                .is_some_and(|v| if carrying { *v != 0.0 } else { *v == 0.0 })
        })
        .map(|&i| samples.name(i).to_string())
        .collect()
}

/// Read-only context shared by every variant, so the parallel loop borrows it.
pub struct SeerContext<'a> {
    /// Phenotypes, in sample order.
    pub p: &'a [f64],
    /// Population structure (MDS) columns; empty when `--no-distances`.
    pub m: &'a [Vec<f64>],
    /// Covariate columns; empty when none were requested.
    pub c: &'a [Vec<f64>],
    pub continuous: bool,
    /// Pre-filter p-value threshold.
    pub pret: f64,
    /// Post-fit p-value threshold.
    pub lrtt: f64,
    /// Null log-likelihood (binary) — `null_fit.llf` in pyseer.
    pub null_llf: f64,
    /// Null Firth penalised log-likelihood (binary, non-LMM).
    pub null_firth: f64,
}

impl SeerContext<'_> {
    fn nsamples(&self) -> usize {
        self.p.len()
    }

    /// Design matrix `[1, k, m..., c...]`.
    ///
    /// pyseer decides the layout by comparing row counts (`model.py:274-297`),
    /// which is its way of asking "was this supplied at all"; here the vectors
    /// are simply empty when absent.
    fn design(&self, k: &[f64]) -> Design {
        let n = self.nsamples();
        let ncols = 2 + self.m.len() + self.c.len();
        let mut x = Design::zeros(n, ncols);
        for i in 0..n {
            x.set(i, 0, 1.0);
            x.set(i, 1, k[i]);
            let mut col = 2;
            for mc in self.m {
                x.set(i, col, mc[i]);
                col += 1;
            }
            for cc in self.c {
                x.set(i, col, cc[i]);
                col += 1;
            }
        }
        x
    }

    /// Null design `[1, m..., c...]` — the same thing without the variant.
    pub fn null_design(&self) -> Design {
        let n = self.nsamples();
        let ncols = 1 + self.m.len() + self.c.len();
        let mut x = Design::zeros(n, ncols);
        for i in 0..n {
            x.set(i, 0, 1.0);
            let mut col = 1;
            for mc in self.m {
                x.set(i, col, mc[i]);
                col += 1;
            }
            for cc in self.c {
                x.set(i, col, cc[i]);
                col += 1;
            }
        }
        x
    }
}

/// Outcome of fitting the null model once, up front.
#[derive(Debug, Clone)]
pub struct NullFit {
    /// `llf` for binary phenotypes; the OLS log-likelihood for continuous.
    pub llf: f64,
    /// Firth penalised null likelihood; only meaningful for binary non-LMM runs.
    pub firth_llf: f64,
    /// Coefficients of `[1, m..., c...]`. `--lineage` without
    /// `--lineage-clusters` ranks the MDS components by their Wald statistic
    /// here, rather than refitting (`__main__.py:428-433`). Empty when the fit
    /// fell back to Firth.
    pub params: Vec<f64>,
    /// Standard errors matching `params`.
    pub bse: Vec<f64>,
}

/// Fit the null model `y ~ Wa` (`model.py:fit_null`).
///
/// Returns `None` if it cannot be fitted, which pyseer treats as fatal.
pub fn fit_null(ctx: &SeerContext, want_firth: bool) -> Option<NullFit> {
    let x = ctx.null_design();
    if ctx.continuous {
        let fit = ols::fit(&x, ctx.p)?;
        return Some(NullFit {
            llf: fit.llf,
            firth_llf: f64::NAN,
            params: fit.params,
            bse: fit.bse,
        });
    }

    let start = logit::start_params(ctx.p, x.ncols);
    let (llf, params, bse) = match logit::fit(&x, ctx.p, &start) {
        Ok(f) => (f.llf, f.params, f.bse),
        // pyseer retries the null with Powell when Newton hits a linear-algebra
        // error. Firth is the more useful fallback here and is already
        // available; a null that fails both is fatal either way.
        Err(_) => (firth::fit(&x, ctx.p, &start)?.fitll, Vec::new(), Vec::new()),
    };

    let firth_llf = if want_firth {
        firth::fit(&x, ctx.p, &start)?.fitll
    } else {
        f64::NAN
    };

    Some(NullFit {
        llf,
        firth_llf,
        params,
        bse,
    })
}

/// Chi-squared(1) survival function used for the likelihood-ratio p-value.
fn lrt_pvalue(null_ll: f64, fit_ll: f64) -> f64 {
    let lrstat = -2.0 * (null_ll - fit_ll);
    // pyseer: p = 1 unless the statistic is positive, which is its guard
    // against a "fit" that is worse than the null (non-convergence).
    if lrstat > 0.0 {
        let dist = ChiSquared::new(1.0).expect("dof 1 is valid");
        dist.sf(lrstat)
    } else {
        1.0
    }
}

/// Fit one variant.
///
/// `af_filtered` corresponds to pyseer passing `p is None` — the variant was
/// dropped on allele frequency upstream and only its identity is reported.
pub fn fit_variant(
    ctx: &SeerContext,
    variant: &str,
    k: &[f64],
    af: f64,
    af_filtered: bool,
) -> SeerResult {
    if af_filtered {
        return SeerResult::early(
            variant.to_string(),
            af,
            f64::NAN,
            vec![Note::AfFilter],
            true,
            false,
        );
    }

    let mut notes: Vec<Note> = Vec::new();

    let pf = pre_filtering(ctx.p, k, ctx.continuous);
    let mut bad_chisq = pf.bad_chisq;
    if bad_chisq {
        notes.push(Note::BadChisq);
    }
    if pf.p > ctx.pret || !pf.p.is_finite() {
        notes.push(Note::PreFilteringFailed);
        return SeerResult::early(variant.to_string(), af, pf.p, notes, true, false);
    }
    let prep = pf.p;

    let x = ctx.design(k);

    let (intercept, kbeta, betas, bse, pvalue);

    if ctx.continuous {
        match ols::fit(&x, ctx.p) {
            None => {
                notes.push(Note::MissingDataError);
                return SeerResult::early(variant.to_string(), af, prep, notes, false, true);
            }
            Some(fit) => {
                intercept = fit.params[0];
                kbeta = fit.params[1];
                betas = fit.params[2..].to_vec();
                bse = fit.bse[1];
                // Continuous phenotypes use the variant's t-test p-value, not a
                // likelihood-ratio test (`model.py:312`).
                pvalue = fit.pvalues[1];
            }
        }
    } else {
        let start = logit::start_params(ctx.p, x.ncols);
        let mut fitted: Option<(f64, f64, Vec<f64>, f64, f64)> = None;

        if !bad_chisq {
            match logit::fit(&x, ctx.p, &start) {
                Ok(fit) => {
                    if fit.bse[1] > HIGH_BSE {
                        bad_chisq = true;
                        notes.push(Note::HighBse);
                    } else {
                        fitted = Some((
                            fit.params[0],
                            fit.params[1],
                            fit.params[2..].to_vec(),
                            fit.bse[1],
                            lrt_pvalue(ctx.null_llf, fit.llf),
                        ));
                    }
                }
                Err(LogitError::PerfectSeparation) => {
                    bad_chisq = true;
                    notes.push(Note::PerfectlySeparableData);
                }
                Err(LogitError::Singular) => {
                    bad_chisq = true;
                    notes.push(Note::MatrixInversionError);
                }
                Err(LogitError::NonFinite) | Err(LogitError::Invalid) => {
                    notes.push(Note::MissingDataError);
                    return SeerResult::early(variant.to_string(), af, prep, notes, false, true);
                }
            }
        }

        if bad_chisq {
            match firth::fit(&x, ctx.p, &start) {
                None => {
                    notes.push(Note::FirthFail);
                    return SeerResult::early(variant.to_string(), af, prep, notes, false, true);
                }
                Some(fit) => {
                    fitted = Some((
                        fit.params[0],
                        fit.params[1],
                        fit.params[2..].to_vec(),
                        fit.bse.unwrap_or(f64::NAN),
                        lrt_pvalue(ctx.null_firth, fit.fitll),
                    ));
                }
            }
        }

        let (i0, kb, bs, se, pv) = match fitted {
            Some(v) => v,
            None => {
                notes.push(Note::MissingDataError);
                return SeerResult::early(variant.to_string(), af, prep, notes, false, true);
            }
        };
        intercept = i0;
        kbeta = kb;
        betas = bs;
        bse = se;
        pvalue = pv;
    }

    let filtered = pvalue > ctx.lrtt || !pvalue.is_finite() || !kbeta.is_finite();
    if filtered {
        notes.push(Note::LrtFilteringFailed);
    }

    SeerResult {
        variant: variant.to_string(),
        af,
        prep,
        pvalue,
        kbeta,
        bse,
        intercept,
        betas,
        max_lineage: None,
        notes,
        prefilter: false,
        filter: filtered,
        k: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx_for<'a>(p: &'a [f64], m: &'a [Vec<f64>], c: &'a [Vec<f64>], continuous: bool) -> SeerContext<'a> {
        SeerContext {
            p,
            m,
            c,
            continuous,
            pret: 1.0,
            lrtt: 1.0,
            null_llf: 0.0,
            null_firth: 0.0,
        }
    }

    #[test]
    fn af_filtered_variant_short_circuits() {
        let p = vec![0.0, 1.0, 0.0, 1.0];
        let ctx = ctx_for(&p, &[], &[], false);
        let r = fit_variant(&ctx, "v", &[0.0; 4], 0.001, true);
        assert!(r.prefilter && !r.filter);
        assert_eq!(r.notes_string(), "af-filter");
        assert!(r.pvalue.is_nan());
    }

    #[test]
    fn prefilter_threshold_stops_the_fit() {
        // A variant with no association: p-value near 1, threshold tiny.
        let n = 60;
        let p: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
        let k: Vec<f64> = (0..n).map(|i| ((i / 2) % 2) as f64).collect();
        let mut ctx = ctx_for(&p, &[], &[], false);
        ctx.pret = 1e-8;
        let r = fit_variant(&ctx, "v", &k, 0.5, false);
        assert!(r.prefilter);
        assert!(r.notes.contains(&Note::PreFilteringFailed));
    }

    #[test]
    fn notes_are_sorted_and_stable() {
        let mut r = SeerResult::early("v".into(), 0.1, 0.5, vec![], false, false);
        r.notes = vec![Note::LrtFilteringFailed, Note::BadChisq, Note::HighBse];
        assert_eq!(r.notes_string(), "bad-chisq,high-bse,lrt-filtering-failed");
    }

    #[test]
    fn design_matrix_layout_is_intercept_variant_then_structure() {
        let p = vec![0.0, 1.0, 0.0];
        let m = vec![vec![0.1, 0.2, 0.3]];
        let c = vec![vec![7.0, 8.0, 9.0]];
        let ctx = ctx_for(&p, &m, &c, true);
        let x = ctx.design(&[1.0, 0.0, 1.0]);
        assert_eq!((x.nrows, x.ncols), (3, 4));
        assert_eq!(x.get(0, 0), 1.0); // intercept
        assert_eq!(x.get(2, 1), 1.0); // variant
        assert_eq!(x.get(1, 2), 0.2); // MDS
        assert_eq!(x.get(1, 3), 8.0); // covariate
        // Null design drops only the variant column.
        let x0 = ctx.null_design();
        assert_eq!((x0.nrows, x0.ncols), (3, 3));
        assert_eq!(x0.get(1, 1), 0.2);
    }
}
