// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust on faer
// instead of statsmodels.

//! Ordinary least squares, matching `statsmodels.OLS`.
//!
//! pyseer uses OLS for continuous phenotypes and reads back `params[1]`,
//! `bse[1]` and `pvalues[1]` — the variant's coefficient, its standard error
//! and its two-sided t-test p-value (`model.py:307-312`).
//!
//! statsmodels builds OLS on `np.linalg.pinv(exog)` rather than solving the
//! normal equations, and derives `df_resid` from the *rank* of the design. Both
//! choices matter on rank-deficient designs, which occur here whenever a
//! variant is collinear with an MDS component, so they are reproduced rather
//! than replaced with a Cholesky solve.

use crate::model::linalg::{pinv, Design};
use statrs::distribution::{ContinuousCDF, StudentsT};

#[derive(Debug, Clone)]
pub struct OlsFit {
    pub params: Vec<f64>,
    pub bse: Vec<f64>,
    pub pvalues: Vec<f64>,
    /// n - rank(X)
    pub df_resid: f64,
    /// Residual sum of squares.
    pub ssr: f64,
    /// Log-likelihood, matching `statsmodels` `llf`.
    pub llf: f64,
}

/// Fit `y ~ X`. `X` must already contain an intercept column if one is wanted.
///
/// Returns `None` if the design contains non-finite entries (statsmodels raises
/// `MissingDataError`) or the SVD fails.
pub fn fit(x: &Design, y: &[f64]) -> Option<OlsFit> {
    if x.nrows != y.len() || x.ncols == 0 || x.nrows == 0 {
        return None;
    }
    if x.has_nonfinite() || y.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let xm = x.to_faer();
    let (pi, rank) = pinv(&xm)?;

    // params = pinv(X) y
    let p = x.ncols;
    let n = x.nrows;
    let params: Vec<f64> = (0..p)
        .map(|i| (0..n).map(|j| pi[(i, j)] * y[j]).sum())
        .collect();

    // normalized_cov_params = pinv(X) pinv(X)'
    let mut ncp_diag = vec![0.0f64; p];
    for i in 0..p {
        ncp_diag[i] = (0..n).map(|j| pi[(i, j)] * pi[(i, j)]).sum();
    }

    let fitted: Vec<f64> = (0..n)
        .map(|i| (0..p).map(|c| x.get(i, c) * params[c]).sum())
        .collect();
    let ssr: f64 = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| (yi - fi) * (yi - fi))
        .sum();

    let df_resid = n as f64 - rank as f64;
    if df_resid <= 0.0 {
        return None;
    }
    let scale = ssr / df_resid;

    let bse: Vec<f64> = ncp_diag.iter().map(|&d| (d * scale).sqrt()).collect();

    let dist = StudentsT::new(0.0, 1.0, df_resid).ok()?;
    let pvalues: Vec<f64> = params
        .iter()
        .zip(bse.iter())
        .map(|(&b, &se)| {
            if se == 0.0 || !se.is_finite() {
                f64::NAN
            } else {
                // `sf`, not `1 - cdf`: in the far tail cdf(x) rounds to 1.0 and
                // the subtraction throws away every significant digit. A
                // p-value of 1.5e-12 came out wrong in the 5th digit that way.
                2.0 * dist.sf((b / se).abs())
            }
        })
        .collect();

    // statsmodels: llf = -n/2 (log(2 pi) + log(ssr/n) + 1)
    let nf = n as f64;
    let llf = -0.5 * nf * ((2.0 * std::f64::consts::PI).ln() + (ssr / nf).ln() + 1.0);

    Some(OlsFit {
        params,
        bse,
        pvalues,
        df_resid,
        ssr,
        llf,
    })
}
