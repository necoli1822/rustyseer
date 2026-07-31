// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Independent implementation from Friedman, Hastie &
// Tibshirani (2010), JSS 33(1) — see `enet/mod.rs` for the licence rationale.

//! Regularisation path.
//!
//! `lambda_max` is the smallest penalty at which every coefficient is still
//! zero. From the KKT conditions of the elastic-net problem, a coefficient
//! enters as soon as `|(1/N) sum_i w_i x_ij (y_i - ybar_w)| > lambda * alpha`,
//! so
//!
//! ```text
//! lambda_max = max_j |(1/N) sum_i w_i x_ij (y_i - ybar_w)| / alpha
//! ```
//!
//! and the path is `nlambda` points spaced evenly on a log scale from there
//! down to `lambda_min_ratio * lambda_max`. Fitting from the sparsest end
//! downward lets every solve warm-start from the previous one, which is what
//! makes the whole path cost about as much as a few isolated fits.

use crate::enet::gaussian::{self, CdState};
use crate::enet::matrix::SparseDesign;

pub const NLAMBDA: usize = 100;

/// Ridge (`alpha = 0`) has no finite `lambda_max` — nothing ever enters at a
/// finite penalty — so a small surrogate is substituted, as the reference
/// implementation documents.
const MIN_ALPHA: f64 = 1e-3;

/// `1e-2` when there are fewer samples than predictors, `1e-4` otherwise.
///
/// Note the direction. The wide case stops *earlier*, not later: with more
/// predictors than observations the model saturates quickly, so there is no
/// point walking the penalty down four orders of magnitude. k-mer designs are
/// always wide, so this is the branch that matters here.
///
/// Confirmed against the reference across the boundary — (50, 49) and (50, 50)
/// give ratios of 3.7e-4 and 4.0e-4, while (50, 51) and (50, 188) give exactly
/// 1e-2. Having these the wrong way round shifts the whole lambda grid: the
/// step between neighbours becomes 0.911 instead of 0.955, and the selected
/// penalty lands between grid points.
pub fn lambda_min_ratio(nrows: usize, ncols: usize) -> f64 {
    if nrows < ncols {
        1e-2
    } else {
        1e-4
    }
}

/// Largest penalty that leaves every coefficient at zero.
pub fn lambda_max(x: &SparseDesign, y_centred: &[f64], alpha: f64) -> f64 {
    let n = x.nrows as f64;
    let a = alpha.max(MIN_ALPHA);
    let wr_sum: f64 = y_centred
        .iter()
        .zip(x.weights.iter())
        .map(|(p, q)| p * q)
        .sum();
    let mut best = 0.0f64;
    for j in 0..x.ncols {
        let g = (x.weighted_dot(j, y_centred, wr_sum) / n).abs();
        if g > best {
            best = g;
        }
    }
    best / a
}

/// Build the descending log-spaced sequence.
pub fn lambda_path(lmax: f64, ratio: f64, nlambda: usize) -> Vec<f64> {
    if nlambda == 0 || !(lmax > 0.0) {
        return Vec::new();
    }
    if nlambda == 1 {
        return vec![lmax];
    }
    let log_max = lmax.ln();
    let log_min = (lmax * ratio).ln();
    let step = (log_max - log_min) / (nlambda - 1) as f64;
    (0..nlambda)
        .map(|i| {
            // The endpoints are set exactly rather than via exp(ln(x)), which
            // is not the identity in floating point. One ulp below lambda_max
            // is enough to let the variant sitting exactly at the entry
            // threshold into the model, so the first fit reports one selected
            // variant where it should report none — and if the CV curve is
            // minimised at lambda_max, that lands in the output.
            if i == 0 {
                lmax
            } else if i == nlambda - 1 {
                lmax * ratio
            } else {
                (log_max - step * i as f64).exp()
            }
        })
        .collect()
}

/// One fitted model along the path.
#[derive(Debug, Clone)]
pub struct PathFit {
    pub lambda: f64,
    pub intercept: f64,
    /// Coefficients on the original (un-standardised) scale.
    pub beta: Vec<f64>,
    /// Number of nonzero coefficients.
    pub df: usize,
}

/// Fit the whole Gaussian path, warm-starting down the sequence.
pub fn fit_path_gaussian(
    x: &SparseDesign,
    y: &[f64],
    alpha: f64,
    lambdas: Option<&[f64]>,
) -> Vec<PathFit> {
    let w = x.weights.clone();
    let w_sum: f64 = w.iter().sum();
    let y_mean: f64 = y.iter().zip(w.iter()).map(|(a, b)| a * b).sum::<f64>() / w_sum;
    // The *design* is standardised; the response is only centred.
    //
    // Verified against the reference on a single-predictor lasso, where the
    // solution is closed form. With standardised x and centred y,
    //   beta_std = S(<xs, yc>/N, lambda),  beta = beta_std / sd(x)
    // reproduces the reference exactly at every lambda tested, while additionally
    // scaling y by sd(y) does not. Getting this wrong shifts every coefficient
    // by a few percent — it is not a rounding-level detail.
    let y_centred: Vec<f64> = y.iter().map(|v| v - y_mean).collect();
    // Scale used by the ridge half of the penalty; see `gaussian::solve_scaled`.
    let y_var: f64 = y_centred
        .iter()
        .zip(w.iter())
        .map(|(v, wi)| wi * v * v)
        .sum::<f64>()
        / x.nrows as f64;
    let y_sd = if y_var > 0.0 { y_var.sqrt() } else { 1.0 };

    let seq: Vec<f64> = match lambdas {
        Some(l) => l.to_vec(),
        None => {
            let lmax = lambda_max(x, &y_centred, alpha);
            lambda_path(lmax, lambda_min_ratio(x.nrows, x.ncols), NLAMBDA)
        }
    };

    let v = gaussian::compute_v(x, &w, w_sum);
    let mut state = CdState::new(x, &y_centred);
    let mut out = Vec::with_capacity(seq.len());

    for &lambda in &seq {
        gaussian::solve_scaled(x, &mut state, &w, w_sum, lambda, alpha, &v, y_sd);
        let (intercept, beta) = gaussian::unstandardise(x, &state.beta, y_mean);
        let df = beta.iter().filter(|b| **b != 0.0).count();
        out.push(PathFit {
            lambda,
            intercept,
            beta,
            df,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn design(cols: &[Vec<f64>]) -> SparseDesign {
        let n = cols[0].len();
        let p = cols.len();
        let mut indptr = vec![0usize];
        let mut indices = Vec::new();
        let mut values = Vec::new();
        for c in cols {
            for (i, &v) in c.iter().enumerate() {
                if v != 0.0 {
                    indices.push(i as u32);
                    values.push(v);
                }
            }
            indptr.push(indices.len());
        }
        SparseDesign::new(n, p, indptr, indices, values, None).unwrap()
    }

    #[test]
    fn path_is_descending_and_spans_the_ratio() {
        let l = lambda_path(10.0, 1e-4, 100);
        assert_eq!(l.len(), 100);
        assert!((l[0] - 10.0).abs() < 1e-12);
        assert!((l[99] - 10.0 * 1e-4).abs() < 1e-12);
        for w in l.windows(2) {
            assert!(w[0] > w[1], "not descending");
        }
        // Log-spacing: consecutive ratios are constant.
        let r0 = l[1] / l[0];
        for w in l.windows(2) {
            assert!((w[1] / w[0] - r0).abs() < 1e-12);
        }
    }

    #[test]
    fn lambda_min_ratio_switches_on_the_wide_case() {
        assert_eq!(lambda_min_ratio(50, 1000), 1e-2); // n < p, the k-mer regime
        assert_eq!(lambda_min_ratio(1000, 50), 1e-4);
        // Verified against the reference right at the boundary.
        assert_eq!(lambda_min_ratio(50, 51), 1e-2);
        assert_eq!(lambda_min_ratio(50, 50), 1e-4);
        assert_eq!(lambda_min_ratio(50, 49), 1e-4);
    }

    #[test]
    fn at_lambda_max_nothing_is_selected_and_just_below_something_is() {
        let x1 = vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let x2 = vec![1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let y: Vec<f64> = x1.iter().map(|v| 3.0 * v).collect();
        let x = design(&[x1, x2]);

        let w_sum: f64 = x.weights.iter().sum();
        let ymean: f64 = y.iter().zip(x.weights.iter()).map(|(a, b)| a * b).sum::<f64>() / w_sum;
        let yc: Vec<f64> = y.iter().map(|v| v - ymean).collect();
        let lmax = lambda_max(&x, &yc, 1.0);

        let at = fit_path_gaussian(&x, &y, 1.0, Some(&[lmax]));
        assert_eq!(at[0].df, 0, "something entered at lambda_max: {:?}", at[0].beta);

        let below = fit_path_gaussian(&x, &y, 1.0, Some(&[lmax * 0.98]));
        assert!(below[0].df >= 1, "nothing entered below lambda_max");
    }

    #[test]
    fn path_selects_monotonically_more_as_lambda_falls() {
        let x1 = vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let x2 = vec![1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let x3 = vec![0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let y: Vec<f64> = (0..8).map(|i| 3.0 * x1[i] + 1.5 * x2[i]).collect();
        let x = design(&[x1, x2, x3]);
        let path = fit_path_gaussian(&x, &y, 1.0, None);
        assert_eq!(path.len(), NLAMBDA);
        assert_eq!(path[0].df, 0, "lambda_max should select nothing");
        assert!(path[NLAMBDA - 1].df >= 2, "path never reached a full model");
        // Lasso df is not strictly monotone, but the endpoints must bracket.
        assert!(path[NLAMBDA - 1].df >= path[0].df);
    }

    #[test]
    fn intercept_alone_reproduces_the_weighted_mean_at_lambda_max() {
        let c = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![1.0, 4.0, 2.0, 9.0];
        let x = design(&[c]);
        let w_sum: f64 = x.weights.iter().sum();
        let ymean: f64 = y.iter().zip(x.weights.iter()).map(|(a, b)| a * b).sum::<f64>() / w_sum;
        let yc: Vec<f64> = y.iter().map(|v| v - ymean).collect();
        let lmax = lambda_max(&x, &yc, 1.0);
        let f = fit_path_gaussian(&x, &y, 1.0, Some(&[lmax]));
        assert!((f[0].intercept - ymean).abs() < 1e-10);
    }
}
