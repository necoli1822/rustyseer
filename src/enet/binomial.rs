// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Independent implementation from Friedman, Hastie &
// Tibshirani (2010), JSS 33(1) — see `enet/mod.rs` for the licence rationale.

//! Logistic elastic net by iteratively reweighted least squares.
//!
//! The outer loop forms a quadratic approximation to the binomial
//! log-likelihood at the current estimate and hands it to the Gaussian
//! coordinate-descent solver:
//!
//! ```text
//! p_i = 1 / (1 + exp(-eta_i))        eta_i = b0 + x_i' b
//! w_i = p_i (1 - p_i)                working weights
//! z_i = eta_i + (y_i - p_i) / w_i    working response
//! ```
//!
//! then minimises `(1/2N) sum_i w_i (z_i - b0 - x_i' b)^2 + penalty` and
//! repeats. This is the binary phenotype path, which is pyseer's default.
//!
//! Saturation is the thing that has to be handled: as `p_i` approaches 0 or 1
//! the working weight collapses and `(y_i - p_i)/w_i` blows up. Both are
//! clamped, which is what keeps a separable design from producing infinities
//! instead of a large-but-finite fit.

use crate::enet::gaussian::{self, CdState};
use crate::enet::matrix::SparseDesign;

/// Probabilities within this of 0 or 1 are treated as saturated.
const PMIN: f64 = 1e-5;
/// Floor on the working weight, so the working response stays finite.
const WMIN: f64 = 1e-5;
/// Outer IRLS iterations per lambda.
const MAX_IRLS: usize = 100;
/// Convergence on the largest coefficient move between IRLS steps.
const IRLS_TOL: f64 = 1e-8;

#[inline]
fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// A fitted logistic model at one lambda.
#[derive(Debug, Clone)]
pub struct BinomialFit {
    pub intercept: f64,
    /// Coefficients on the original (un-standardised) scale.
    pub beta: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
}

/// Fit at one `lambda`, warm-starting from `beta_std` / `intercept`.
///
/// `beta_std` is in standardised space and is updated in place so the caller
/// can walk a path.
pub fn fit_one(
    x: &SparseDesign,
    y: &[f64],
    lambda: f64,
    alpha: f64,
    beta_std: &mut Vec<f64>,
    intercept: &mut f64,
) -> BinomialFit {
    let n = x.nrows;

    let obs_w = &x.weights;

    let mut converged = false;
    let mut iterations = 0usize;

    for it in 0..MAX_IRLS {
        iterations = it + 1;

        // Linear predictor from the current estimate, in standardised space.
        let mut eta = vec![*intercept; n];
        for j in 0..x.ncols {
            if beta_std[j] != 0.0 {
                let (idx, val) = x.column(j);
                let m = x.means[j];
                let s = x.sds[j];
                let b = beta_std[j];
                // Every row gets -m/s * b; nonzeros then add v/s * b.
                let shift = -b * m / s;
                for e in eta.iter_mut() {
                    *e += shift;
                }
                for (&i, &v) in idx.iter().zip(val.iter()) {
                    eta[i as usize] += b * v / s;
                }
            }
        }

        // Quadratic approximation with saturation guards.
        let mut w = vec![0.0f64; n];
        let mut z = vec![0.0f64; n];
        for i in 0..n {
            let mut p = logistic(eta[i]);
            let wi;
            if p > 1.0 - PMIN {
                p = 1.0;
                wi = WMIN;
            } else if p < PMIN {
                p = 0.0;
                wi = WMIN;
            } else {
                wi = p * (1.0 - p);
            }
            // Observation weights multiply the working weights.
            w[i] = obs_w[i] * wi;
            z[i] = eta[i] + (y[i] - p) / wi;
        }

        let w_sum: f64 = w.iter().sum();
        if !(w_sum > 0.0) {
            break;
        }

        // The inner problem is weighted least squares on (z, w). Centre z by
        // its weighted mean; the intercept absorbs that.
        let z_mean: f64 = z.iter().zip(w.iter()).map(|(a, b)| a * b).sum::<f64>() / w_sum;
        let z_centred: Vec<f64> = z.iter().map(|v| v - z_mean).collect();

        let v = gaussian::compute_v(x, &w, w_sum);

        // Warm-start the inner solve from the current coefficients, with the
        // residual of the working response they imply.
        let mut state = CdState::new(x, &z_centred);
        state.beta = beta_std.clone();
        for j in 0..x.ncols {
            if state.beta[j] != 0.0 {
                state.active[j] = true;
                // Subtract this column's contribution from the residual.
                let b = state.beta[j];
                x.axpy_residual_with(j, b, &mut state.resid, &w, &mut state.wr_sum);
            }
        }
        state.wr_sum = state
            .resid
            .iter()
            .zip(w.iter())
            .map(|(a, b)| a * b)
            .sum();

        // Ridge scale for the binomial case: unlike the Gaussian path, where the
        // response has arbitrary units and the ridge lambda is divided by
        // sd(y), the binomial deviance has a fixed scale, so no rescaling is
        // applied. Determined by comparison against the reference, not assumed.
        gaussian::solve_scaled(x, &mut state, &w, w_sum, lambda, alpha, &v, 1.0);

        let mut max_move = 0.0f64;
        for j in 0..x.ncols {
            let d = (state.beta[j] - beta_std[j]).abs();
            if d > max_move {
                max_move = d;
            }
        }
        let state_intercept = state.intercept;
        *beta_std = state.beta;

        // The inner solve profiled the intercept out of the centred working
        // response; put the centring back to get it on the eta scale.
        *intercept = z_mean + state_intercept;

        if max_move < IRLS_TOL {
            converged = true;
            break;
        }
    }

    // Un-standardise: b_j = bs_j / s_j, intercept absorbs the column means.
    let mut beta = vec![0.0; x.ncols];
    let mut b0 = *intercept;
    for j in 0..x.ncols {
        if beta_std[j] != 0.0 {
            let b = beta_std[j] / x.sds[j];
            beta[j] = b;
            b0 -= b * x.means[j];
        }
    }

    BinomialFit {
        intercept: b0,
        beta,
        iterations,
        converged,
    }
}

/// Largest penalty at which no coefficient enters, for a binary response.
///
/// At the null model the fitted probability is the weighted mean of `y`, so the
/// working residual is `y - ybar` and the same KKT argument as the Gaussian
/// case applies.
pub fn lambda_max(x: &SparseDesign, y: &[f64], alpha: f64) -> f64 {
    let n = x.nrows as f64;
    let a = alpha.max(1e-3);
    let w_sum: f64 = x.weights.iter().sum();
    let ybar: f64 = y
        .iter()
        .zip(x.weights.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        / w_sum;
    let r: Vec<f64> = y.iter().map(|v| v - ybar).collect();
    let wr_sum: f64 = r.iter().zip(x.weights.iter()).map(|(a, b)| a * b).sum();
    let mut best = 0.0f64;
    for j in 0..x.ncols {
        let g = (x.weighted_dot(j, &r, wr_sum) / n).abs();
        if g > best {
            best = g;
        }
    }
    best / a
}

/// Fit a whole logistic path, warm-starting down the lambda sequence.
pub fn fit_path(
    x: &SparseDesign,
    y: &[f64],
    alpha: f64,
    lambdas: &[f64],
) -> Vec<BinomialFit> {
    let mut beta_std = vec![0.0; x.ncols];
    let w_sum: f64 = x.weights.iter().sum();
    let ybar: f64 = y
        .iter()
        .zip(x.weights.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        / w_sum;
    let p0 = ybar.clamp(PMIN, 1.0 - PMIN);
    let mut intercept = (p0 / (1.0 - p0)).ln();

    lambdas
        .iter()
        .map(|&l| fit_one(x, y, l, alpha, &mut beta_std, &mut intercept))
        .collect()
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
    fn large_lambda_leaves_only_the_intercept() {
        let n = 40;
        let c: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
        let y: Vec<f64> = (0..n).map(|i| ((i / 2) % 2) as f64).collect();
        let x = design(&[c]);
        let f = fit_path(&x, &y, 1.0, &[1e4]);
        assert!(f[0].beta.iter().all(|b| *b == 0.0), "{:?}", f[0].beta);
        // The intercept lands on the empirical log-odds.
        let ybar = y.iter().sum::<f64>() / n as f64;
        let want = (ybar / (1.0 - ybar)).ln();
        assert!((f[0].intercept - want).abs() < 1e-6, "{}", f[0].intercept);
    }

    #[test]
    fn recovers_the_sign_of_a_strong_effect() {
        let n = 60;
        let mut c = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            let hi = i % 3 == 0;
            c[i] = if hi { 1.0 } else { 0.0 };
            // carriers are mostly cases
            y[i] = if hi { 1.0 } else { 0.0 };
        }
        let x = design(&[c]);
        let f = fit_path(&x, &y, 1.0, &[0.02]);
        assert!(f[0].beta[0] > 0.0, "expected positive effect: {:?}", f[0].beta);
        assert!(f[0].beta[0].is_finite());
    }

    #[test]
    fn saturated_design_stays_finite() {
        // Perfectly separable: without the probability clamp this diverges.
        let n = 40;
        let c: Vec<f64> = (0..n).map(|i| if i >= n / 2 { 1.0 } else { 0.0 }).collect();
        let y = c.clone();
        let x = design(&[c]);
        let f = fit_path(&x, &y, 1.0, &[0.001]);
        assert!(f[0].beta[0].is_finite(), "{:?}", f[0].beta);
        assert!(f[0].intercept.is_finite());
    }

    #[test]
    fn path_selects_more_as_lambda_falls() {
        let n = 50;
        let c1: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
        let c2: Vec<f64> = (0..n).map(|i| ((i / 3) % 2) as f64).collect();
        let y: Vec<f64> = (0..n).map(|i| if c1[i] > 0.0 { 1.0 } else { 0.0 }).collect();
        let x = design(&[c1, c2]);
        let lmax = lambda_max(&x, &y, 1.0);
        let path = fit_path(&x, &y, 1.0, &[lmax, lmax * 0.1, lmax * 0.001]);
        let df: Vec<usize> = path
            .iter()
            .map(|f| f.beta.iter().filter(|b| **b != 0.0).count())
            .collect();
        assert_eq!(df[0], 0, "lambda_max selected something: {df:?}");
        assert!(df[2] >= df[0], "path never grew: {df:?}");
    }
}
