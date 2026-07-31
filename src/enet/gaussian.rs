// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Independent implementation from Friedman, Hastie &
// Tibshirani (2010), JSS 33(1) — see `enet/mod.rs` for the licence rationale.

//! Weighted least-squares elastic net by cyclic coordinate descent.
//!
//! Minimises, over the standardised design,
//!
//! ```text
//! (1/2N) sum_i w_i (y_i - b0 - x_i' b)^2 + lambda [ (1-a)/2 ||b||^2 + a ||b||_1 ]
//! ```
//!
//! The coordinate update (paper eq. 5-6) is, with `r` the current residual,
//!
//! ```text
//! z_j = (1/N) sum_i w_i x_ij r_i + b_j v_j        v_j = (1/N) sum_i w_i x_ij^2
//! b_j = S(z_j, lambda a) / (v_j + lambda (1-a))   S(z,g) = sign(z)(|z|-g)+
//! ```
//!
//! This is also the inner solver for the logistic case: the IRLS outer loop
//! hands it a working response and per-iteration weights, which is why `v_j` is
//! recomputed rather than assumed to be 1 (it *is* 1 for the unweighted fit,
//! since standardisation uses the same weights).

use crate::enet::matrix::SparseDesign;

/// Convergence threshold on `v_j * (delta beta_j)^2`.
///
/// The measure is squared, so this bounds the coefficient change at roughly
/// `sqrt(THRESH)`: 1e-7 (the value the reference implementation documents as
/// its default) only pins coefficients to ~3e-4, which is far too coarse to
/// compare fits against. 1e-12 gives ~1e-6 per coefficient — tight enough that
/// a disagreement with the reference is the algorithm and not the stopping
/// rule — and costs a handful of extra passes.
pub const THRESH: f64 = 1e-12;
/// Cap on inner cycles, so a pathological column cannot spin forever.
pub const MAX_PASSES: usize = 100_000;

/// Soft-thresholding operator.
#[inline]
pub fn soft_threshold(z: f64, gamma: f64) -> f64 {
    if z > gamma {
        z - gamma
    } else if z < -gamma {
        z + gamma
    } else {
        0.0
    }
}

/// State carried along a lambda path so each fit warm-starts from the last.
pub struct CdState {
    /// Coefficients in *standardised* space.
    pub beta: Vec<f64>,
    /// Residual `y - b0 - X b`, in the (weighted-)centred response.
    pub resid: Vec<f64>,
    /// Running `sum_i w_i r_i`, kept incrementally by the residual update.
    pub wr_sum: f64,
    /// Indices currently allowed to move.
    pub active: Vec<bool>,
    /// Unpenalised intercept, profiled out inside the cycle.
    pub intercept: f64,
    pub passes: usize,
}

impl CdState {
    /// Start from the null fit: all coefficients zero, residual the centred
    /// response.
    pub fn new(x: &SparseDesign, y_centred: &[f64]) -> Self {
        let wr_sum = y_centred
            .iter()
            .zip(x.weights.iter())
            .map(|(a, b)| a * b)
            .sum();
        Self {
            beta: vec![0.0; x.ncols],
            resid: y_centred.to_vec(),
            wr_sum,
            active: vec![false; x.ncols],
            intercept: 0.0,
            passes: 0,
        }
    }
}

/// Solve at one `lambda`, warm-starting from `state`.
///
/// `w` are the observation weights to use for this solve (the design's own
/// weights for a plain Gaussian fit; the IRLS weights when called from the
/// logistic loop) and `w_sum` their total.
///
/// `resid_sd` scales the ridge term — see [`solve_scaled`].
///
/// Returns `true` if the active set converged without hitting `MAX_PASSES`.
pub fn solve(
    x: &SparseDesign,
    state: &mut CdState,
    w: &[f64],
    w_sum: f64,
    lambda: f64,
    alpha: f64,
    v: &[f64],
) -> bool {
    solve_scaled(x, state, w, w_sum, lambda, alpha, v, 1.0)
}

/// Solve at one `lambda` with an explicit response scale for the ridge term.
///
/// The two penalty terms are scaled differently, which is not something the
/// paper's notation makes obvious and which no amount of guessing recovered:
///
/// ```text
/// b_j = S(z_j, lambda * alpha) / (v_j + (lambda / resid_sd) * (1 - alpha))
///                 ^ original scale        ^ divided by sd(y)
/// ```
///
/// Established empirically against the reference on a single-predictor problem
/// where the solution is closed form: with `resid_sd = sd(y)` (1/N denominator)
/// this reproduces the reference to 1e-15 across alpha in {0, 0.1, 0.5, 1} and
/// three lambdas — 12 of 12 combinations. Leaving the ridge term unscaled is
/// wrong by several percent, and scaling *both* terms is wrong in the other
/// direction.
///
/// For the logistic case the working response of the IRLS step plays the role
/// of `y`, so the caller passes its scale instead.
#[allow(clippy::too_many_arguments)]
pub fn solve_scaled(
    x: &SparseDesign,
    state: &mut CdState,
    w: &[f64],
    w_sum: f64,
    lambda: f64,
    alpha: f64,
    v: &[f64],
    resid_sd: f64,
) -> bool {
    let n = x.nrows as f64;
    let l1 = lambda * alpha;
    let l2 = if resid_sd > 0.0 {
        (lambda / resid_sd) * (1.0 - alpha)
    } else {
        lambda * (1.0 - alpha)
    };

    loop {
        // Cycle over the active set until it stops moving.
        loop {
            let delta_max = cycle(x, state, w, n, l1, l2, v, true, w_sum);
            state.passes += 1;
            if state.passes > MAX_PASSES {
                return false;
            }
            if delta_max < THRESH {
                break;
            }
        }

        // One full pass. If nothing new enters the active set the KKT
        // conditions hold everywhere and the solve is done.
        let before: usize = state.active.iter().filter(|&&a| a).count();
        let delta_max = cycle(x, state, w, n, l1, l2, v, false, w_sum);
        state.passes += 1;
        if state.passes > MAX_PASSES {
            return false;
        }
        let after: usize = state.active.iter().filter(|&&a| a).count();
        if after == before && delta_max < THRESH {
            return true;
        }
    }
}

/// One sweep. `active_only` restricts it to coefficients already in the set.
///
/// Returns the largest `v_j * (delta_j)^2` seen, the convergence measure.
#[allow(clippy::too_many_arguments)]
fn cycle(
    x: &SparseDesign,
    state: &mut CdState,
    w: &[f64],
    n: f64,
    l1: f64,
    l2: f64,
    v: &[f64],
    active_only: bool,
    w_sum: f64,
) -> f64 {
    let mut worst = 0.0f64;

    // Profile out the intercept first, which drives `sum_i w_i r_i` to zero.
    //
    // This is what makes the gradient correct when the solve weights differ
    // from the weights the columns were standardised against — the logistic
    // path reweights every IRLS step, so its columns have a nonzero w-mean and
    // `<xs_j, r>_w` would otherwise pick up a `cm_j * sum_i w_i r_i` term. With
    // the weighted residual mean held at zero that term vanishes identically,
    // so the column's w-mean never has to be computed.
    if w_sum > 0.0 {
        let d0 = state.wr_sum / w_sum;
        if d0 != 0.0 {
            for v in state.resid.iter_mut() {
                *v -= d0;
            }
            state.intercept += d0;
            state.wr_sum = 0.0;
        }
    }
    for j in 0..x.ncols {
        if active_only && !state.active[j] {
            continue;
        }
        let vj = v[j];
        if vj <= 0.0 {
            continue; // constant column: standardised to all-zero
        }

        let old = state.beta[j];
        let grad = x.weighted_dot_with(j, &state.resid, w, state.wr_sum) / n;
        let z = grad + old * vj;
        let new = soft_threshold(z, l1) / (vj + l2);

        if new != old {
            let delta = new - old;
            x.axpy_residual_with(j, delta, &mut state.resid, w, &mut state.wr_sum);
            state.beta[j] = new;
            let m = vj * delta * delta;
            if m > worst {
                worst = m;
            }
        }
        state.active[j] = state.beta[j] != 0.0;
    }
    worst
}

/// `v_j = (1/N) sum_i w_i x_ij^2` for the standardised design.
pub fn compute_v(x: &SparseDesign, w: &[f64], w_sum: f64) -> Vec<f64> {
    let n = x.nrows as f64;
    (0..x.ncols)
        .map(|j| x.weighted_sq(j, w, w_sum) / n)
        .collect()
}

/// Un-standardise: recover coefficients and intercept on the original scale.
///
/// ```text
/// y ~ b0s + sum_j bs_j (x_j - m_j)/s_j
///   = [b0s - sum_j bs_j m_j / s_j] + sum_j (bs_j / s_j) x_j
/// ```
pub fn unstandardise(x: &SparseDesign, beta_std: &[f64], y_mean: f64) -> (f64, Vec<f64>) {
    let mut intercept = y_mean;
    let mut out = vec![0.0; beta_std.len()];
    for j in 0..beta_std.len() {
        if beta_std[j] != 0.0 {
            let b = beta_std[j] / x.sds[j];
            out[j] = b;
            intercept -= b * x.means[j];
        }
    }
    (intercept, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_threshold_shrinks_toward_zero() {
        assert_eq!(soft_threshold(3.0, 1.0), 2.0);
        assert_eq!(soft_threshold(-3.0, 1.0), -2.0);
        assert_eq!(soft_threshold(0.5, 1.0), 0.0);
        assert_eq!(soft_threshold(-0.5, 1.0), 0.0);
    }

    /// Build a dense-as-sparse design so the solver can be checked against a
    /// closed form.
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

    fn fit_once(x: &SparseDesign, y: &[f64], lambda: f64, alpha: f64) -> (f64, Vec<f64>) {
        let wsum: f64 = x.weights.iter().sum();
        let ymean: f64 = y
            .iter()
            .zip(x.weights.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>()
            / wsum;
        let yc: Vec<f64> = y.iter().map(|v| v - ymean).collect();
        let w = x.weights.clone();
        let v = compute_v(x, &w, wsum);
        let mut st = CdState::new(x, &yc);
        assert!(solve(x, &mut st, &w, wsum, lambda, alpha, &v));
        unstandardise(x, &st.beta, ymean)
    }

    /// What cyclic coordinate descent actually guarantees.
    ///
    /// The stopping rule bounds `v_j (delta beta_j)^2 < THRESH`, so a
    /// coefficient is pinned to about `sqrt(THRESH)`. Asserting anything
    /// tighter tests the tolerance, not the solver.
    const FIT_TOL: f64 = 1e-5;

    #[test]
    fn lambda_zero_recovers_least_squares_on_an_exact_fit() {
        // y = 3 + 2*x1 - 1*x2 exactly; with no penalty CD must recover it.
        let x1 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x2 = vec![0.0, 1.0, 0.0, 1.0, 2.0, 1.0];
        let y: Vec<f64> = (0..6).map(|i| 3.0 + 2.0 * x1[i] - x2[i]).collect();
        let x = design(&[x1, x2]);
        let (b0, b) = fit_once(&x, &y, 0.0, 1.0);
        assert!((b[0] - 2.0).abs() < FIT_TOL, "b1 = {}", b[0]);
        assert!((b[1] + 1.0).abs() < FIT_TOL, "b2 = {}", b[1]);
        assert!((b0 - 3.0).abs() < FIT_TOL, "b0 = {b0}");
    }

    #[test]
    fn large_lambda_drives_everything_to_zero() {
        let x1 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x2 = vec![0.0, 1.0, 0.0, 1.0, 2.0, 1.0];
        let y: Vec<f64> = (0..6).map(|i| 3.0 + 2.0 * x1[i] - x2[i]).collect();
        let x = design(&[x1, x2]);
        let (b0, b) = fit_once(&x, &y, 1e6, 1.0);
        assert!(b.iter().all(|&v| v == 0.0), "{b:?}");
        // The intercept collapses to the response mean.
        let ymean = y.iter().sum::<f64>() / 6.0;
        assert!((b0 - ymean).abs() < 1e-10);
    }

    #[test]
    fn lasso_selects_the_informative_column() {
        // x1 drives y; x2 is noise-free but unrelated.
        let x1 = vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let x2 = vec![1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        let y: Vec<f64> = x1.iter().map(|v| 5.0 * v).collect();
        let x = design(&[x1, x2]);
        let (_, b) = fit_once(&x, &y, 0.2, 1.0);
        assert!(b[0].abs() > 0.5, "informative column shrunk away: {b:?}");
        assert_eq!(b[1], 0.0, "unrelated column selected: {b:?}");
    }

    #[test]
    fn ridge_keeps_both_of_a_correlated_pair() {
        // Identical columns: lasso picks one, ridge splits between them.
        let c = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y: Vec<f64> = c.iter().map(|v| 2.0 * v).collect();
        let x = design(&[c.clone(), c]);
        let (_, b) = fit_once(&x, &y, 0.1, 0.0);
        assert!(b[0] > 0.0 && b[1] > 0.0, "ridge dropped a column: {b:?}");
        // Identical columns have a symmetric optimum, but cyclic descent
        // updates them one after the other and only approaches the even split
        // asymptotically. Compare the split as a fraction of the total.
        let rel = (b[0] - b[1]).abs() / (b[0] + b[1]);
        assert!(rel < 1e-3, "ridge split unevenly: {b:?} (rel {rel:.2e})");
    }

    #[test]
    fn constant_columns_are_never_selected() {
        let x1 = vec![1.0, 1.0, 1.0, 1.0];
        let x2 = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 2.0, 4.0, 6.0];
        let x = design(&[x1, x2]);
        let (_, b) = fit_once(&x, &y, 0.0, 1.0);
        assert_eq!(b[0], 0.0, "constant column selected: {b:?}");
        assert!((b[1] - 2.0).abs() < FIT_TOL, "{b:?}");
    }
}
