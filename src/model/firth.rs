// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust on faer;
// the hat-matrix diagonal is computed without materialising the n x n matrix.

//! Firth penalised logistic regression.
//!
//! Port of `model.py:fit_firth` / `firth_likelihood`. pyseer routes a variant
//! here whenever the plain logistic fit is untrustworthy — a sparse contingency
//! table (`bad_chisq`), a standard error above 3, perfect separation, or a
//! singular matrix — which is the common case for rare variants.
//!
//! The penalised likelihood is
//! ```text
//! l*(b) = loglike(b) + 0.5 * log(det(X' W X))
//! ```
//! and the update uses the penalised score
//! ```text
//! U = X' (y - p + diag(H) * (0.5 - p)),   H = W^(1/2) X (X'WX)^+ X' W^(1/2)
//! ```
//!
//! # Deviations from a literal transcription
//!
//! * pyseer builds the full `n x n` hat matrix `H` and then reads only
//!   `np.diagonal(H)`. For n = 5,000 that allocates 200 MB per iteration to use
//!   5,000 numbers. `H_ii = w_i * x_i' V x_i` gives the same values in O(n p^2)
//!   with no large allocation, and is what is computed here.
//! * `log(det(...))` is evaluated from a Cholesky factor rather than as
//!   `log(det(...))` on an LU determinant, which avoids overflow for wide
//!   designs. The value is the same.
//!
//! Everything that affects the *result* is kept: the step-halving rule, the
//! lagged convergence test, and the standard-error formula (see `bse` below).

use crate::model::linalg::{pinv, spd_logdet, xb, xtv, xtwx, Design};
use crate::model::logit::loglike;

const STEP_LIMIT: usize = 1000;
const CONVERGENCE_LIMIT: f64 = 0.0001;

#[derive(Debug, Clone)]
pub struct FirthFit {
    pub params: Vec<f64>,
    /// Standard error of the variant coefficient (`params[1]`), or `None` when
    /// the design has a single column. See the note on `bse` below.
    pub bse: Option<f64>,
    /// Penalised log-likelihood at the fitted parameters.
    pub fitll: f64,
    pub iterations: usize,
}

#[inline]
fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `firth_likelihood` from `model.py:397` — the *negated* penalised
/// log-likelihood, so smaller is better and step halving compares with `>`.
fn firth_neg_likelihood(x: &Design, y: &[f64], beta: &[f64]) -> f64 {
    let lin = xb(x, beta);
    let w: Vec<f64> = lin
        .iter()
        .map(|&v| {
            let p = logistic(v);
            p * (1.0 - p)
        })
        .collect();
    let info = xtwx(x, &w);
    match spd_logdet(&info) {
        // A singular information matrix means det = 0, so numpy's
        // `log(det(...))` yields -inf and the negated likelihood is +inf: the
        // step is rejected and halving continues.
        None => f64::INFINITY,
        Some(logdet) => -(loglike(x, y, beta) + 0.5 * logdet),
    }
}

/// Diagonal of the hat matrix `W^(1/2) X V X' W^(1/2)`, where `V = (X'WX)^+`.
///
/// `H_ii = w_i * x_i' V x_i`. Computing it this way avoids the `n x n`
/// intermediate that a literal transcription of pyseer would allocate.
fn hat_diagonal(x: &Design, w: &[f64], v: &faer::Mat<f64>) -> Vec<f64> {
    let p = x.ncols;
    let mut out = vec![0.0; x.nrows];
    let mut tmp = vec![0.0; p];
    for i in 0..x.nrows {
        // tmp = V x_i
        for a in 0..p {
            let mut acc = 0.0;
            for b in 0..p {
                acc += v[(a, b)] * x.get(i, b);
            }
            tmp[a] = acc;
        }
        let quad: f64 = (0..p).map(|a| x.get(i, a) * tmp[a]).sum();
        out[i] = w[i] * quad;
    }
    out
}

/// Fit by Firth's penalised likelihood.
///
/// Returns `None` when the fit did not converge within `STEP_LIMIT`, or step
/// halving ran away — pyseer records `firth-fail` and drops the variant.
pub fn fit(x: &Design, y: &[f64], start: &[f64]) -> Option<FirthFit> {
    if x.nrows != y.len() || x.ncols == 0 || x.nrows == 0 || start.len() != x.ncols {
        return None;
    }
    if x.has_nonfinite() || y.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let p = x.ncols;
    // pyseer keeps the whole trajectory because its convergence test looks two
    // steps back; only the last three are ever read.
    let mut betas: Vec<Vec<f64>> = vec![start.to_vec()];
    let mut last_i = 0usize;
    let mut converged = false;

    for i in 0..STEP_LIMIT {
        last_i = i;
        let cur = betas[i].clone();

        let lin = xb(x, &cur);
        let probs: Vec<f64> = lin.iter().map(|&v| logistic(v)).collect();
        let w: Vec<f64> = probs.iter().map(|&pr| pr * (1.0 - pr)).collect();

        let info = xtwx(x, &w);
        // pyseer uses `np.linalg.pinv(-hessian)`, i.e. the pseudo-inverse of
        // X'WX — not a plain inverse. With saturated weights this matrix is
        // routinely singular, and pinv is what keeps the step defined.
        let (v, _rank) = pinv(&info)?;

        let hdiag = hat_diagonal(x, &w, &v);

        // U = X' (y - p + diag(H) (0.5 - p))
        let adj: Vec<f64> = (0..x.nrows)
            .map(|j| y[j] - probs[j] + hdiag[j] * (0.5 - probs[j]))
            .collect();
        let u = xtv(x, &adj);

        // new_beta = beta + V U
        let mut new_beta: Vec<f64> = (0..p)
            .map(|a| cur[a] + (0..p).map(|b| v[(a, b)] * u[b]).sum::<f64>())
            .collect();
        if new_beta.iter().any(|q| !q.is_finite()) {
            return None;
        }

        // Step halving until the penalised likelihood stops getting worse.
        let base = firth_neg_likelihood(x, y, &cur);
        let mut j = 0usize;
        while firth_neg_likelihood(x, y, &new_beta) > base {
            for a in 0..p {
                new_beta[a] = cur[a] + 0.5 * (new_beta[a] - cur[a]);
            }
            j += 1;
            if j > STEP_LIMIT {
                return None;
            }
        }

        betas.push(new_beta);

        // pyseer's test is `norm(beta[i] - beta[i-1]) < limit`, evaluated
        // *before* the step just appended — it lags one iteration behind. That
        // means one extra step is always taken after the change goes small;
        // reproduced deliberately, since it changes the returned estimate.
        if i > 0 {
            let d = norm_diff(&betas[i], &betas[i - 1]);
            if d < CONVERGENCE_LIMIT {
                converged = true;
                break;
            }
        }
    }

    // Same lagged pair decides success or `firth-fail`.
    if !converged {
        if last_i == 0 {
            return None;
        }
        if norm_diff(&betas[last_i], &betas[last_i - 1]) >= CONVERGENCE_LIMIT {
            return None;
        }
    }

    let final_beta = betas.last()?.clone();
    let fitll = -firth_neg_likelihood(x, y, &final_beta);

    // NOTE (faithful reproduction of a suspected upstream defect):
    // pyseer computes `bse = sqrt(-hessian[1,1])`, i.e. the square root of the
    // (1,1) entry of the Fisher *information* X'WX. A standard error is the
    // square root of the corresponding entry of its *inverse*, so this grows
    // when information grows — the opposite of the intended direction.
    //
    // It is reproduced rather than corrected because pyseer feeds this value
    // straight to the `bse > 3` branch and to the output column, so changing it
    // would move both the reported standard errors and which variants get
    // filtered. Revisit behind an opt-in flag once the benchmarks are in place.
    let bse = if p > 1 {
        let lin = xb(x, &final_beta);
        let w: Vec<f64> = lin
            .iter()
            .map(|&v| {
                let pr = logistic(v);
                pr * (1.0 - pr)
            })
            .collect();
        let info = xtwx(x, &w);
        Some(info[(1, 1)].sqrt())
    } else {
        None
    };

    Some(FirthFit {
        params: final_beta,
        bse,
        fitll,
        iterations: last_i + 1,
    })
}

fn norm_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::logit::start_params;

    #[test]
    fn hat_diagonal_matches_explicit_matrix_product() {
        // Cross-check the O(n p^2) shortcut against the literal n x n form.
        let n = 12;
        let p = 3;
        let mut x = Design::zeros(n, p);
        for i in 0..n {
            x.set(i, 0, 1.0);
            x.set(i, 1, (i % 3) as f64);
            x.set(i, 2, (i as f64) * 0.25 - 1.0);
        }
        let w: Vec<f64> = (0..n).map(|i| 0.1 + 0.05 * (i % 5) as f64).collect();
        let info = xtwx(&x, &w);
        let (v, _) = pinv(&info).unwrap();

        let fast = hat_diagonal(&x, &w, &v);
        for i in 0..n {
            // H_ii = sqrt(w_i) x_i' V x_i sqrt(w_i)
            let mut acc = 0.0;
            for a in 0..p {
                for b in 0..p {
                    acc += w[i].sqrt() * x.get(i, a) * v[(a, b)] * x.get(i, b) * w[i].sqrt();
                }
            }
            assert!((fast[i] - acc).abs() < 1e-12, "row {i}: {} vs {acc}", fast[i]);
        }
    }

    #[test]
    fn fits_separable_data_that_defeats_plain_logistic() {
        // The case that makes maximum likelihood diverge; Firth exists for it.
        let n = 40;
        let mut x = Design::zeros(n, 2);
        let mut y = vec![0.0; n];
        for i in 0..n {
            x.set(i, 0, 1.0);
            let hi = i >= n / 2;
            x.set(i, 1, if hi { 1.0 } else { 0.0 });
            y[i] = if hi { 1.0 } else { 0.0 };
        }
        let s = start_params(&y, 2);
        let fit = fit(&x, &y, &s).expect("Firth should handle separation");
        assert!(fit.params.iter().all(|v| v.is_finite()));
        // Penalisation keeps the coefficient finite where MLE would diverge.
        assert!(fit.params[1].abs() < 100.0, "{}", fit.params[1]);
    }

    #[test]
    fn rejects_non_finite_input() {
        let mut x = Design::zeros(4, 2);
        for i in 0..4 {
            x.set(i, 0, 1.0);
        }
        x.set(1, 1, f64::INFINITY);
        let y = vec![0.0, 1.0, 0.0, 1.0];
        assert!(fit(&x, &y, &[0.0, 0.0]).is_none());
    }
}
