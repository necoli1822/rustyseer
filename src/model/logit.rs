// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust on faer
// instead of statsmodels.

//! Logistic regression by Newton-Raphson, matching `statsmodels.Logit`.
//!
//! The loop below reproduces `statsmodels/base/optimizer.py:_fit_newton`
//! literally, because three of its details change the answer and none of them
//! are what a textbook implementation would do:
//!
//! * the Hessian gets a **ridge of 1e-10 on the diagonal** every iteration
//!   (statsmodels' own comment: "regularize Hessian, not clear what ridge
//!   factor should be"),
//! * convergence is on the **parameter step** `any(|new - old| > 1e-8)`, not on
//!   the gradient or the likelihood,
//! * `oldparams` starts at infinity, so the loop always runs at least once.
//!
//! `maxiter` is 35, the default for `DiscreteModel.fit`.
//!
//! Definitions are taken from `statsmodels/discrete/discrete_model.py`:
//! ```text
//! cdf(X)      = 1 / (1 + exp(-X))
//! loglike(b)  = sum(log(cdf(q * X b)))   with q = 2y - 1
//! score(b)    = (y - cdf(X b))' X
//! hessian(b)  = -(L (1 - L) X)' X        with L = cdf(X b)
//! ```

use crate::model::linalg::{spd_inverse, xb, xtv, xtwx, Design};
use faer::linalg::solvers::SolveCore;
use faer::Mat;

const TOL: f64 = 1e-8;
const RIDGE: f64 = 1e-10;
const MAXITER: usize = 35;

#[derive(Debug, Clone)]
pub struct LogitFit {
    pub params: Vec<f64>,
    pub bse: Vec<f64>,
    /// Log-likelihood at the fitted parameters.
    pub llf: f64,
    pub iterations: usize,
    /// False when the parameter step never fell below `TOL` within `MAXITER`.
    pub converged: bool,
}

/// Why a fit could not be produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitError {
    /// Hessian could not be factorised (statsmodels: `LinAlgError`).
    Singular,
    /// Design or response contained non-finite values
    /// (statsmodels: `MissingDataError`).
    NonFinite,
    /// Fitted values reproduce the response exactly
    /// (statsmodels: `PerfectSeparationError`, which pyseer opts into by
    /// setting `raise_on_perfect_prediction = True`).
    PerfectSeparation,
    Invalid,
}

#[inline]
fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `np.allclose(fitted - endog, 0)` with numpy's defaults.
///
/// numpy compares `|a - b| <= atol + rtol * |b|`; here `b` is the constant 0,
/// so the test collapses to `|fitted - y| <= atol`.
fn is_perfect_prediction(x: &Design, y: &[f64], params: &[f64]) -> bool {
    const ATOL: f64 = 1e-8;
    let lin = xb(x, params);
    lin.iter()
        .zip(y.iter())
        .all(|(&l, &yi)| (logistic(l) - yi).abs() <= ATOL)
}

/// Log-likelihood, in the `log(cdf(q * linpred))` form statsmodels uses.
///
/// Writing it this way instead of `y log p + (1-y) log(1-p)` keeps the
/// saturated tail from underflowing to `-inf` a few digits early.
pub fn loglike(x: &Design, y: &[f64], params: &[f64]) -> f64 {
    let lin = xb(x, params);
    let mut acc = 0.0;
    for i in 0..y.len() {
        let q = 2.0 * y[i] - 1.0;
        acc += logistic(q * lin[i]).ln();
    }
    acc
}

/// Starting vector pyseer builds: intercept at the empirical log-odds, all
/// other coefficients zero (`model.py:106-107`, `323-324`).
pub fn start_params(y: &[f64], ncols: usize) -> Vec<f64> {
    let mut v = vec![0.0; ncols];
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    v[0] = (mean / (1.0 - mean)).ln();
    v
}

/// Fit `y ~ X` by Newton-Raphson.
pub fn fit(x: &Design, y: &[f64], start: &[f64]) -> Result<LogitFit, LogitError> {
    if x.nrows != y.len() || x.ncols == 0 || x.nrows == 0 || start.len() != x.ncols {
        return Err(LogitError::Invalid);
    }
    if x.has_nonfinite() || y.iter().any(|v| !v.is_finite()) {
        return Err(LogitError::NonFinite);
    }

    let p = x.ncols;
    let mut params = start.to_vec();
    // statsmodels seeds `oldparams` with infinity so the first step always runs.
    let mut old = vec![f64::INFINITY; p];
    let mut iterations = 0usize;
    let mut converged = false;

    while iterations < MAXITER {
        if !params
            .iter()
            .zip(old.iter())
            .any(|(&n, &o)| (n - o).abs() > TOL)
        {
            converged = true;
            break;
        }

        let lin = xb(x, &params);
        let probs: Vec<f64> = lin.iter().map(|&v| logistic(v)).collect();

        let w: Vec<f64> = probs.iter().map(|&pr| pr * (1.0 - pr)).collect();

        // The step is `b + (X'WX)^-1 X'(y - p)`, but the *conditioning* depends
        // on how it is assembled, and this follows statsmodels exactly.
        //
        // `LikelihoodModel.fit` hands `_fit_newton` the objective it minimises,
        // `-loglike/nobs`, so the matrix that gets the ridge is
        // `hess = -hessian/nobs = (X'WX)/n` — positive definite — and the ridge
        // *raises* its diagonal:
        //
        // ```python
        // hess  = lambda params: -self.hessian(params) / nobs
        // score = lambda params: -self.score(params) / nobs
        // H = np.asarray(hess(newparams))
        // H[np.diag_indices(H.shape[0])] += ridge_factor      # 1e-10
        // newparams = oldparams - np.linalg.solve(H, score(oldparams))
        // ```
        //
        // Adding the ridge to the negative Hessian instead subtracts it from
        // `X'WX`, which pushes a nearly singular information matrix further
        // towards singular rather than away. That only shows up where the fit
        // is separating and `w` is collapsing — a singleton lineage cluster,
        // say — and there it lets Newton run away until `X'WX` is exactly
        // singular and the fit is abandoned, where the reference reports a
        // large-but-finite standard error.
        let nobs = x.nrows as f64;
        let mut h = xtwx(x, &w);
        for i in 0..p {
            for j in 0..p {
                h[(i, j)] /= nobs;
            }
            h[(i, i)] += RIDGE;
        }

        let resid: Vec<f64> = y.iter().zip(probs.iter()).map(|(&yi, &pi)| yi - pi).collect();
        let score = xtv(x, &resid);

        // np.linalg.solve => LU with partial pivoting.
        let lu = h.partial_piv_lu();
        let mut rhs = Mat::from_fn(p, 1, |i, _| score[i] / nobs);
        lu.solve_in_place_with_conj(faer::Conj::No, rhs.as_mut());

        old = params.clone();
        for i in 0..p {
            params[i] = old[i] + rhs[(i, 0)];
        }
        if params.iter().any(|v| !v.is_finite()) {
            return Err(LogitError::Singular);
        }
        iterations += 1;

        // statsmodels registers `_check_perfect_pred` as the Newton callback,
        // so the test runs on the *updated* parameters once per iteration.
        // The criterion is `np.allclose(fitted - endog, 0)`, i.e. every fitted
        // value within numpy's default tolerance of the observed response —
        // not "probabilities saturated to exactly 0 or 1", which almost never
        // happens in f64 and would let separable fits through.
        if is_perfect_prediction(x, y, &params) {
            return Err(LogitError::PerfectSeparation);
        }
    }

    // Standard errors come from the *unridged* Hessian at the final estimate:
    // cov_params = -inv(hessian) = inv(X' W X).
    let lin = xb(x, &params);
    let probs: Vec<f64> = lin.iter().map(|&v| logistic(v)).collect();
    let w: Vec<f64> = probs.iter().map(|&pr| pr * (1.0 - pr)).collect();
    let info = xtwx(x, &w);
    let cov = spd_inverse(&info).ok_or(LogitError::Singular)?;
    let bse: Vec<f64> = (0..p).map(|i| cov[(i, i)].sqrt()).collect();

    Ok(LogitFit {
        llf: loglike(x, y, &params),
        params,
        bse,
        iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_params_uses_empirical_log_odds() {
        let y = vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let s = start_params(&y, 3);
        assert!((s[0] - (0.2f64 / 0.8).ln()).abs() < 1e-12);
        assert_eq!(s[1], 0.0);
        assert_eq!(s[2], 0.0);
    }

    #[test]
    fn perfectly_separable_data_is_rejected() {
        // x perfectly predicts y -> probabilities saturate
        let n = 40;
        let mut x = Design::zeros(n, 2);
        let mut y = vec![0.0; n];
        for i in 0..n {
            x.set(i, 0, 1.0);
            let hi = i >= n / 2;
            x.set(i, 1, if hi { 50.0 } else { -50.0 });
            y[i] = if hi { 1.0 } else { 0.0 };
        }
        let s = start_params(&y, 2);
        assert_eq!(fit(&x, &y, &s).unwrap_err(), LogitError::PerfectSeparation);
    }

    #[test]
    fn non_finite_input_is_rejected() {
        let mut x = Design::zeros(4, 2);
        for i in 0..4 {
            x.set(i, 0, 1.0);
        }
        x.set(2, 1, f64::NAN);
        let y = vec![0.0, 1.0, 0.0, 1.0];
        assert_eq!(fit(&x, &y, &[0.0, 0.0]).unwrap_err(), LogitError::NonFinite);
    }
}
