// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0); mixed-model machinery follows FaST-LMM
// (Copyright 2014 Microsoft Corporation, Apache-2.0). Notice of changes:
// reimplemented in Rust; only the single-kernel, full-rank, Gaussian path is
// provided (no second kernel, no Student-t, no Bayesian h2).

//! Restricted likelihood in the rotated basis, and the `h2` search.
//!
//! Port of `lmm_cov.py:nLLcore` / `nLLeval` / `findH2`, restricted to what
//! pyseer calls. With `UW`/`UUW` unused and the decomposition full rank, the
//! reference's general form collapses to:
//!
//! ```text
//! Sd    = h2 * S * scale + (1 - h2) * scale
//! yKy   = sum_i (U'y)_i^2 / Sd_i
//! logdetK = sum_i log(Sd_i)
//! xKx   = sum_i (U'x)_i^2 / Sd_i          (per variant)
//! xKy   = sum_i (U'x)_i (U'y)_i / Sd_i    (per variant)
//! beta  = xKy / (xKx + penalty)
//! r2    = yKy - xKy * beta
//! sigma2 = r2 / N                          N = n - D
//! nLL   = 0.5 * (logdetK + N * (log(2 pi sigma2) + 1))
//! var(beta) = r2 / (N - 1) / xKx
//! ```

use crate::model::linalg::Design;
use crate::lmm::spectral::Spectral;

/// Everything `nLLcore` returns that pyseer reads.
#[derive(Debug, Clone)]
pub struct LmmResult {
    pub nll: f64,
    pub sigma2: f64,
    /// Per-variant effect size.
    pub beta: Vec<f64>,
    /// Per-variant variance of the effect.
    pub variance_beta: Vec<f64>,
    /// Per-variant share of the phenotypic variance.
    pub fraction_variance_explained_beta: Vec<f64>,
}

/// Null model quantities, computed once.
#[derive(Debug, Clone)]
pub struct NullFit {
    pub h2: f64,
    pub nll: f64,
    pub sigma2: f64,
}

/// Evaluate at a given `h2`, optionally against a block of variants.
///
/// `uy` is the rotated phenotype; `usnps` holds one rotated variant per entry.
pub fn nll_eval(
    sp: &Spectral,
    uy: &[f64],
    h2: f64,
    scale: f64,
    penalty: f64,
    usnps: &[Vec<f64>],
) -> LmmResult {
    // Outside this range the covariance stops being positive definite. The
    // reference returns a huge value rather than an error so the 1-D search can
    // walk into it and be pushed back out.
    if !(0.0..0.99999).contains(&h2) {
        return LmmResult {
            nll: 3e20,
            sigma2: f64::NAN,
            beta: vec![f64::NAN; usnps.len()],
            variance_beta: vec![f64::NAN; usnps.len()],
            fraction_variance_explained_beta: vec![f64::NAN; usnps.len()],
        };
    }

    let k = sp.rank();
    // `N = Y.shape[0] - linreg.D` (`lmm_cov.py:718`), which equals the retained
    // rank whenever `U` came from a decomposition against these covariates. It
    // does not when `U` was restored from a cache built without them, and there
    // the counts genuinely differ: the sums run over the `k` cached directions
    // while the variance divides by `N`.
    let nf = (sp.n - sp.d) as f64;
    let denom = (1.0 - h2) * scale;

    let mut sd = Vec::with_capacity(k);
    let mut logdet = 0.0;
    for i in 0..k {
        let v = h2 * sp.s[i] * scale + denom;
        logdet += v.ln();
        sd.push(v);
    }

    let yky: f64 = (0..k).map(|i| uy[i] * uy[i] / sd[i]).sum();

    if usnps.is_empty() {
        let sigma2 = yky / nf;
        return LmmResult {
            nll: 0.5 * (logdet + nf * ((2.0 * std::f64::consts::PI * sigma2).ln() + 1.0)),
            sigma2,
            beta: Vec::new(),
            variance_beta: Vec::new(),
            fraction_variance_explained_beta: Vec::new(),
        };
    }

    let m = usnps.len();
    let mut beta = vec![0.0; m];
    let mut variance_beta = vec![0.0; m];
    let mut frac = vec![0.0; m];
    let mut r2s = vec![0.0; m];

    for (j, ux) in usnps.iter().enumerate() {
        let mut xkx = 0.0;
        let mut xky = 0.0;
        for i in 0..k {
            let inv = 1.0 / sd[i];
            xkx += ux[i] * ux[i] * inv;
            xky += ux[i] * uy[i] * inv;
        }
        let b = xky / (xkx + penalty);
        let explained = xky * b;
        let r2 = yky - explained;
        beta[j] = b;
        r2s[j] = r2;
        // The reference divides by N - 1 here, not N — the degree of freedom
        // lost to the variant. sigma2 below still uses N.
        variance_beta[j] = if penalty > 0.0 {
            r2 / (nf - 1.0) * (xkx / ((xkx + penalty) * (xkx + penalty)))
        } else {
            r2 / (nf - 1.0) / xkx
        };
        frac[j] = explained / yky;
    }

    // With variants present the reference reports sigma2 per variant; pyseer
    // only reads the scalar likelihood from the null fit, so the first entry
    // is representative and cheap to expose.
    let sigma2 = r2s[0] / nf;
    let nll = 0.5 * (logdet + nf * ((2.0 * std::f64::consts::PI * sigma2).ln() + 1.0));

    LmmResult {
        nll,
        sigma2,
        beta,
        variance_beta,
        fraction_variance_explained_beta: frac,
    }
}

/// Find the `h2` minimising the negative log-likelihood under the null.
///
/// The reference searches `[0, 0.99999]` with a coarse grid followed by a Brent
/// refinement of the best bracket (`minimize1D`). The grid matters: the
/// likelihood in `h2` is not always unimodal, and starting Brent from a single
/// interval can settle on the wrong side.
pub fn find_h2(sp: &Spectral, uy: &[f64], n_grid: usize) -> NullFit {
    const MIN_H2: f64 = 0.0;
    const MAX_H2: f64 = 0.99999;

    let f = |h2: f64| nll_eval(sp, uy, h2, 1.0, 0.0, &[]).nll;

    // Coarse grid.
    let n_grid = n_grid.max(3);
    let mut best_i = 0usize;
    let mut best = f64::INFINITY;
    let mut grid = Vec::with_capacity(n_grid);
    for i in 0..n_grid {
        let h2 = MIN_H2 + (MAX_H2 - MIN_H2) * (i as f64) / ((n_grid - 1) as f64);
        let v = f(h2);
        grid.push((h2, v));
        if v < best {
            best = v;
            best_i = i;
        }
    }

    // Brent on the bracket around the grid minimum.
    let lo = grid[best_i.saturating_sub(1)].0;
    let hi = grid[(best_i + 1).min(n_grid - 1)].0;
    let (h2, nll) = brent(&f, lo, hi, 1e-9, 200);

    let res = nll_eval(sp, uy, h2, 1.0, 0.0, &[]);
    NullFit {
        h2,
        nll,
        sigma2: res.sigma2,
    }
}

/// Negative log-likelihood of the *alternative* model for one variant.
///
/// [`nll_eval`] reports `nll` for the first variant in the block only, which is
/// all pyseer reads. `--exact-h2` needs it per variant, because it re-optimises
/// `h2` against this surface instead of reusing the null's.
/// Written out rather than routed through [`nll_eval`] because the Brent search
/// calls it tens of times per variant and the block form would allocate a
/// `Vec` on every one.
fn alt_nll(sp: &Spectral, uy: &[f64], h2: f64, usnp: &[f64]) -> f64 {
    if !(0.0..0.99999).contains(&h2) {
        return 3e20;
    }
    let k = sp.rank();
    let nf = (sp.n - sp.d) as f64;
    let denom = 1.0 - h2;

    let mut logdet = 0.0;
    let mut yky = 0.0;
    let mut xkx = 0.0;
    let mut xky = 0.0;
    for i in 0..k {
        let sd = h2 * sp.s[i] + denom;
        logdet += sd.ln();
        let inv = 1.0 / sd;
        yky += uy[i] * uy[i] * inv;
        xkx += usnp[i] * usnp[i] * inv;
        xky += usnp[i] * uy[i] * inv;
    }
    if !(xkx > 0.0) {
        return 3e20;
    }
    let r2 = yky - xky * (xky / xkx);
    let sigma2 = r2 / nf;
    if !(sigma2 > 0.0) {
        return 3e20;
    }
    0.5 * (logdet + nf * ((2.0 * std::f64::consts::PI * sigma2).ln() + 1.0))
}

/// Re-estimate `h2` with the variant in the fixed effects (`--exact-h2`).
///
/// FaST-LMM's speed comes from estimating `h2` once under the null and reusing
/// it for every variant, which turns each test into O(n). That is exact only if
/// the variant explains none of the variance the random effect is modelling; a
/// large-effect variant violates it, and the reused `h2` is then biased upward,
/// which inflates the residual variance and shrinks the test statistic.
///
/// Re-optimising per variant removes the approximation at the cost of a 1-D
/// search per test. The search is seeded from the null `h2` and bracketed
/// around it, since the alternative surface is a small perturbation of the
/// null's — a full grid per variant would dominate the runtime for no gain.
pub fn find_h2_for_variant(sp: &Spectral, uy: &[f64], usnp: &[f64], null_h2: f64) -> f64 {
    const MIN_H2: f64 = 0.0;
    const MAX_H2: f64 = 0.99999;
    // Wide enough to cross the null estimate comfortably, and clamped so a null
    // at either extreme still gets a real interval.
    const WINDOW: f64 = 0.25;

    let f = |h2: f64| alt_nll(sp, uy, h2, usnp);
    let lo = (null_h2 - WINDOW).max(MIN_H2);
    let hi = (null_h2 + WINDOW).min(MAX_H2);
    let (h2, nll) = brent(&f, lo, hi, 1e-7, 100);

    // The bracket is a guess. If the minimum sits on an edge the true optimum
    // may be outside it, so fall back to the full range rather than report a
    // boundary as an estimate.
    let on_edge = (h2 - lo).abs() < 1e-6 || (hi - h2).abs() < 1e-6;
    if on_edge && (lo > MIN_H2 || hi < MAX_H2) {
        let (wide, wide_nll) = brent(&f, MIN_H2, MAX_H2, 1e-7, 200);
        if wide_nll < nll {
            return wide;
        }
    }
    h2
}

/// Golden-section / parabolic-interpolation minimiser on `[a, b]`.
fn brent<F: Fn(f64) -> f64>(f: &F, a: f64, b: f64, tol: f64, max_iter: usize) -> (f64, f64) {
    const GOLD: f64 = 0.381_966_011_250_105_2; // (3 - sqrt(5)) / 2
    let (mut a, mut b) = if a <= b { (a, b) } else { (b, a) };
    let mut x = a + GOLD * (b - a);
    let (mut w, mut v) = (x, x);
    let mut fx = f(x);
    let (mut fw, mut fv) = (fx, fx);
    let mut d = 0.0f64;
    let mut e = 0.0f64;

    for _ in 0..max_iter {
        let m = 0.5 * (a + b);
        let tol1 = tol * x.abs() + 1e-12;
        if (x - m).abs() <= 2.0 * tol1 - 0.5 * (b - a) {
            break;
        }
        let mut use_golden = true;
        if e.abs() > tol1 {
            // Try a parabolic step through (x, w, v).
            let r = (x - w) * (fx - fv);
            let q = (x - v) * (fx - fw);
            let p = (x - v) * q - (x - w) * r;
            let q2 = 2.0 * (q - r);
            let p = if q2 > 0.0 { -p } else { p };
            let q2 = q2.abs();
            let e_prev = e;
            e = d;
            if p.abs() < (0.5 * q2 * e_prev).abs() && p > q2 * (a - x) && p < q2 * (b - x) {
                d = p / q2;
                let u = x + d;
                if (u - a) < 2.0 * tol1 || (b - u) < 2.0 * tol1 {
                    d = if x < m { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x < m { b - x } else { a - x };
            d = GOLD * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else {
            x + tol1 * d.signum()
        };
        let fu = f(u);
        if fu <= fx {
            if u < x {
                b = x;
            } else {
                a = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    (x, fx)
}

/// Rotate a block of variants for [`nll_eval`].
pub fn rotate_variants(sp: &Spectral, block: &Design) -> Vec<Vec<f64>> {
    sp.rotate_block(block)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lmm::spectral::decompose;

    fn intercept(n: usize) -> Design {
        let mut x = Design::zeros(n, 1);
        for i in 0..n {
            x.set(i, 0, 1.0);
        }
        x
    }

    fn identity_kinship(n: usize) -> Vec<f64> {
        let mut k = vec![0.0; n * n];
        for i in 0..n {
            k[i * n + i] = 1.0;
        }
        k
    }

    #[test]
    fn h2_outside_the_valid_range_is_rejected() {
        let n = 8;
        let sp = decompose(&identity_kinship(n), n, &intercept(n)).unwrap();
        let uy = vec![0.5; sp.rank()];
        assert_eq!(nll_eval(&sp, &uy, -0.1, 1.0, 0.0, &[]).nll, 3e20);
        assert_eq!(nll_eval(&sp, &uy, 1.0, 1.0, 0.0, &[]).nll, 3e20);
        assert!(nll_eval(&sp, &uy, 0.5, 1.0, 0.0, &[]).nll.is_finite());
    }

    /// With `K = I` the covariance is `h2 * I + (1 - h2) * I = I` for every
    /// `h2`, so the likelihood is flat and the fit is unidentifiable — a useful
    /// invariant to pin.
    #[test]
    fn identity_kinship_makes_the_likelihood_flat_in_h2() {
        let n = 12;
        let sp = decompose(&identity_kinship(n), n, &intercept(n)).unwrap();
        let uy: Vec<f64> = (0..sp.rank()).map(|i| (i as f64) * 0.3 - 1.0).collect();
        let a = nll_eval(&sp, &uy, 0.1, 1.0, 0.0, &[]).nll;
        let b = nll_eval(&sp, &uy, 0.8, 1.0, 0.0, &[]).nll;
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }

    #[test]
    fn brent_finds_a_known_minimum() {
        let f = |x: f64| (x - 0.37) * (x - 0.37) + 1.0;
        let (x, fx) = brent(&f, 0.0, 1.0, 1e-12, 200);
        assert!((x - 0.37).abs() < 1e-6, "{x}");
        assert!((fx - 1.0).abs() < 1e-9, "{fx}");
    }

    #[test]
    fn beta_recovers_a_planted_effect() {
        // Build a kinship with structure, plant an effect, and check the
        // rotated-basis estimator returns it.
        let n = 40;
        let mut k = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                k[i * n + j] = if i == j {
                    1.0
                } else if i / 10 == j / 10 {
                    0.5
                } else {
                    0.05
                };
            }
        }
        let sp = decompose(&k, n, &intercept(n)).unwrap();

        let x: Vec<f64> = (0..n).map(|i| (i % 3 == 0) as u8 as f64).collect();
        let y: Vec<f64> = x.iter().map(|v| 2.0 * v).collect();

        let uy = sp.rotate(&y);
        let ux = sp.rotate(&x);
        let r = nll_eval(&sp, &uy, 0.5, 1.0, 0.0, &[ux]);
        assert!((r.beta[0] - 2.0).abs() < 1e-6, "beta = {}", r.beta[0]);
        // A perfect fit leaves nothing unexplained.
        assert!(
            r.fraction_variance_explained_beta[0] > 0.999,
            "{}",
            r.fraction_variance_explained_beta[0]
        );
    }

    #[test]
    fn penalty_shrinks_the_effect() {
        let n = 30;
        let sp = decompose(&identity_kinship(n), n, &intercept(n)).unwrap();
        let x: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
        let y: Vec<f64> = x.iter().map(|v| 3.0 * v).collect();
        let uy = sp.rotate(&y);
        let ux = sp.rotate(&x);
        let free = nll_eval(&sp, &uy, 0.5, 1.0, 0.0, &[ux.clone()]).beta[0];
        let pen = nll_eval(&sp, &uy, 0.5, 1.0, 10.0, &[ux]).beta[0];
        assert!(pen.abs() < free.abs(), "{pen} vs {free}");
    }
}
