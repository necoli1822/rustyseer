// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: this module has no counterpart
// upstream; it is an optional test rustyseer adds.

//! Saddlepoint approximation for the binary score test (`--spa`).
//!
//! # What it is for
//!
//! With a binary phenotype the score statistic `S = sum g_i (y_i - mu_i)` is
//! compared against a normal distribution. That approximation is a central
//! limit argument, and it is worst exactly where GWAS reads its answers: the
//! far tail, when cases are rare, and for a variant carried by few samples.
//! The reported p-value is then too small and the whole scan looks inflated.
//!
//! The saddlepoint approximation does not appeal to the limit. `S` is a sum of
//! independent Bernoulli terms, so its cumulant generating function is known in
//! closed form, and Lugannani and Rice (1980) give a tail probability from that
//! CGF directly. It is the same correction SAIGE applies (Zhou et al. 2018,
//! Nat Genet 50:1335); this is an independent implementation from the published
//! formulae, not a port.
//!
//! # Relationship to what pyseer already does
//!
//! pyseer's answer to the same problem is Firth's penalised likelihood, entered
//! when the Wald standard error exceeds 3 or the 2x2 table is too sparse. Firth
//! shrinks the estimate; the saddlepoint leaves the estimate alone and fixes
//! the *reference distribution*. They are not exclusive, and `--spa` adds a
//! column rather than replacing one, so a run can be compared against itself.
//!
//! # The formulae
//!
//! For `T = sum g_i y_i` with `y_i ~ Bernoulli(mu_i)` independent:
//!
//! ```text
//! K(t)   = sum log(1 - mu_i + mu_i exp(g_i t))
//! K'(t)  = sum g_i mu_i e^{g_i t} / (1 - mu_i + mu_i e^{g_i t})
//! K''(t) = sum g_i^2 mu_i (1 - mu_i) e^{g_i t} / (1 - mu_i + mu_i e^{g_i t})^2
//! ```
//!
//! Solve `K'(zeta) = q` for the observed `q`, then
//!
//! ```text
//! w = sign(zeta) sqrt(2 (zeta q - K(zeta)))
//! v = zeta sqrt(K''(zeta))
//! P(T > q) = 1 - Phi(w) + phi(w) (1/v - 1/w)
//! ```
//!
//! Both tails are taken, reflecting `q` about the mean, and summed.

use crate::model::linalg::{spd_inverse, Design};
use statrs::distribution::{Continuous, ContinuousCDF, Normal};

/// Below this the saddlepoint is too close to the mean for Lugannani-Rice:
/// `1/v - 1/w` is the difference of two poles that cancel only in the limit,
/// and in floating point the cancellation is what is left. The normal
/// approximation is accurate there anyway — it is the tail it cannot do.
const ZETA_FLOOR: f64 = 1e-4;

/// Score-test result for one variant.
#[derive(Debug, Clone, Copy)]
pub struct SpaResult {
    /// Two-sided p-value from the saddlepoint approximation.
    pub pvalue: f64,
    /// Two-sided p-value from the normal approximation, for comparison.
    pub normal_pvalue: f64,
    /// `S / sqrt(Var(S))`.
    pub z: f64,
    /// False when the root-finding failed and `pvalue` fell back to normal.
    pub converged: bool,
}

/// Fitted null model a saddlepoint test needs.
///
/// Only the fitted probabilities and the null design enter, so this is built
/// once per run and shared by every variant.
pub struct SpaNull {
    /// Fitted probabilities under `y ~ 1 + m + c`.
    pub mu: Vec<f64>,
    /// Phenotype.
    y: Vec<f64>,
    /// Null design `[1, m..., c...]`.
    x: Design,
    /// `(X' W X)^-1`, `W = diag(mu (1 - mu))`.
    xwx_inv: faer::Mat<f64>,
}

impl SpaNull {
    /// Build from the null design and its fitted probabilities.
    ///
    /// Returns `None` if the weighted design cannot be inverted, which means
    /// the null itself is degenerate and no score test is defined.
    pub fn new(x: Design, y: Vec<f64>, mu: Vec<f64>) -> Option<Self> {
        if x.nrows != y.len() || y.len() != mu.len() {
            return None;
        }
        let w: Vec<f64> = mu.iter().map(|p| p * (1.0 - p)).collect();
        let xwx = crate::model::linalg::xtwx(&x, &w);
        let xwx_inv = spd_inverse(&xwx)?;
        Some(Self {
            mu,
            y,
            x,
            xwx_inv,
        })
    }

    /// Genotype with the null covariates projected out under the fitted weights.
    ///
    /// `g~ = g - X (X'WX)^-1 X'W g`. The score is unchanged by this — `X'(y-mu)`
    /// is zero at the null maximum — but the *variance* and the CGF both need
    /// the part of `g` the covariates cannot explain, or a variant that merely
    /// tracks population structure would be credited with its whole signal.
    fn residualise(&self, g: &[f64]) -> Vec<f64> {
        let n = self.x.nrows;
        let p = self.x.ncols;
        // b = X' W g
        let b: Vec<f64> = (0..p)
            .map(|c| {
                (0..n)
                    .map(|i| self.x.get(i, c) * self.mu[i] * (1.0 - self.mu[i]) * g[i])
                    .sum()
            })
            .collect();
        // a = (X'WX)^-1 b
        let a: Vec<f64> = (0..p)
            .map(|r| (0..p).map(|c| self.xwx_inv[(r, c)] * b[c]).sum())
            .collect();
        (0..n)
            .map(|i| g[i] - (0..p).map(|c| self.x.get(i, c) * a[c]).sum::<f64>())
            .collect()
    }

    /// Saddlepoint p-value for one variant.
    ///
    /// Missing calls are dropped from the test rather than imputed: the CGF is
    /// a product over observed Bernoulli trials and a `NaN` has no place in it.
    pub fn test(&self, g: &[f64]) -> SpaResult {
        let n = self.y.len();
        let gr = self.residualise(g);

        let mut score = 0.0;
        let mut var = 0.0;
        for i in 0..n {
            if !gr[i].is_finite() || !self.y[i].is_finite() {
                continue;
            }
            score += gr[i] * (self.y[i] - self.mu[i]);
            var += gr[i] * gr[i] * self.mu[i] * (1.0 - self.mu[i]);
        }

        let normal = Normal::new(0.0, 1.0).expect("standard normal is valid");
        if !(var > 0.0) || !score.is_finite() {
            return SpaResult {
                pvalue: 1.0,
                normal_pvalue: 1.0,
                z: 0.0,
                converged: false,
            };
        }
        let z = score / var.sqrt();
        let normal_pvalue = 2.0 * normal.sf(z.abs());

        // `q` is the raw sum; the saddlepoint works on `T = sum g~_i y_i`,
        // whose mean is `sum g~_i mu_i`.
        let mean: f64 = (0..n)
            .filter(|&i| gr[i].is_finite())
            .map(|i| gr[i] * self.mu[i])
            .sum();
        let q = score + mean;

        let cgf = Cgf {
            g: &gr,
            mu: &self.mu,
        };
        // Two-sided: the observed point and its reflection about the mean, each
        // taken on its own *outward* side. Taking both as upper tails would add
        // a tail to its own complement and always land near 1.
        let hi = q.max(2.0 * mean - q);
        let lo = q.min(2.0 * mean - q);
        let upper = tail(&cgf, hi, mean, Side::Upper);
        let lower = tail(&cgf, lo, mean, Side::Lower);
        match (upper, lower) {
            (Some(a), Some(b)) => {
                let p = (a + b).clamp(f64::MIN_POSITIVE, 1.0);
                SpaResult {
                    pvalue: p,
                    normal_pvalue,
                    z,
                    converged: true,
                }
            }
            _ => SpaResult {
                pvalue: normal_pvalue,
                normal_pvalue,
                z,
                converged: false,
            },
        }
    }
}

/// Cumulant generating function of `sum g_i y_i`, `y_i ~ Bernoulli(mu_i)`.
struct Cgf<'a> {
    g: &'a [f64],
    mu: &'a [f64],
}

impl Cgf<'_> {
    /// `K(t)`, `K'(t)`, `K''(t)` in one pass.
    ///
    /// `log(1 - mu + mu e^{gt})` is evaluated as `log(1 - mu + mu e^{u})` with
    /// the exponent shifted by `max(0, u)` so that a large positive `g_i t` does
    /// not overflow before the logarithm can bring it back down.
    fn eval(&self, t: f64) -> (f64, f64, f64) {
        let mut k = 0.0;
        let mut k1 = 0.0;
        let mut k2 = 0.0;
        for (&gi, &mi) in self.g.iter().zip(self.mu.iter()) {
            if !gi.is_finite() || gi == 0.0 {
                continue;
            }
            let u = gi * t;
            let shift = u.max(0.0);
            // denom = (1 - mu) e^{-shift} + mu e^{u - shift}
            let a = (1.0 - mi) * (-shift).exp();
            let b = mi * (u - shift).exp();
            let denom = a + b;
            if !(denom > 0.0) {
                return (f64::NAN, f64::NAN, f64::NAN);
            }
            k += shift + denom.ln();
            // ratio = mu e^{u} / (1 - mu + mu e^{u}), computed on the shifted scale
            let ratio = b / denom;
            k1 += gi * ratio;
            k2 += gi * gi * ratio * (1.0 - ratio);
        }
        (k, k1, k2)
    }
}

/// Which side of `q` the tail is taken on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Upper,
    Lower,
}

/// One-sided tail by Lugannani-Rice, or `None` if the saddlepoint cannot be
/// located.
///
/// Both sides come from the same expression:
///
/// ```text
/// P(T > q) = 1 - Phi(w) + phi(w) (1/v - 1/w)
/// P(T < q) =     Phi(w) - phi(w) (1/v - 1/w)
/// ```
///
/// They are complements, but the one written for the side `q` actually lies on
/// is a sum of small terms, while its complement is `1` minus something near
/// `1`. Only the former survives in the far tail, which is the whole reason for
/// being here.
fn tail(cgf: &Cgf, q: f64, mean: f64, side: Side) -> Option<f64> {
    let normal = Normal::new(0.0, 1.0).expect("standard normal is valid");
    let zeta = solve_saddle(cgf, q)?;
    if zeta.abs() < ZETA_FLOOR {
        // `q` is essentially the mean, where the correction terms cancel to
        // nothing useful and the normal approximation is at its best anyway.
        let (_, _, k2) = cgf.eval(0.0);
        if !(k2 > 0.0) {
            return None;
        }
        let z = (q - mean) / k2.sqrt();
        return Some(match side {
            Side::Upper => normal.sf(z),
            Side::Lower => normal.cdf(z),
        });
    }
    let (k, _, k2) = cgf.eval(zeta);
    if !k.is_finite() || !(k2 > 0.0) {
        return None;
    }
    let inner = 2.0 * (zeta * q - k);
    if inner < 0.0 {
        return None;
    }
    let w = inner.sqrt() * zeta.signum();
    let v = zeta * k2.sqrt();
    if w == 0.0 || v == 0.0 {
        return None;
    }
    let correction = normal.pdf(w) * (1.0 / v - 1.0 / w);
    let p = match side {
        Side::Upper => normal.sf(w) + correction,
        Side::Lower => normal.cdf(w) - correction,
    };
    p.is_finite().then(|| p.clamp(0.0, 1.0))
}

/// Solve `K'(zeta) = q`.
///
/// `K'` is strictly increasing wherever any `g_i` is nonzero, so the root is
/// unique and bisection on a bracket found by doubling is enough. Newton alone
/// is not: `K'` saturates at `sum_{g_i>0} g_i` and a step from the flat region
/// overshoots to infinity.
fn solve_saddle(cgf: &Cgf, q: f64) -> Option<f64> {
    let f = |t: f64| cgf.eval(t).1 - q;

    let f0 = f(0.0);
    if !f0.is_finite() {
        return None;
    }
    if f0 == 0.0 {
        return Some(0.0);
    }

    // Bracket by doubling in the direction that reduces |f|.
    let dir = if f0 < 0.0 { 1.0 } else { -1.0 };
    let mut hi = dir * 1e-3;
    let mut fhi = f(hi);
    for _ in 0..200 {
        if !fhi.is_finite() {
            return None;
        }
        if f0 * fhi < 0.0 {
            break;
        }
        hi *= 2.0;
        if hi.abs() > 1e6 {
            // `q` lies outside the support of `T`; no saddlepoint exists.
            return None;
        }
        fhi = f(hi);
    }
    if f0 * fhi > 0.0 {
        return None;
    }

    let (mut lo, mut hi) = if hi < 0.0 { (hi, 0.0) } else { (0.0, hi) };
    let (mut flo, _) = (f(lo), f(hi));
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if !fm.is_finite() {
            return None;
        }
        if fm == 0.0 || (hi - lo).abs() < 1e-12 * (1.0 + mid.abs()) {
            return Some(mid);
        }
        if flo * fm < 0.0 {
            hi = mid;
        } else {
            lo = mid;
            flo = fm;
        }
    }
    Some(0.5 * (lo + hi))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Null design with just an intercept, and a phenotype with the given
    /// number of cases spread evenly.
    fn setup(n: usize, ncase: usize) -> SpaNull {
        let mut x = Design::zeros(n, 1);
        for i in 0..n {
            x.set(i, 0, 1.0);
        }
        let mut y = vec![0.0; n];
        for i in 0..ncase {
            y[i * (n / ncase.max(1))] = 1.0;
        }
        let p = y.iter().sum::<f64>() / n as f64;
        SpaNull::new(x, y, vec![p; n]).unwrap()
    }

    #[test]
    fn cgf_derivatives_match_finite_differences() {
        let g = vec![1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        let mu = vec![0.3, 0.3, 0.3, 0.3, 0.3, 0.3];
        let cgf = Cgf { g: &g, mu: &mu };
        let h = 1e-6;
        for &t in &[-0.7, -0.1, 0.0, 0.25, 1.3] {
            let (_, k1, k2) = cgf.eval(t);
            let num1 = (cgf.eval(t + h).0 - cgf.eval(t - h).0) / (2.0 * h);
            let num2 = (cgf.eval(t + h).1 - cgf.eval(t - h).1) / (2.0 * h);
            assert!((k1 - num1).abs() < 1e-5, "K' at {t}: {k1} vs {num1}");
            assert!((k2 - num2).abs() < 1e-4, "K'' at {t}: {k2} vs {num2}");
        }
    }

    #[test]
    fn cgf_is_stable_for_large_exponents() {
        // g_i t of a few hundred would overflow `exp` if evaluated directly.
        let g = vec![50.0, 50.0, 50.0];
        let mu = vec![0.5, 0.5, 0.5];
        let cgf = Cgf { g: &g, mu: &mu };
        let (k, k1, k2) = cgf.eval(10.0);
        assert!(k.is_finite() && k1.is_finite() && k2.is_finite(), "{k} {k1} {k2}");
        // Every term saturates: K' -> sum g_i, K'' -> 0.
        assert!((k1 - 150.0).abs() < 1e-6, "{k1}");
        assert!(k2.abs() < 1e-6, "{k2}");
    }

    #[test]
    fn saddle_root_satisfies_the_equation() {
        let g = vec![1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0];
        let mu = vec![0.2; 8];
        let cgf = Cgf { g: &g, mu: &mu };
        for &q in &[0.5, 1.0, 2.0, 3.0] {
            let z = solve_saddle(&cgf, q).expect("root exists inside the support");
            let (_, k1, _) = cgf.eval(z);
            assert!((k1 - q).abs() < 1e-8, "q={q}: K'({z})={k1}");
        }
    }

    #[test]
    fn outside_the_support_has_no_saddlepoint() {
        let g = vec![1.0, 1.0, 1.0];
        let mu = vec![0.5; 3];
        let cgf = Cgf { g: &g, mu: &mu };
        // T can only reach 3; 3 is the boundary and 4 is unreachable.
        assert!(solve_saddle(&cgf, 4.0).is_none());
    }

    /// The decisive check: Lugannani-Rice against the exact distribution.
    ///
    /// For a small enough `n` the law of `T = sum g_i y_i` can be enumerated
    /// over all `2^n` outcomes, so the approximation has something true to be
    /// measured against rather than another approximation. This is what pins
    /// the two-sided assembly, the tail direction, and the saddlepoint solve at
    /// once; a version that took both tails on the same side is off by orders
    /// of magnitude here.
    #[test]
    fn lugannani_rice_matches_exact_enumeration() {
        let g = vec![1.3, -0.7, 2.1, 0.4, -1.1, 0.9, 1.7, -0.3, 0.6, 1.2, -0.8, 0.5, 1.9, -1.4];
        let mu = vec![
            0.12, 0.30, 0.07, 0.45, 0.22, 0.09, 0.38, 0.15, 0.27, 0.05, 0.33, 0.19, 0.11, 0.41,
        ];
        let n = g.len();
        let cgf = Cgf { g: &g, mu: &mu };
        let mean: f64 = g.iter().zip(&mu).map(|(a, b)| a * b).sum();

        // Exact law of T by enumeration.
        let mut outcomes: Vec<(f64, f64)> = Vec::with_capacity(1 << n);
        for mask in 0u32..(1u32 << n) {
            let mut t = 0.0;
            let mut prob = 1.0;
            for i in 0..n {
                if mask >> i & 1 == 1 {
                    t += g[i];
                    prob *= mu[i];
                } else {
                    prob *= 1.0 - mu[i];
                }
            }
            outcomes.push((t, prob));
        }

        let exact_upper = |q: f64| -> f64 {
            outcomes.iter().filter(|(t, _)| *t > q).map(|(_, p)| p).sum()
        };
        let exact_lower = |q: f64| -> f64 {
            outcomes.iter().filter(|(t, _)| *t < q).map(|(_, p)| p).sum()
        };

        // Sweep from near the mean out into both tails. `T` is a finite sum, so
        // it has a bounded support and the sweep stops before leaving it —
        // outside, there is no saddlepoint to find and nothing to compare.
        let sd = cgf.eval(0.0).2.sqrt();
        let support_lo: f64 = g.iter().filter(|v| **v < 0.0).sum();
        let support_hi: f64 = g.iter().filter(|v| **v > 0.0).sum();
        for step in 1..=6 {
            let offset = step as f64 * 0.7 * sd;
            for (q, side, want) in [
                (mean + offset, Side::Upper, exact_upper(mean + offset)),
                (mean - offset, Side::Lower, exact_lower(mean - offset)),
            ] {
                if q <= support_lo || q >= support_hi {
                    assert!(
                        tail(&cgf, q, mean, side).is_none(),
                        "q={q:.3} is outside [{support_lo:.3}, {support_hi:.3}]"
                    );
                    continue;
                }
                let got = tail(&cgf, q, mean, side).expect("saddlepoint exists inside support");
                let z = (q - mean) / sd;
                let normal = Normal::new(0.0, 1.0).unwrap();
                let approx_normal = match side {
                    Side::Upper => normal.sf(z),
                    Side::Lower => normal.cdf(z),
                };

                // Lugannani-Rice is asymptotic, and `n = 14` is not asymptotic;
                // a quarter is what it is worth here. The number that matters
                // is the comparison below.
                let ratio = got / want;
                assert!(
                    ratio > 0.75 && ratio < 1.25,
                    "q={q:.3} want={want:.6e} got={got:.6e} ratio={ratio:.4}"
                );

                // The claim `--spa` rests on. Within about 2 sd of the mean
                // the normal approximation is already excellent and sometimes
                // the better of the two — that region is not what the flag is
                // for. Past 2 sd the saddlepoint wins and the gap widens fast:
                // at 2.8 sd below the mean the normal answer is out by a factor
                // of 15 while the saddlepoint is within 20%.
                if z.abs() >= 2.0 {
                    let err_saddle = (got / want).max(want / got);
                    let err_normal = (approx_normal / want).max(want / approx_normal);
                    assert!(
                        err_saddle < err_normal,
                        "z={z:.2} exact={want:.4e} saddle={got:.4e} normal={approx_normal:.4e}"
                    );
                }
            }
        }
    }

    /// Near the mean, where the normal approximation is sound, the two agree.
    #[test]
    fn agrees_with_the_normal_approximation_near_the_centre() {
        let n = 2000;
        // Phenotype and genotype are both scattered by a multiplicative hash.
        // Laying them out as `i % a` and `i % b` instead would make them
        // arithmetically aligned, and a "random" variant would come out at
        // twenty-odd standard deviations.
        let scatter = |i: usize, salt: usize| (i.wrapping_mul(2654435761) ^ salt.wrapping_mul(40503)) >> 8;
        let mut x = Design::zeros(n, 1);
        for i in 0..n {
            x.set(i, 0, 1.0);
        }
        let y: Vec<f64> = (0..n).map(|i| (scatter(i, 1) % 2 == 0) as u8 as f64).collect();
        let rate = y.iter().sum::<f64>() / n as f64;
        let null = SpaNull::new(x, y, vec![rate; n]).unwrap();

        for salt in 2..8 {
            let g: Vec<f64> = (0..n).map(|i| (scatter(i, salt) % 3 == 0) as u8 as f64).collect();
            let r = null.test(&g);
            assert!(r.converged, "{r:?}");
            assert!(r.z.abs() < 4.0, "only meaningful near the centre: {r:?}");
            let ratio = r.pvalue / r.normal_pvalue;
            assert!(ratio > 0.9 && ratio < 1.15, "salt={salt}: {r:?} ratio={ratio}");
        }
    }

    #[test]
    fn a_variant_carried_by_nobody_is_not_significant() {
        let n = 100;
        let null = setup(n, 50);
        let r = null.test(&vec![0.0; n]);
        assert_eq!(r.pvalue, 1.0);
        assert!(!r.converged);
    }

    /// A genotype that the null covariates already explain has no residual
    /// signal left, so the test must not credit it.
    #[test]
    fn a_variant_collinear_with_a_covariate_carries_no_score() {
        let n = 200;
        let mut x = Design::zeros(n, 2);
        let mut g = vec![0.0; n];
        for i in 0..n {
            x.set(i, 0, 1.0);
            let half = (i >= n / 2) as u8 as f64;
            x.set(i, 1, half);
            g[i] = half;
        }
        let y: Vec<f64> = (0..n).map(|i| ((i % 4) == 0) as u8 as f64).collect();
        let mu = vec![0.25; n];
        let null = SpaNull::new(x, y, mu).unwrap();
        let r = null.test(&g);
        assert!(r.z.abs() < 1e-6, "{r:?}");
    }
}
