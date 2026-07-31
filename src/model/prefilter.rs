// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! Naive association test used to screen variants before regression.
//!
//! Port of `model.py:pre_filtering`. Binary phenotypes get a 2x2 chi-squared
//! test of independence with no continuity correction; continuous phenotypes
//! get Welch's t-test. Neither adjusts for population structure — the point is
//! to discard hopeless variants cheaply before the expensive fit.

use statrs::distribution::{ChiSquared, ContinuousCDF, StudentsT};

/// Outcome of the pre-filter.
#[derive(Debug, Clone, Copy)]
pub struct PreFilter {
    /// Naive p-value. `NaN` when the test is undefined.
    pub p: f64,
    /// Contingency table too sparse for the chi-squared approximation.
    ///
    /// pyseer routes these to Firth regression instead of plain logistic.
    pub bad_chisq: bool,
}

/// Screen one variant.
///
/// `p` is the phenotype vector and `k` the presence/absence vector, both in
/// sample order and the same length.
pub fn pre_filtering(p: &[f64], k: &[f64], continuous: bool) -> PreFilter {
    if continuous {
        welch_t(p, k)
    } else {
        chi2_2x2(p, k)
    }
}

/// 2x2 chi-squared test of independence, no continuity correction.
///
/// Table layout follows `model.py:56-60` exactly:
/// ```text
///            k == 1   k == 0
///   p == 1     a        b
///   p == 0     c        d
/// ```
///
/// `bad_chisq` fires when any cell is <= 1, or more than one cell is <= 5 —
/// the sparse-table guard pyseer uses to fall back to Firth.
fn chi2_2x2(p: &[f64], k: &[f64]) -> PreFilter {
    let (mut a, mut b, mut c, mut d) = (0usize, 0usize, 0usize, 0usize);
    for (&pi, &ki) in p.iter().zip(k.iter()) {
        match (pi == 1.0, ki == 1.0) {
            (true, true) => a += 1,
            (true, false) => b += 1,
            (false, true) => c += 1,
            (false, false) => d += 1,
        }
    }

    let table = [a, b, c, d];
    let bad_chisq = table.iter().any(|&x| x <= 1) || table.iter().filter(|&&x| x <= 5).count() > 1;

    let n = (a + b + c + d) as f64;
    if n == 0.0 {
        return PreFilter {
            p: f64::NAN,
            bad_chisq,
        };
    }

    // Expected counts under independence: outer(row sums, col sums) / n.
    let (row1, row2) = ((a + b) as f64, (c + d) as f64);
    let (col1, col2) = ((a + c) as f64, (b + d) as f64);
    let exp = [
        row1 * col1 / n,
        row1 * col2 / n,
        row2 * col1 / n,
        row2 * col2 / n,
    ];

    // A zero margin makes the statistic undefined; scipy raises, pyseer lets
    // the resulting non-finite p-value fail the filter.
    if exp.iter().any(|&e| e == 0.0) {
        return PreFilter {
            p: f64::NAN,
            bad_chisq,
        };
    }

    let obs = [a as f64, b as f64, c as f64, d as f64];
    let stat: f64 = obs
        .iter()
        .zip(exp.iter())
        .map(|(&o, &e)| (o - e).powi(2) / e)
        .sum();

    let dist = ChiSquared::new(1.0).expect("dof 1 is valid");
    PreFilter {
        // `sf` rather than `1 - cdf`: see ols.rs — the subtraction loses all
        // precision once the p-value drops below ~1e-12, which is exactly the
        // range that matters for a GWAS hit.
        p: dist.sf(stat),
        bad_chisq,
    }
}

/// Welch's t-test (unequal variances), two-sided.
///
/// `scipy.stats.ttest_ind(..., equal_var=False)`. Sample variance uses the
/// n-1 denominator; both groups need at least two observations.
fn welch_t(p: &[f64], k: &[f64]) -> PreFilter {
    let mut g1: Vec<f64> = Vec::new();
    let mut g0: Vec<f64> = Vec::new();
    for (&pi, &ki) in p.iter().zip(k.iter()) {
        if ki == 1.0 {
            g1.push(pi);
        } else if ki == 0.0 {
            g0.push(pi);
        }
    }

    let stats = |g: &[f64]| -> (f64, f64, f64) {
        let n = g.len() as f64;
        let mean = g.iter().sum::<f64>() / n;
        let var = g.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (n, mean, var)
    };

    if g1.len() < 2 || g0.len() < 2 {
        return PreFilter {
            p: f64::NAN,
            bad_chisq: false,
        };
    }

    let (n1, m1, v1) = stats(&g1);
    let (n0, m0, v0) = stats(&g0);
    let (s1, s0) = (v1 / n1, v0 / n0);
    let denom = (s1 + s0).sqrt();

    // Both groups constant => zero variance => undefined statistic.
    if denom == 0.0 || !denom.is_finite() {
        return PreFilter {
            p: f64::NAN,
            bad_chisq: false,
        };
    }

    let t = (m1 - m0) / denom;
    // Welch-Satterthwaite degrees of freedom.
    let df = (s1 + s0).powi(2) / (s1 * s1 / (n1 - 1.0) + s0 * s0 / (n0 - 1.0));
    if !df.is_finite() || df <= 0.0 {
        return PreFilter {
            p: f64::NAN,
            bad_chisq: false,
        };
    }

    let dist = StudentsT::new(0.0, 1.0, df).expect("df > 0 checked above");
    PreFilter {
        p: 2.0 * dist.sf(t.abs()),
        bad_chisq: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs().max(1e-12)
    }

    #[test]
    fn chi2_matches_scipy_on_a_known_table() {
        // a=20 b=10 c=10 d=20  ->  chi2 = 6.6667, p = 0.0098207
        let mut p = Vec::new();
        let mut k = Vec::new();
        for _ in 0..20 {
            p.push(1.0);
            k.push(1.0);
        }
        for _ in 0..10 {
            p.push(1.0);
            k.push(0.0);
        }
        for _ in 0..10 {
            p.push(0.0);
            k.push(1.0);
        }
        for _ in 0..20 {
            p.push(0.0);
            k.push(0.0);
        }
        let r = pre_filtering(&p, &k, false);
        // scipy.stats.chi2_contingency([[20,10],[10,20]], correction=False)
        assert!(close(r.p, 0.009823274507519235, 1e-12), "p = {}", r.p);
        assert!(!r.bad_chisq);
    }

    #[test]
    fn sparse_tables_are_flagged() {
        // One cell of 1 is enough to trip the guard.
        let p = vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let k = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(pre_filtering(&p, &k, false).bad_chisq);
    }

    #[test]
    fn welch_matches_scipy_on_a_known_sample() {
        // scipy.stats.ttest_ind([1,2,3,4,5],[2,4,6,8,10], equal_var=False)
        //   statistic = -1.8973665961010275, pvalue = 0.10753119493062718
        let p = vec![1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 4.0, 6.0, 8.0, 10.0];
        let k = vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let r = pre_filtering(&p, &k, true);
        assert!(close(r.p, 0.10753119493062718, 1e-12), "p = {}", r.p);
    }

    #[test]
    fn degenerate_inputs_yield_nan_not_panic() {
        assert!(pre_filtering(&[1.0, 0.0], &[1.0, 1.0], true).p.is_nan());
        assert!(pre_filtering(&[], &[], false).p.is_nan());
        // constant phenotype in both groups
        let p = vec![1.0; 10];
        let k = vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(pre_filtering(&p, &k, true).p.is_nan());
    }
}
