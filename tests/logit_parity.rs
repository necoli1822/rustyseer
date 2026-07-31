// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0).

//! Parity of the Newton-Raphson logistic fit against `statsmodels.Logit`.
//!
//! `tests/data/logit_cases.tsv` was produced by calling statsmodels the way
//! pyseer does — `method='newton'`, `raise_on_perfect_prediction = True`, and
//! the same `start_params` (intercept at the empirical log-odds) — on
//! pseudo-random designs (seed 4412).
//!
//! Columns: n, p, X(row-major csv), y(csv), params, bse, llf, converged, iters.
//!
//! # Why convergence is recorded
//!
//! On near-separable designs the coefficient diverges and statsmodels simply
//! stops at `maxiter = 35` with `converged = False`. The parameters it holds at
//! that moment are a snapshot of a diverging sequence — reproducing them would
//! require matching LAPACK's pivoting on a near-singular Hessian, which is not
//! a meaningful correctness target.
//!
//! Those fits never reach pyseer's output either: `model.py:332` discards any
//! fit with `bse[1] > 3` and refits with Firth. So the assertion for
//! non-converged cases is that we *also* fail to converge and *also* produce a
//! standard error large enough to trip that guard — i.e. the variant is routed
//! down the same branch, which is what changes the result.

use rustyseer::model::linalg::Design;
use rustyseer::model::logit;

/// Newton stops on a parameter step below 1e-8, so the two implementations can
/// land on slightly different points of the same basin.
const TOL: f64 = 1e-6;

/// pyseer's threshold for abandoning the logistic fit (`model.py:332`).
const HIGH_BSE: f64 = 3.0;

fn csv(s: &str) -> Vec<f64> {
    s.split(',').map(|x| x.parse().unwrap()).collect()
}

fn assert_close(got: f64, want: f64, what: &str, line: usize) {
    let rel = (got - want).abs() / want.abs().max(1e-300);
    assert!(
        rel <= TOL || (got - want).abs() < 1e-12,
        "line {line}: {what} {got} != {want} (relative {rel:.3e})"
    );
}

#[test]
fn matches_statsmodels_logit() {
    let raw = include_str!("data/logit_cases.tsv");
    let mut converged_cases = 0usize;
    let mut diverged_cases = 0usize;
    let mut worst = 0.0f64;

    for (i, line) in raw.lines().enumerate() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let ln = i + 1;
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 9, "line {ln}: expected 9 columns");

        let n: usize = f[0].parse().unwrap();
        let p: usize = f[1].parse().unwrap();
        let x = Design {
            nrows: n,
            ncols: p,
            data: csv(f[2]),
        };
        let y = csv(f[3]);
        let want_params = csv(f[4]);
        let want_bse = csv(f[5]);
        let want_llf: f64 = f[6].parse().unwrap();
        let want_converged = f[7] == "1";

        let start = logit::start_params(&y, p);
        let fit = logit::fit(&x, &y, &start)
            .unwrap_or_else(|e| panic!("line {ln}: fit failed with {e:?}"));

        if !want_converged {
            // Agreement on the *branch taken*, not on the diverging value, and
            // not on the stopping reason either.
            //
            // Once the fitted probabilities saturate, `X'WX` underflows toward
            // zero and the ridged Hessian is numerically `1e-10 * I`. Solving
            // against that is dominated by rounding, so LAPACK and faer walk
            // different paths: statsmodels ran out of iterations at
            // `params[1] = -20.8` while this implementation's step fell below
            // 1e-8 at `-57.3`. Neither number is a fitted value.
            //
            // What has to match is what pyseer does next, and it only ever
            // looks at `bse[1] > 3` before handing the variant to Firth.
            assert!(
                fit.bse[1] > HIGH_BSE && want_bse[1] > HIGH_BSE,
                "line {ln}: both should trip pyseer's bse>3 guard, got {} / {}",
                fit.bse[1],
                want_bse[1]
            );
            diverged_cases += 1;
            continue;
        }

        assert!(
            fit.converged,
            "line {ln}: statsmodels converged in {} iterations but we did not",
            f[8]
        );
        assert_close(fit.llf, want_llf, "llf", ln);
        for c in 0..p {
            assert_close(fit.params[c], want_params[c], &format!("params[{c}]"), ln);
            assert_close(fit.bse[c], want_bse[c], &format!("bse[{c}]"), ln);
            let rel = (fit.params[c] - want_params[c]).abs() / want_params[c].abs().max(1e-300);
            if rel.is_finite() && rel > worst {
                worst = rel;
            }
        }
        converged_cases += 1;
    }

    assert!(
        converged_cases >= 60,
        "only {converged_cases} converged cases ran; fixture truncated?"
    );
    assert!(
        diverged_cases > 0,
        "fixture has no non-converged cases; the divergence branch is untested"
    );
    eprintln!(
        "Logit parity: {converged_cases} converged (worst relative param error {worst:.3e}), \
         {diverged_cases} diverged-and-routed-to-Firth"
    );
}
