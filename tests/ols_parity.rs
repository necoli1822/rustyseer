// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0).

//! Parity of the OLS fit against `statsmodels.OLS`.
//!
//! `tests/data/ols_cases.tsv` was produced by fitting statsmodels — the exact
//! object pyseer calls — on pseudo-random designs (seed 7301) shaped like the
//! real ones: an intercept, a binary variant column, then continuous
//! covariates.
//!
//! Columns: n, p, X(row-major csv), y(csv), params, bse, pvalues, df_resid, llf.

use rustyseer::model::linalg::Design;
use rustyseer::model::ols;

/// statsmodels goes through LAPACK while this goes through faer, so the last
/// couple of bits differ; 1e-9 relative is still eight orders tighter than the
/// upstream regression harness accepts.
const TOL: f64 = 1e-9;

fn csv(s: &str) -> Vec<f64> {
    s.split(',').map(|x| x.parse().unwrap()).collect()
}

fn assert_close(got: f64, want: f64, what: &str, line: usize) {
    if want.is_nan() {
        assert!(got.is_nan(), "line {line}: {what} expected NaN, got {got}");
        return;
    }
    let rel = (got - want).abs() / want.abs().max(1e-300);
    assert!(
        rel <= TOL || (got - want).abs() < 1e-300,
        "line {line}: {what} {got} != {want} (relative {rel:.3e})"
    );
}

#[test]
fn matches_statsmodels_ols() {
    let raw = include_str!("data/ols_cases.tsv");
    let mut checked = 0usize;

    for (i, line) in raw.lines().enumerate() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let ln = i + 1;
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 9, "line {ln}: expected 9 columns");

        let n: usize = f[0].parse().unwrap();
        let p: usize = f[1].parse().unwrap();
        let xdata = csv(f[2]);
        let y = csv(f[3]);
        let want_params = csv(f[4]);
        let want_bse = csv(f[5]);
        let want_pvalues = csv(f[6]);
        let want_df: f64 = f[7].parse().unwrap();
        let want_llf: f64 = f[8].parse().unwrap();

        assert_eq!(xdata.len(), n * p);
        assert_eq!(y.len(), n);

        let x = Design {
            nrows: n,
            ncols: p,
            data: xdata,
        };
        let fit = ols::fit(&x, &y).unwrap_or_else(|| panic!("line {ln}: fit returned None"));

        assert_close(fit.df_resid, want_df, "df_resid", ln);
        assert_close(fit.llf, want_llf, "llf", ln);
        for c in 0..p {
            assert_close(fit.params[c], want_params[c], &format!("params[{c}]"), ln);
            assert_close(fit.bse[c], want_bse[c], &format!("bse[{c}]"), ln);
            assert_close(fit.pvalues[c], want_pvalues[c], &format!("pvalues[{c}]"), ln);
        }
        checked += 1;
    }

    assert!(checked >= 50, "only {checked} cases ran; fixture truncated?");
    eprintln!("OLS parity: {checked} cases");
}
