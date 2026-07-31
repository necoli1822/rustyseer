// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0).

//! Gaussian elastic-net parity against glmnet.
//!
//! `tests/data/enet_gaussian_cases.tsv` records glmnet's *output* on sparse
//! binary designs (seed 5150) at an explicit lambda sequence. glmnet's source
//! is GPL-2 and was not consulted; rustyseer's solver is written from the
//! published algorithm, so the target is statistical equivalence rather than
//! bit parity.
//!
//! Columns: n, p, alpha, X, y, lambdas, then "intercept;betas" per lambda.

use rustyseer::enet::matrix::SparseDesign;
use rustyseer::enet::path::fit_path_gaussian;

/// Agreement limit once the reference is actually converged.
///
/// The fixture uses `thresh=1e-14`; at glmnet's default of `1e-7` the reference
/// itself is only pinned to ~3e-4, which would cap any comparison there.
/// 1e-6 is where this fixture stops passing.
const COEF_TOL: f64 = 1e-6;

fn csv(s: &str) -> Vec<f64> {
    s.split(',').map(|x| x.parse().unwrap()).collect()
}

fn to_sparse(x: &[f64], n: usize, p: usize) -> SparseDesign {
    let mut indptr = vec![0usize];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for j in 0..p {
        for i in 0..n {
            let v = x[i * p + j];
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
fn matches_glmnet_gaussian_paths() {
    let raw = include_str!("data/enet_gaussian_cases.tsv");
    let mut checked = 0usize;
    let mut support_mismatch = 0usize;
    let mut worst_coef = 0.0f64;

    for (li, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let ln = li + 1;
        let f: Vec<&str> = line.split('\t').collect();
        let n: usize = f[0].parse().unwrap();
        let p: usize = f[1].parse().unwrap();
        let alpha: f64 = f[2].parse().unwrap();
        let xdata = csv(f[3]);
        let y = csv(f[4]);
        let lambdas = csv(f[5]);
        assert_eq!(f.len(), 6 + lambdas.len(), "line {ln}: field count");

        let x = to_sparse(&xdata, n, p);
        let got = fit_path_gaussian(&x, &y, alpha, Some(&lambdas));
        assert_eq!(got.len(), lambdas.len());

        for (k, fit) in got.iter().enumerate() {
            let (icept_s, betas_s) = f[6 + k].split_once(';').unwrap();
            let want_icept: f64 = icept_s.parse().unwrap();
            let want_beta = csv(betas_s);
            assert_eq!(want_beta.len(), p);

            for j in 0..p {
                let d = (fit.beta[j] - want_beta[j]).abs();
                if d > worst_coef {
                    worst_coef = d;
                }
                assert!(
                    d < COEF_TOL,
                    "line {ln} lambda[{k}]={:.4} beta[{j}]: {} != {} (diff {d:.3e})",
                    lambdas[k],
                    fit.beta[j],
                    want_beta[j]
                );
            }
            let di = (fit.intercept - want_icept).abs();
            assert!(
                di < COEF_TOL * 10.0,
                "line {ln} lambda[{k}]: intercept {} != {want_icept} (diff {di:.3e})",
                fit.intercept
            );

            // The support is what pyseer actually consumes: it keeps variants
            // with a nonzero coefficient and discards the rest.
            let ours: Vec<bool> = fit.beta.iter().map(|b| *b != 0.0).collect();
            let theirs: Vec<bool> = want_beta.iter().map(|b| *b != 0.0).collect();
            if ours != theirs {
                support_mismatch += 1;
            }
        }
        checked += 1;
    }

    assert!(checked >= 20, "only {checked} cases ran");
    eprintln!(
        "enet Gaussian parity: {checked} cases, worst |dbeta| {worst_coef:.3e}, \
         support mismatches {support_mismatch}"
    );
    assert_eq!(support_mismatch, 0, "selected-variant sets disagree");
}
