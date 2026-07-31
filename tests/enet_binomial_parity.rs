// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0).

//! Logistic elastic-net parity against glmnet.
//!
//! `tests/data/enet_binomial_cases.tsv` records glmnet's *output* on sparse
//! binary designs (seed 9042). glmnet's source is GPL-2 and was not consulted.
//!
//! Binary phenotypes are pyseer's default, so this is the path that matters in
//! practice.

use rustyseer::enet::binomial::fit_path;
use rustyseer::enet::matrix::SparseDesign;

/// Agreement limit once the reference is actually converged.
///
/// The fixture is generated with `thresh=1e-14` rather than glmnet's default
/// `1e-7`. That matters: at the default the reference stops short, by 1.5e-4 on
/// a coefficient of 1.9 and growing as lambda shrinks (small lambda needs more
/// IRLS steps, and it stops before taking them). Tightening it moves the
/// reference onto this implementation's answer — 1.5e-4 down to 4e-8 — which is
/// what establishes that the remaining gap is convergence on both sides, not a
/// missing term in the penalty scaling.
///
/// 5e-6 is where this fixture stops passing.
const COEF_TOL: f64 = 5e-6;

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
fn matches_glmnet_binomial_paths() {
    let raw = include_str!("data/enet_binomial_cases.tsv");
    let mut checked = 0usize;
    let mut fits = 0usize;
    let mut support_mismatch = 0usize;
    let mut worst = 0.0f64;

    for (li, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let ln = li + 1;
        let f: Vec<&str> = line.split('\t').collect();
        let n: usize = f[0].parse().unwrap();
        let p: usize = f[1].parse().unwrap();
        let alpha: f64 = f[2].parse().unwrap();
        let x = to_sparse(&csv(f[3]), n, p);
        let y = csv(f[4]);
        let lambdas = csv(f[5]);

        let got = fit_path(&x, &y, alpha, &lambdas);
        assert_eq!(got.len(), lambdas.len());

        for (k, fit) in got.iter().enumerate() {
            let (_, betas_s) = f[6 + k].split_once(';').unwrap();
            let want_beta = csv(betas_s);
            for j in 0..p {
                let d = (fit.beta[j] - want_beta[j]).abs();
                if d > worst {
                    worst = d;
                }
                assert!(
                    d < COEF_TOL,
                    "line {ln} lambda[{k}]={:.4} beta[{j}]: {} != {} (diff {d:.3e})",
                    lambdas[k],
                    fit.beta[j],
                    want_beta[j]
                );
            }
            let ours: Vec<bool> = fit.beta.iter().map(|b| *b != 0.0).collect();
            let theirs: Vec<bool> = want_beta.iter().map(|b| *b != 0.0).collect();
            if ours != theirs {
                support_mismatch += 1;
            }
            fits += 1;
        }
        checked += 1;
    }

    assert!(checked >= 20, "only {checked} cases ran");
    eprintln!(
        "enet binomial parity: {checked} cases / {fits} fits, worst |dbeta| {worst:.3e}, \
         support mismatches {support_mismatch}"
    );
    assert_eq!(support_mismatch, 0, "selected-variant sets disagree");
}
