// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0).

//! Parity of Firth penalised logistic regression against pyseer.
//!
//! `tests/data/firth_cases.tsv` was produced by calling pyseer's own
//! `pyseer.model.fit_firth` (seed 88123) on rare-variant designs — allele
//! frequencies of 2-25% — because that is what actually reaches the Firth
//! branch in a real run.
//!
//! Columns: n, p, X(row-major csv), y(csv), params, bse, fitll.

use rustyseer::model::firth;
use rustyseer::model::linalg::Design;
use rustyseer::model::logit::start_params;

/// Firth stops when the parameter change drops below 1e-4, so agreement is
/// bounded by that criterion rather than by machine precision. 1e-6 relative is
/// two orders inside the stopping rule.
const TOL: f64 = 1e-6;

fn csv(s: &str) -> Vec<f64> {
    s.split(',').map(|x| x.parse().unwrap()).collect()
}

fn assert_close(got: f64, want: f64, what: &str, line: usize) {
    let rel = (got - want).abs() / want.abs().max(1e-300);
    assert!(
        rel <= TOL || (got - want).abs() < 1e-9,
        "line {line}: {what} {got} != {want} (relative {rel:.3e})"
    );
}

#[test]
fn matches_pyseer_fit_firth() {
    let raw = include_str!("data/firth_cases.tsv");
    let mut checked = 0usize;
    let mut worst = 0.0f64;

    for (i, line) in raw.lines().enumerate() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let ln = i + 1;
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 7, "line {ln}: expected 7 columns");

        let n: usize = f[0].parse().unwrap();
        let p: usize = f[1].parse().unwrap();
        let x = Design {
            nrows: n,
            ncols: p,
            data: csv(f[2]),
        };
        let y = csv(f[3]);
        let want_params = csv(f[4]);
        let want_bse: f64 = f[5].parse().unwrap();
        let want_fitll: f64 = f[6].parse().unwrap();

        let start = start_params(&y, p);
        let fit = firth::fit(&x, &y, &start)
            .unwrap_or_else(|| panic!("line {ln}: pyseer converged but we returned None"));

        assert_close(fit.fitll, want_fitll, "fitll", ln);
        assert_close(
            fit.bse.unwrap_or(f64::NAN),
            want_bse,
            "bse",
            ln,
        );
        for c in 0..p {
            assert_close(fit.params[c], want_params[c], &format!("params[{c}]"), ln);
            let rel = (fit.params[c] - want_params[c]).abs() / want_params[c].abs().max(1e-300);
            if rel.is_finite() && rel > worst {
                worst = rel;
            }
        }
        checked += 1;
    }

    assert!(checked >= 60, "only {checked} cases ran; fixture truncated?");
    eprintln!("Firth parity: {checked} cases, worst relative param error {worst:.3e}");
}
