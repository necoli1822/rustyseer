// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0).

//! Parity of `pre_filtering` against upstream pyseer.
//!
//! `tests/data/prefilter_cases.tsv` was produced by calling pyseer's own
//! `pyseer.model.pre_filtering` on pseudo-random inputs (seed 20260728) and
//! recording its output — the reference is the real implementation, not a
//! transcription of its documentation.
//!
//! Columns: kind, n, phenotypes(csv), presence(csv), expected p, expected
//! bad_chisq.

use rustyseer::model::pre_filtering;

/// pyseer emits p-values through numpy/scipy; agreement to 1e-12 relative is
/// far tighter than the 1e-2 the upstream regression harness accepts, while
/// leaving room for the last-bit differences two independent implementations
/// of the same formula produce.
const TOL: f64 = 1e-12;

fn parse_csv(s: &str) -> Vec<f64> {
    s.split(',')
        .map(|x| {
            if x == "nan" {
                f64::NAN
            } else {
                x.parse().unwrap_or_else(|e| panic!("bad float {x:?}: {e}"))
            }
        })
        .collect()
}

#[test]
fn matches_pyseer_pre_filtering() {
    let raw = include_str!("data/prefilter_cases.tsv");
    let mut checked = 0usize;
    let mut nan_cases = 0usize;

    for (i, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 6, "line {}: expected 6 columns", i + 1);

        let continuous = match f[0] {
            "binary" => false,
            "continuous" => true,
            other => panic!("line {}: unknown kind {other:?}", i + 1),
        };
        let n: usize = f[1].parse().unwrap();
        let p = parse_csv(f[2]);
        let k = parse_csv(f[3]);
        assert_eq!(p.len(), n);
        assert_eq!(k.len(), n);

        let want_p: f64 = if f[4] == "nan" {
            f64::NAN
        } else {
            f[4].parse().unwrap()
        };
        let want_bad = f[5] == "1";

        let got = pre_filtering(&p, &k, continuous);

        assert_eq!(
            got.bad_chisq,
            want_bad,
            "line {}: bad_chisq {} != {}",
            i + 1,
            got.bad_chisq,
            want_bad
        );

        if want_p.is_nan() {
            assert!(
                got.p.is_nan(),
                "line {}: expected NaN, got {}",
                i + 1,
                got.p
            );
            nan_cases += 1;
        } else {
            let rel = (got.p - want_p).abs() / want_p.abs().max(f64::MIN_POSITIVE);
            assert!(
                rel <= TOL,
                "line {}: p {} != {} (relative {rel:.3e})",
                i + 1,
                got.p,
                want_p
            );
        }
        checked += 1;
    }

    assert!(checked >= 70, "only {checked} cases ran; fixture truncated?");
    // The generator deliberately includes degenerate inputs; make sure they
    // are still represented, or the NaN paths would go untested.
    assert!(nan_cases > 0, "no degenerate cases in fixture");
    eprintln!("pre_filtering parity: {checked} cases ({nan_cases} degenerate)");
}
