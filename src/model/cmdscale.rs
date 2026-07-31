// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). The algorithm follows Francis Song's `cmdscale`,
// which pyseer vendors with attribution
// (http://www.nervouscomputer.com/hfs/cmdscale-in-python/).
// Notice of changes: reimplemented in Rust on faer instead of numpy.

//! Classical multidimensional scaling.
//!
//! Port of `cmdscale.py`. Given a symmetric distance matrix `D`,
//!
//! ```text
//! H = I - 11'/n                (centering matrix)
//! B = -H D^2 H / 2             (double-centred inner-product matrix)
//! B = V diag(e) V'             (symmetric eigendecomposition)
//! Y = V[:, e > 0] diag(sqrt(e[e > 0]))
//! ```
//!
//! Two details are load-bearing for parity:
//!
//! * eigenvalues are sorted **descending**, and `numpy.argsort` is stable, so
//!   ties keep their ascending-eigenvalue order reversed — reproduced here with
//!   a stable sort over the ascending output faer gives.
//! * only strictly positive eigenvalues contribute columns, so the number of
//!   returned dimensions depends on the data and can be fewer than requested.
//!
//! Each dimension is determined only up to sign (a reflection). numpy and faer
//! can therefore return columns of opposite sign for the same input; see
//! [`normalise_columns`], which is where pyseer's own scaling makes this
//! partially observable.

use faer::Mat;

/// Result of classical MDS.
pub struct Cmdscale {
    /// Configuration matrix, `n` rows by one column per positive eigenvalue.
    pub coords: Vec<Vec<f64>>,
    /// The positive eigenvalues, descending.
    pub evals: Vec<f64>,
}

/// Run classical MDS on a symmetric distance matrix given row-major.
pub fn cmdscale(d: &[f64], n: usize) -> Option<Cmdscale> {
    if n == 0 || d.len() != n * n {
        return None;
    }

    // B = -H D^2 H / 2 where H = I - 11'/n.
    //
    // Rather than materialise H and do two n x n products, apply the centering
    // directly: (H A H)_ij = A_ij - rowmean_i - colmean_j + grandmean. That is
    // one pass instead of 2 n^3 multiplications, and B is symmetric so the
    // result is identical.
    let sq: Vec<f64> = d.iter().map(|v| v * v).collect();
    let nf = n as f64;

    let mut row_mean = vec![0.0; n];
    for i in 0..n {
        row_mean[i] = sq[i * n..(i + 1) * n].iter().sum::<f64>() / nf;
    }
    let mut col_mean = vec![0.0; n];
    for j in 0..n {
        col_mean[j] = (0..n).map(|i| sq[i * n + j]).sum::<f64>() / nf;
    }
    let grand: f64 = row_mean.iter().sum::<f64>() / nf;

    let b = Mat::from_fn(n, n, |i, j| {
        -0.5 * (sq[i * n + j] - row_mean[i] - col_mean[j] + grand)
    });

    let eigen = b.self_adjoint_eigen(faer::Side::Lower).ok()?;
    let s = eigen.S();
    let u = eigen.U();

    // faer returns eigenvalues ascending; pyseer sorts descending with
    // `np.argsort(evals)[::-1]`. Reversing a stable ascending sort is what that
    // expression produces, so reverse rather than re-sort.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &c| {
        s[a].partial_cmp(&s[c]).unwrap_or(std::cmp::Ordering::Equal)
    });
    order.reverse();

    let mut coords: Vec<Vec<f64>> = Vec::new();
    let mut evals: Vec<f64> = Vec::new();
    for &k in &order {
        let e = s[k];
        if e > 0.0 {
            let scale = e.sqrt();
            let mut col: Vec<f64> = (0..n).map(|i| u[(i, k)] * scale).collect();
            canonicalise_sign(&mut col);
            coords.push(col);
            evals.push(e);
        }
    }

    Some(Cmdscale { coords, evals })
}

/// Fix the arbitrary sign of one MDS dimension.
///
/// An eigenvector is only determined up to a reflection, so numpy/LAPACK and
/// faer routinely return the same dimension negated. That is mathematically
/// harmless — a variant's beta, standard error and p-value are identical either
/// way, which the parity run confirms — but it flips the sign of the reported
/// coefficient for every `PC` column, so the output does not compare.
///
/// The rule here is the common convention: make the entry of largest magnitude
/// positive. Ties are broken by the earliest index so the choice is
/// deterministic for a symmetric configuration.
///
/// This makes the output reproducible across linear-algebra backends. It does
/// *not* guarantee the same sign numpy happens to produce — nothing can,
/// because LAPACK's choice is an artefact of its reduction, not a documented
/// rule. Where the two disagree, the affected `PC` coefficient is negated and
/// nothing else changes.
fn canonicalise_sign(col: &mut [f64]) {
    let mut best = 0usize;
    let mut best_abs = 0.0f64;
    for (i, v) in col.iter().enumerate() {
        let a = v.abs();
        if a > best_abs {
            best_abs = a;
            best = i;
        }
    }
    if col[best] < 0.0 {
        for v in col.iter_mut() {
            *v = -*v;
        }
    }
}

/// Scale each dimension to unit maximum absolute value.
///
/// `input.py:135-136` does `m[i] = m[i] / max(abs(m[i]))` after the projection.
/// This is also why the sign ambiguity of MDS is only *partially* visible in
/// the output: the scale is normalised away but the sign is not, so a component
/// can come out negated relative to numpy without anything being wrong. Where
/// that happens the fitted coefficient for that column flips sign too, and the
/// variant's own p-value and beta are unaffected.
pub fn normalise_columns(coords: &mut [Vec<f64>]) {
    for col in coords.iter_mut() {
        let m = col.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
        if m > 0.0 {
            for v in col.iter_mut() {
                *v /= m;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Points on a line: MDS should recover one dimension whose pairwise
    /// distances reproduce the input.
    #[test]
    fn recovers_a_one_dimensional_configuration() {
        let pts: [f64; 5] = [0.0, 1.0, 2.5, 4.0, 7.0];
        let n = pts.len();
        let mut d = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                d[i * n + j] = (pts[i] - pts[j]).abs();
            }
        }
        let r = cmdscale(&d, n).unwrap();
        assert!(!r.coords.is_empty());
        // The leading dimension carries essentially all the variance.
        assert!(r.evals[0] > 1e-8);
        if r.evals.len() > 1 {
            assert!(r.evals[1] < r.evals[0] * 1e-6, "{:?}", r.evals);
        }
        // Pairwise distances along dimension 1 must match the input.
        for i in 0..n {
            for j in 0..n {
                let got = (r.coords[0][i] - r.coords[0][j]).abs();
                assert!(
                    (got - d[i * n + j]).abs() < 1e-8,
                    "({i},{j}) {got} vs {}",
                    d[i * n + j]
                );
            }
        }
    }

    #[test]
    fn eigenvalues_are_returned_descending() {
        // A 2-D square: two equal positive eigenvalues.
        let pts: [(f64, f64); 4] = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)];
        let n = 4;
        let mut d = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let dx = pts[i].0 - pts[j].0;
                let dy = pts[i].1 - pts[j].1;
                d[i * n + j] = (dx * dx + dy * dy).sqrt();
            }
        }
        let r = cmdscale(&d, n).unwrap();
        assert!(r.evals.len() >= 2, "{:?}", r.evals);
        for w in r.evals.windows(2) {
            assert!(w[0] >= w[1], "not descending: {:?}", r.evals);
        }
        assert!(r.evals.iter().all(|&e| e > 0.0));
    }

    #[test]
    fn normalisation_puts_each_column_on_unit_max() {
        let mut c = vec![vec![2.0, -4.0, 1.0], vec![0.0, 0.0, 0.0]];
        normalise_columns(&mut c);
        assert!((c[0][1] + 1.0).abs() < 1e-15);
        assert!((c[0][0] - 0.5).abs() < 1e-15);
        // An all-zero column is left alone rather than producing NaN.
        assert!(c[1].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn rejects_malformed_input() {
        assert!(cmdscale(&[], 0).is_none());
        assert!(cmdscale(&[1.0, 2.0], 2).is_none());
    }
}
