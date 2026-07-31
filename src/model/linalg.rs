// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust on faer
// instead of numpy/LAPACK.

//! Small dense linear algebra shared by the fixed-effects models.
//!
//! Design matrices here are tall and thin — `n` samples by a handful of columns
//! (intercept, the variant, MDS components, covariates) — so the cost is
//! dominated by the `n`-length passes, not by the decompositions.
//!
//! Where a routine exists to match a numpy/statsmodels behaviour exactly, that
//! is called out: silently substituting a "better" method changes the numbers
//! and breaks the regression comparison against upstream.

use faer::linalg::solvers::{DenseSolveCore, SolveCore};
use faer::{Mat, Side};

/// Row-major dense matrix view used at the module boundary.
///
/// The models build design matrices column by column from plain `Vec<f64>`;
/// converting to faer once at the edge keeps the rest of the code free of
/// faer types.
pub struct Design {
    pub nrows: usize,
    pub ncols: usize,
    /// row-major, `nrows * ncols`
    pub data: Vec<f64>,
}

impl Design {
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            data: vec![0.0; nrows * ncols],
        }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.ncols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f64) {
        self.data[r * self.ncols + c] = v;
    }

    pub fn to_faer(&self) -> Mat<f64> {
        Mat::from_fn(self.nrows, self.ncols, |i, j| self.get(i, j))
    }

    /// True if any entry is not finite; statsmodels raises `MissingDataError`
    /// in that case and pyseer records `missing-data-error`.
    pub fn has_nonfinite(&self) -> bool {
        self.data.iter().any(|v| !v.is_finite())
    }
}

/// Moore-Penrose pseudo-inverse, matching `numpy.linalg.pinv`.
///
/// numpy cuts singular values at `rcond * max(S)` with `rcond = 1e-15`, and
/// statsmodels' OLS is built directly on `np.linalg.pinv(exog)` — so reusing
/// `(X'X)^-1` here instead would diverge on rank-deficient designs, which do
/// occur (a variant perfectly collinear with an MDS component).
///
/// Returns `(pinv, rank)`.
pub fn pinv(a: &Mat<f64>) -> Option<(Mat<f64>, usize)> {
    const RCOND: f64 = 1e-15;

    let svd = a.svd().ok()?;
    let s = svd.S();
    let u = svd.U();
    let v = svd.V();
    // `S()` is a Diag, indexed with a single subscript.
    let k = s.dim().min(u.ncols()).min(v.ncols());

    let mut smax = 0.0f64;
    for i in 0..k {
        let val = s[i];
        if val > smax {
            smax = val;
        }
    }
    let cutoff = RCOND * smax;

    let mut rank = 0usize;
    let mut sinv = vec![0.0f64; k];
    for i in 0..k {
        let val = s[i];
        if val > cutoff {
            sinv[i] = 1.0 / val;
            rank += 1;
        }
    }

    // pinv = V * diag(1/s) * U^T
    let mut out = Mat::<f64>::zeros(a.ncols(), a.nrows());
    for i in 0..a.ncols() {
        for j in 0..a.nrows() {
            let mut acc = 0.0;
            for t in 0..k {
                if sinv[t] != 0.0 {
                    acc += v[(i, t)] * sinv[t] * u[(j, t)];
                }
            }
            out[(i, j)] = acc;
        }
    }
    Some((out, rank))
}

/// Inverse of a symmetric positive-definite matrix via Cholesky.
///
/// Returns `None` when the matrix is not positive definite — the caller treats
/// that as the singular-matrix error statsmodels raises.
pub fn spd_inverse(a: &Mat<f64>) -> Option<Mat<f64>> {
    // Cholesky first, since the information matrix is positive definite for any
    // well-posed fit and this is the cheaper factorisation.
    if let Ok(llt) = a.llt(Side::Lower) {
        return Some(llt.inverse());
    }
    // It is not positive definite once the design is close to saturated — 35
    // lineage columns against 50 samples, say — and statsmodels still returns
    // standard errors there, because `cov_params` inverts with `np.linalg.inv`
    // (LU) rather than a Cholesky. The result is enormous but finite, and the
    // Wald ratios built from it are what upstream ranks lineages by. Refusing
    // the fit here would report `NA` for every variant instead.
    let n = a.nrows();
    let inv = a.partial_piv_lu().inverse();
    if (0..n).any(|i| (0..n).any(|j| !inv[(i, j)].is_finite())) {
        return None;
    }
    // LAPACK's `getri` — what `np.linalg.inv` calls — fails only on an exactly
    // zero pivot, and a rank-deficient product accumulated in floating point
    // rarely produces one. Checking `A A^-1 = I` catches that case directly
    // and keeps the merely ill-conditioned ones, which is the distinction that
    // matters: a saturated design must still yield the enormous standard
    // errors the reference reports, while a singular one must be refused.
    let scale = (0..n)
        .map(|i| (0..n).map(|j| a[(i, j)].abs()).fold(0.0, f64::max))
        .fold(0.0, f64::max);
    let residual = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let dot: f64 = (0..n).map(|t| a[(i, t)] * inv[(t, j)]).sum();
                    (dot - if i == j { 1.0 } else { 0.0 }).abs()
                })
                .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max);
    // Loose, because the input can be badly conditioned on purpose; a genuinely
    // singular matrix misses by orders of magnitude, not by a factor of ten.
    (residual <= 1e-6 * scale.max(1.0)).then_some(inv)
}

/// Log-determinant of a symmetric positive-definite matrix.
///
/// Computed from the Cholesky factor as `2 * sum(log(diag(L)))`, which avoids
/// the overflow a direct product runs into once the matrix is more than a few
/// dozen rows. Firth's penalty needs `0.5 * log(det(I))`, so the log form is
/// what is actually wanted anyway.
pub fn spd_logdet(a: &Mat<f64>) -> Option<f64> {
    let llt = a.llt(Side::Lower).ok()?;
    let l = llt.L();
    let n = a.nrows();
    let mut acc = 0.0;
    for i in 0..n {
        let d = l[(i, i)];
        if !(d > 0.0) {
            return None;
        }
        acc += d.ln();
    }
    Some(2.0 * acc)
}

/// Solve `a x = b` for a symmetric positive-definite `a`.
pub fn spd_solve(a: &Mat<f64>, b: &[f64]) -> Option<Vec<f64>> {
    let llt = a.llt(Side::Lower).ok()?;
    let mut rhs = Mat::from_fn(b.len(), 1, |i, _| b[i]);
    llt.solve_in_place_with_conj(faer::Conj::No, rhs.as_mut());
    Some((0..b.len()).map(|i| rhs[(i, 0)]).collect())
}

/// `X' W X` for a diagonal weight vector, exploiting symmetry.
pub fn xtwx(x: &Design, w: &[f64]) -> Mat<f64> {
    let p = x.ncols;
    let mut out = Mat::<f64>::zeros(p, p);
    for a in 0..p {
        for b in a..p {
            let mut acc = 0.0;
            for i in 0..x.nrows {
                acc += x.get(i, a) * w[i] * x.get(i, b);
            }
            out[(a, b)] = acc;
            out[(b, a)] = acc;
        }
    }
    out
}

/// `X' v`.
pub fn xtv(x: &Design, v: &[f64]) -> Vec<f64> {
    (0..x.ncols)
        .map(|c| (0..x.nrows).map(|i| x.get(i, c) * v[i]).sum())
        .collect()
}

/// `X b`.
pub fn xb(x: &Design, b: &[f64]) -> Vec<f64> {
    (0..x.nrows)
        .map(|i| (0..x.ncols).map(|c| x.get(i, c) * b[c]).sum())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinv_inverts_a_full_rank_matrix() {
        // [[1,2],[3,4]] -> inverse [[-2,1],[1.5,-0.5]]
        let a = Mat::from_fn(2, 2, |i, j| [[1.0, 2.0], [3.0, 4.0]][i][j]);
        let (p, rank) = pinv(&a).unwrap();
        assert_eq!(rank, 2);
        let want = [[-2.0, 1.0], [1.5, -0.5]];
        for i in 0..2 {
            for j in 0..2 {
                assert!((p[(i, j)] - want[i][j]).abs() < 1e-10, "{i},{j}");
            }
        }
    }

    #[test]
    fn pinv_reports_reduced_rank() {
        // second column is 2x the first
        let a = Mat::from_fn(3, 2, |i, j| [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]][i][j]);
        let (_, rank) = pinv(&a).unwrap();
        assert_eq!(rank, 1);
    }

    #[test]
    fn spd_logdet_matches_direct_product() {
        // diag(2,3,4) -> det 24
        let a = Mat::from_fn(3, 3, |i, j| if i == j { [2.0, 3.0, 4.0][i] } else { 0.0 });
        let ld = spd_logdet(&a).unwrap();
        assert!((ld - 24.0f64.ln()).abs() < 1e-12, "{ld}");
    }

    #[test]
    fn spd_inverse_and_solve_agree() {
        let a = Mat::from_fn(2, 2, |i, j| [[4.0, 1.0], [1.0, 3.0]][i][j]);
        let inv = spd_inverse(&a).unwrap();
        let b = [1.0, 2.0];
        let x = spd_solve(&a, &b).unwrap();
        for i in 0..2 {
            let via_inv: f64 = (0..2).map(|j| inv[(i, j)] * b[j]).sum();
            assert!((x[i] - via_inv).abs() < 1e-12);
        }
    }

    /// Not positive definite, but invertible: statsmodels inverts this with
    /// `np.linalg.inv`, so the LU fallback has to as well.
    #[test]
    fn non_pd_but_invertible_matrix_still_inverts() {
        let a = Mat::from_fn(2, 2, |i, j| [[0.0, 1.0], [1.0, 0.0]][i][j]);
        let inv = spd_inverse(&a).expect("swap matrix is its own inverse");
        assert!((inv[(0, 1)] - 1.0).abs() < 1e-12);
        assert!(inv[(0, 0)].abs() < 1e-12);
        // The Cholesky-only log-determinant still refuses it.
        assert!(spd_logdet(&a).is_none());
    }

    /// Ill-conditioned but not singular: the information matrix of a fit that
    /// is separating looks like this, and the huge inverse is the answer.
    #[test]
    fn nearly_singular_matrix_inverts_to_large_values() {
        let eps = 1e-13;
        let a = Mat::from_fn(2, 2, |i, j| [[12.5, eps], [eps, eps]][i][j]);
        let inv = spd_inverse(&a).expect("still invertible");
        assert!(inv[(1, 1)] > 1e11, "{}", inv[(1, 1)]);
    }

    #[test]
    fn singular_matrix_is_rejected() {
        // Second row is a multiple of the first.
        let a = Mat::from_fn(2, 2, |i, j| [[1.0, 2.0], [2.0, 4.0]][i][j]);
        assert!(spd_inverse(&a).is_none());
        assert!(spd_logdet(&a).is_none());
    }
}
