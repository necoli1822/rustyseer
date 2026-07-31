// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0); mixed-model machinery follows FaST-LMM
// (Copyright 2014 Microsoft Corporation, Apache-2.0). Notice of changes:
// reimplemented in Rust on faer.

//! Spectral decomposition of the kinship matrix, with covariates projected out.
//!
//! Port of `lmm_cov.py:setSU_fromK`. The sequence there looks odd and every
//! step matters:
//!
//! ```python
//! self.K.flat[::N+1] += 1.0        # K <- K + I
//! K_ = self.linreg.regress(Y=K_)   # project covariates out of the rows
//! K_ = self.linreg.regress(Y=K_.T) # ... and the columns
//! [S, U] = eigh(K_)
//! self.U = U[:, D:N]               # drop the D directions the covariates span
//! self.S = S[D:N] - 1.0            # undo the +I
//! ```
//!
//! Adding the identity first keeps the projected matrix positive definite so
//! `eigh` is well behaved, and subtracting 1 afterwards recovers the spectrum
//! of the projected `K`. The `D` smallest eigenvalues correspond to the
//! covariate directions, which the projection has driven to zero (i.e. to 1
//! before the shift), and are discarded — leaving a rank `n - D` problem.

use crate::model::linalg::{pinv, Design};
use faer::Mat;

/// Residual-maker for the covariate design: `a -> a - X X^+ a`.
///
/// `lmm_cov.rotate` regresses the covariates out of anything it rotates
/// (`lmm_cov.py:178`) before multiplying by `U'`. When `U` came from
/// [`decompose`] its columns are already orthogonal to `X`, so the step is a
/// no-op; it is not a no-op when `U` was restored from a cache built under a
/// different covariate set, which is exactly what `--load-lmm --covariates`
/// does.
pub struct Linreg {
    /// Covariate design, `n x d`.
    x: Mat<f64>,
    /// Its pseudo-inverse, `d x n`.
    xp: Mat<f64>,
}

impl Linreg {
    pub fn new(covar: &Design) -> Option<Self> {
        let x = covar.to_faer();
        let (xp, _rank) = pinv(&x)?;
        Some(Self { x, xp })
    }

    /// Residuals of `a` after regressing on the covariates.
    pub fn regress(&self, a: &[f64]) -> Vec<f64> {
        let d = self.x.ncols();
        let n = self.x.nrows();
        // beta = X^+ a
        let beta: Vec<f64> = (0..d)
            .map(|c| (0..n).map(|i| self.xp[(c, i)] * a[i]).sum())
            .collect();
        (0..n)
            .map(|i| a[i] - (0..d).map(|c| self.x[(i, c)] * beta[c]).sum::<f64>())
            .collect()
    }
}

/// `K = U S U'` restricted to the space orthogonal to the covariates.
pub struct Spectral {
    /// Eigenvalues, ascending, length `n - D`.
    pub s: Vec<f64>,
    /// Eigenvectors, `n` rows by `rank` columns, column-major.
    pub u: Mat<f64>,
    /// Sample count.
    pub n: usize,
    /// Covariate count (including the intercept).
    ///
    /// Taken from the covariate design, not from the retained rank: with a
    /// loaded cache the two need not agree, and every degrees-of-freedom count
    /// upstream reads `linreg.D` (`lmm.py:253`, `lmm_cov.py:718`).
    pub d: usize,
    /// Covariates, for the regression step that precedes each rotation.
    pub linreg: Linreg,
}

impl Spectral {
    pub fn rank(&self) -> usize {
        self.s.len()
    }

    /// Rotate a vector into the eigenbasis: `U' (I - X X^+) a`.
    pub fn rotate(&self, a: &[f64]) -> Vec<f64> {
        let r = self.linreg.regress(a);
        let k = self.rank();
        (0..k)
            .map(|j| (0..self.n).map(|i| self.u[(i, j)] * r[i]).sum())
            .collect()
    }

    /// Rotate each column of a row-major `n x m` block.
    pub fn rotate_block(&self, a: &Design) -> Vec<Vec<f64>> {
        (0..a.ncols)
            .map(|c| {
                let col: Vec<f64> = (0..a.nrows).map(|i| a.get(i, c)).collect();
                self.rotate(&col)
            })
            .collect()
    }
}

/// Build the decomposition from a kinship matrix and a covariate design.
///
/// `k` is row-major `n x n`; `covar` is `n x d` and must include the intercept
/// column, matching how pyseer assembles `np.c_[cov, ones]`.
pub fn decompose(k: &[f64], n: usize, covar: &Design) -> Option<Spectral> {
    if k.len() != n * n || covar.nrows != n || covar.ncols == 0 {
        return None;
    }
    let d = covar.ncols;
    if d >= n {
        return None;
    }

    // Residual projector I - X X^+ , applied from both sides. The
    // pseudo-inverse (not a plain solve) is what keeps a rank-deficient
    // covariate matrix from failing outright.
    let xm = covar.to_faer();
    let (xdag, _rank) = pinv(&xm)?;

    // hat = X * pinv(X), so P = I - hat.
    let mut hat = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for c in 0..d {
                acc += covar.get(i, c) * xdag[(c, j)];
            }
            hat[(i, j)] = acc;
        }
    }

    // A = P (K + I) P, formed as a symmetric product.
    let mut a = Mat::<f64>::zeros(n, n);
    {
        // tmp = (K + I) P
        let mut tmp = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0;
                for t in 0..n {
                    let kit = k[i * n + t] + if i == t { 1.0 } else { 0.0 };
                    let pj = if t == j { 1.0 } else { 0.0 } - hat[(t, j)];
                    acc += kit * pj;
                }
                tmp[(i, j)] = acc;
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0;
                for t in 0..n {
                    let pit = if i == t { 1.0 } else { 0.0 } - hat[(i, t)];
                    acc += pit * tmp[(t, j)];
                }
                a[(i, j)] = acc;
            }
        }
    }
    // Symmetrise: the two-sided product is symmetric in exact arithmetic, and
    // forcing it keeps the eigensolver from seeing an asymmetric input.
    for i in 0..n {
        for j in (i + 1)..n {
            let m = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = m;
            a[(j, i)] = m;
        }
    }

    let eigen = a.self_adjoint_eigen(faer::Side::Lower).ok()?;
    let evals = eigen.S();
    let evecs = eigen.U();

    // faer returns ascending eigenvalues, which is what `eigh` gives too, so
    // dropping the first `D` removes the covariate directions.
    let mut s = Vec::with_capacity(n - d);
    let mut u = Mat::<f64>::zeros(n, n - d);
    for (col, idx) in (d..n).enumerate() {
        s.push(evals[idx] - 1.0);
        for i in 0..n {
            u[(i, col)] = evecs[(i, idx)];
        }
    }

    Some(Spectral {
        s,
        u,
        n,
        d,
        linreg: Linreg::new(covar)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn intercept(n: usize) -> Design {
        let mut x = Design::zeros(n, 1);
        for i in 0..n {
            x.set(i, 0, 1.0);
        }
        x
    }

    #[test]
    fn identity_kinship_gives_unit_eigenvalues() {
        let n = 6;
        let mut k = vec![0.0; n * n];
        for i in 0..n {
            k[i * n + i] = 1.0;
        }
        let sp = decompose(&k, n, &intercept(n)).unwrap();
        assert_eq!(sp.rank(), n - 1);
        for &v in &sp.s {
            assert!((v - 1.0).abs() < 1e-10, "{v}");
        }
    }

    #[test]
    fn rank_drops_by_the_covariate_count() {
        let n = 8;
        let mut k = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                k[i * n + j] = if i == j { 2.0 } else { 0.3 };
            }
        }
        let mut cov = Design::zeros(n, 3);
        for i in 0..n {
            cov.set(i, 0, 1.0);
            cov.set(i, 1, i as f64);
            cov.set(i, 2, ((i % 2) as f64) - 0.5);
        }
        let sp = decompose(&k, n, &cov).unwrap();
        assert_eq!(sp.rank(), n - 3);
        assert_eq!(sp.d, 3);
    }

    #[test]
    fn eigenvectors_are_orthogonal_to_the_covariates() {
        let n = 10;
        let mut k = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                k[i * n + j] = if i == j { 1.5 } else { 0.2 / (1.0 + (i as f64 - j as f64).abs()) };
            }
        }
        let sp = decompose(&k, n, &intercept(n)).unwrap();
        // Every retained eigenvector must be orthogonal to the intercept,
        // i.e. sum to zero.
        for c in 0..sp.rank() {
            let s: f64 = (0..n).map(|i| sp.u[(i, c)]).sum();
            assert!(s.abs() < 1e-9, "column {c} sums to {s}");
        }
    }

    #[test]
    fn rotation_preserves_length_within_the_retained_space() {
        let n = 7;
        let mut k = vec![0.0; n * n];
        for i in 0..n {
            k[i * n + i] = 1.0;
        }
        let sp = decompose(&k, n, &intercept(n)).unwrap();
        // A vector already orthogonal to the intercept keeps its norm.
        let mut a: Vec<f64> = (0..n).map(|i| (i as f64) - 3.0).collect();
        let mean: f64 = a.iter().sum::<f64>() / n as f64;
        for v in a.iter_mut() {
            *v -= mean;
        }
        let r = sp.rotate(&a);
        let na: f64 = a.iter().map(|v| v * v).sum();
        let nr: f64 = r.iter().map(|v| v * v).sum();
        assert!((na - nr).abs() < 1e-9, "{na} vs {nr}");
    }

    #[test]
    fn rejects_malformed_input() {
        assert!(decompose(&[1.0, 2.0], 2, &intercept(2)).is_none());
        let n = 3;
        let k = vec![0.0; n * n];
        assert!(decompose(&k, n, &Design::zeros(n, 3)).is_none());
    }
}
