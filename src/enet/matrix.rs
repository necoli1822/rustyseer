// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0).
//
// The elastic-net solver is an independent implementation from the published
// algorithm (Friedman, Hastie & Tibshirani, "Regularization Paths for
// Generalized Linear Models via Coordinate Descent", J. Stat. Soft. 33(1),
// 2010). No code from the glmnet Fortran library (GPL-2) was consulted or
// translated; doing so would make this file a derivative of GPL-2 code, which
// cannot be combined with the Apache-2.0 licence this crate inherits.

//! Column-major sparse design with implicit standardisation.
//!
//! A k-mer presence/absence matrix is extremely sparse — a variant is typically
//! carried by a few percent of samples — so it has to stay sparse through the
//! whole fit. Centring a sparse column would fill it in completely, so the
//! column means are carried alongside instead and folded into every inner
//! product:
//!
//! ```text
//! <(x_j - m_j)/s_j , r>_w  =  ( sum_i w_i x_ij r_i  -  m_j * sum_i w_i r_i ) / s_j
//! ```
//!
//! Only the nonzeros of `x_j` are touched; the `sum_i w_i r_i` term is a scalar
//! maintained once per iteration.

/// A sparse matrix in compressed-column form, plus per-column scaling.
pub struct SparseDesign {
    pub nrows: usize,
    pub ncols: usize,
    /// Column start offsets, length `ncols + 1`.
    indptr: Vec<usize>,
    /// Row indices of nonzeros, grouped by column.
    indices: Vec<u32>,
    /// Nonzero values, parallel to `indices`.
    values: Vec<f64>,
    /// Weighted column means.
    pub means: Vec<f64>,
    /// Weighted column standard deviations (1 for a column with no spread).
    pub sds: Vec<f64>,
    /// Observation weights, normalised to sum to `nrows`.
    pub weights: Vec<f64>,
}

impl SparseDesign {
    /// Build from CSC arrays and observation weights.
    ///
    /// `weights` are rescaled to sum to `nrows`, matching the convention the
    /// reference implementation documents, so that `lambda` has the same
    /// meaning whether or not weights were supplied.
    pub fn new(
        nrows: usize,
        ncols: usize,
        indptr: Vec<usize>,
        indices: Vec<u32>,
        values: Vec<f64>,
        weights: Option<&[f64]>,
    ) -> Option<Self> {
        if indptr.len() != ncols + 1 || indices.len() != values.len() {
            return None;
        }
        if *indptr.last()? != values.len() {
            return None;
        }

        let mut w = match weights {
            Some(w) if w.len() == nrows => w.to_vec(),
            Some(_) => return None,
            None => vec![1.0; nrows],
        };
        let wsum: f64 = w.iter().sum();
        if !(wsum > 0.0) {
            return None;
        }
        let scale = nrows as f64 / wsum;
        for v in w.iter_mut() {
            *v *= scale;
        }

        let mut d = Self {
            nrows,
            ncols,
            indptr,
            indices,
            values,
            means: vec![0.0; ncols],
            sds: vec![1.0; ncols],
            weights: w,
        };
        d.compute_scaling();
        Some(d)
    }

    /// Row indices and values of column `j`.
    #[inline]
    pub fn column(&self, j: usize) -> (&[u32], &[f64]) {
        let a = self.indptr[j];
        let b = self.indptr[j + 1];
        (&self.indices[a..b], &self.values[a..b])
    }

    fn compute_scaling(&mut self) {
        let n = self.nrows as f64;
        for j in 0..self.ncols {
            let (idx, val) = {
                let a = self.indptr[j];
                let b = self.indptr[j + 1];
                (&self.indices[a..b], &self.values[a..b])
            };
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            for (&i, &v) in idx.iter().zip(val.iter()) {
                let w = self.weights[i as usize];
                s1 += w * v;
                s2 += w * v * v;
            }
            let mean = s1 / n;
            // Weighted variance with the 1/N denominator the algorithm uses.
            let var = s2 / n - mean * mean;
            self.means[j] = mean;
            // A constant column carries no information; leaving sd at 1 makes
            // its standardised values all zero, so it can never be selected.
            self.sds[j] = if var > 0.0 { var.sqrt() } else { 1.0 };
        }
    }

    /// `sum_i w_i xs_ij r_i` using the design's own weights.
    #[inline]
    pub fn weighted_dot(&self, j: usize, r: &[f64], wr_sum: f64) -> f64 {
        self.weighted_dot_with(j, r, &self.weights, wr_sum)
    }

    /// `sum_i w_i xs_ij r_i` where `xs` is the standardised column.
    ///
    /// `w` is passed explicitly because the logistic path reweights every IRLS
    /// iteration: the columns are standardised once against the *observation*
    /// weights, but the inner least-squares problem is solved against the
    /// current working weights. Using the design's weights there would silently
    /// solve a different problem.
    ///
    /// `wr_sum` must be `sum_i w_i r_i` for the same `w`, maintained by the
    /// caller so this stays O(nnz).
    #[inline]
    pub fn weighted_dot_with(&self, j: usize, r: &[f64], w: &[f64], wr_sum: f64) -> f64 {
        let (idx, val) = self.column(j);
        let mut acc = 0.0;
        for (&i, &v) in idx.iter().zip(val.iter()) {
            let i = i as usize;
            acc += w[i] * v * r[i];
        }
        (acc - self.means[j] * wr_sum) / self.sds[j]
    }

    /// `sum_i w_i xs_ij^2` — the denominator of the coordinate update.
    ///
    /// With weights normalised to sum to `nrows` and the standardisation using
    /// the same weights, this is `nrows` for any non-constant column; it is
    /// computed rather than assumed so a weighted refit (the IRLS inner loop,
    /// where weights change every pass) stays correct.
    pub fn weighted_sq(&self, j: usize, w: &[f64], w_sum: f64) -> f64 {
        let (idx, val) = self.column(j);
        let m = self.means[j];
        let s = self.sds[j];
        let mut acc = 0.0;
        for (&i, &v) in idx.iter().zip(val.iter()) {
            let i = i as usize;
            let c = v - m;
            acc += w[i] * c * c;
        }
        // Rows where the column is zero still contribute (0 - m)^2.
        let nz_weight: f64 = idx.iter().map(|&i| w[i as usize]).sum();
        acc += (w_sum - nz_weight) * m * m;
        acc / (s * s)
    }

    /// `r <- r - delta * xs_j`, updating the running `sum_i w_i r_i`.
    #[inline]
    pub fn axpy_residual(&self, j: usize, delta: f64, r: &mut [f64], wr_sum: &mut f64) {
        let w = self.weights.clone();
        self.axpy_residual_with(j, delta, r, &w, wr_sum)
    }

    /// `r <- r - delta * xs_j`, maintaining `sum_i w_i r_i` for the given `w`.
    #[inline]
    pub fn axpy_residual_with(
        &self,
        j: usize,
        delta: f64,
        r: &mut [f64],
        w: &[f64],
        wr_sum: &mut f64,
    ) {
        let (idx, val) = self.column(j);
        let m = self.means[j];
        let s = self.sds[j];
        // The -m/s part applies to *every* row, so apply it as a uniform shift
        // and correct only the nonzeros. This keeps the update O(nnz) instead
        // of O(n) per column... except the shift itself is O(n), so only do it
        // when the column actually has a nonzero mean.
        if m != 0.0 {
            let shift = delta * m / s;
            for v in r.iter_mut() {
                *v += shift;
            }
            *wr_sum += shift * w.iter().sum::<f64>();
        }
        for (&i, &v) in idx.iter().zip(val.iter()) {
            let i = i as usize;
            let d = delta * v / s;
            r[i] -= d;
            *wr_sum -= w[i] * d;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 4x2 dense equivalent:
    ///   col0 = [1, 0, 1, 0]
    ///   col1 = [0, 2, 0, 2]
    fn small() -> SparseDesign {
        SparseDesign::new(
            4,
            2,
            vec![0, 2, 4],
            vec![0, 2, 1, 3],
            vec![1.0, 1.0, 2.0, 2.0],
            None,
        )
        .unwrap()
    }

    #[test]
    fn scaling_matches_the_1_over_n_convention() {
        let d = small();
        // col0 mean = 0.5, var = 0.5 - 0.25 = 0.25 -> sd 0.5
        assert!((d.means[0] - 0.5).abs() < 1e-15);
        assert!((d.sds[0] - 0.5).abs() < 1e-15);
        // col1 mean = 1.0, var = 2.0 - 1.0 = 1.0 -> sd 1.0
        assert!((d.means[1] - 1.0).abs() < 1e-15);
        assert!((d.sds[1] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn weighted_dot_matches_an_explicit_dense_computation() {
        let d = small();
        let r = [0.5, -1.0, 2.0, 0.25];
        let wr: f64 = r.iter().zip(d.weights.iter()).map(|(a, b)| a * b).sum();
        for j in 0..2 {
            let want: f64 = (0..4)
                .map(|i| {
                    let x = if j == 0 {
                        [1.0, 0.0, 1.0, 0.0][i]
                    } else {
                        [0.0, 2.0, 0.0, 2.0][i]
                    };
                    d.weights[i] * ((x - d.means[j]) / d.sds[j]) * r[i]
                })
                .sum();
            let got = d.weighted_dot(j, &r, wr);
            assert!((got - want).abs() < 1e-12, "col {j}: {got} vs {want}");
        }
    }

    #[test]
    fn weighted_sq_is_n_for_a_standardised_column() {
        let d = small();
        let w = d.weights.clone();
        let ws: f64 = w.iter().sum();
        for j in 0..2 {
            let got = d.weighted_sq(j, &w, ws);
            assert!((got - 4.0).abs() < 1e-12, "col {j}: {got}");
        }
    }

    #[test]
    fn axpy_keeps_the_running_weighted_sum_consistent() {
        let d = small();
        let mut r = vec![0.5, -1.0, 2.0, 0.25];
        let mut wr: f64 = r.iter().zip(d.weights.iter()).map(|(a, b)| a * b).sum();
        d.axpy_residual(0, 0.75, &mut r, &mut wr);
        let recomputed: f64 = r.iter().zip(d.weights.iter()).map(|(a, b)| a * b).sum();
        assert!((wr - recomputed).abs() < 1e-12, "{wr} vs {recomputed}");
    }

    #[test]
    fn rejects_inconsistent_csc_arrays() {
        assert!(SparseDesign::new(4, 2, vec![0, 2], vec![0], vec![1.0], None).is_none());
        assert!(SparseDesign::new(4, 1, vec![0, 5], vec![0], vec![1.0], None).is_none());
    }
}
