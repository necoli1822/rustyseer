// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Independent implementation from Friedman, Hastie &
// Tibshirani (2010), JSS 33(1) — see `enet/mod.rs` for the licence rationale.

//! K-fold cross-validation over the regularisation path.
//!
//! The path is fitted once on the full data to fix the lambda sequence, then
//! refitted on each training fold and scored on the held-out fold. The penalty
//! with the lowest mean deviance wins.
//!
//! # Fold assignment
//!
//! pyseer lets the reference implementation assign folds at random and does not
//! seed the generator, so its elastic-net output is not reproducible in
//! principle — two runs of the same command can select different variants. It
//! happens to be stable on the small fixtures (six seeds give an identical
//! `lambda_min` and the same two variants), but that is a property of the data,
//! not a guarantee.
//!
//! Folds here are assigned deterministically from a caller-supplied seed, so a
//! rerun reproduces the previous answer. `--lineage-clusters` supplies explicit
//! fold ids in pyseer and does the same job; that path is honoured as-is.

use crate::enet::binomial;
use crate::enet::matrix::SparseDesign;
use crate::enet::path::{self, PathFit};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Gaussian,
    Binomial,
}

/// Result of the cross-validated fit.
#[derive(Debug, Clone)]
pub struct CvFit {
    pub lambdas: Vec<f64>,
    /// Mean held-out deviance per lambda.
    pub cvm: Vec<f64>,
    /// Standard error of that mean.
    pub cvsd: Vec<f64>,
    /// Index of the minimum-deviance lambda.
    pub index_min: usize,
    pub lambda_min: f64,
    /// Full-data fit at `lambda_min`.
    pub intercept: f64,
    pub beta: Vec<f64>,
}

impl CvFit {
    /// Indices of variants with a nonzero coefficient — what pyseer keeps.
    pub fn selected(&self) -> Vec<usize> {
        self.beta
            .iter()
            .enumerate()
            .filter(|(_, b)| **b != 0.0)
            .map(|(i, _)| i)
            .collect()
    }
}

/// Deterministic, *balanced* fold assignment.
///
/// Fold sizes differ by at most one. Hashing each index to a fold independently
/// does not give that: with n = 50 and 10 folds it produced sizes from 1 to 10,
/// and a fold of one sample makes its held-out deviance almost pure noise. The
/// reference implementation partitions evenly, so a round-robin label vector is
/// shuffled instead.
///
/// The shuffle is a deterministic Fisher-Yates driven by a SplitMix64 stream, so
/// the same seed gives the same partition on any platform — unlike pyseer,
/// which leaves this to an unseeded global RNG.
pub fn assign_folds(n: usize, nfolds: usize, seed: u64) -> Vec<usize> {
    let mut folds: Vec<usize> = (0..n).map(|i| i % nfolds).collect();
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for i in (1..n).rev() {
        let j = (next() % (i as u64 + 1)) as usize;
        folds.swap(i, j);
    }
    folds
}

/// Per-observation deviance contribution.
fn deviance(family: Family, y: f64, eta: f64) -> f64 {
    match family {
        // Gaussian deviance is the squared error.
        Family::Gaussian => {
            let r = y - eta;
            r * r
        }
        // Binomial deviance: -2 log-likelihood.
        Family::Binomial => {
            let p = (1.0 / (1.0 + (-eta).exp())).clamp(1e-10, 1.0 - 1e-10);
            -2.0 * (y * p.ln() + (1.0 - y) * (1.0 - p).ln())
        }
    }
}

/// Build a design restricted to `rows`, preserving column structure.
fn subset(x: &SparseDesign, rows: &[usize], keep: &[bool]) -> SparseDesign {
    let mut remap = vec![usize::MAX; x.nrows];
    for (new, &old) in rows.iter().enumerate() {
        remap[old] = new;
    }
    let mut indptr = vec![0usize];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for j in 0..x.ncols {
        let (idx, val) = x.column(j);
        for (&i, &v) in idx.iter().zip(val.iter()) {
            let i = i as usize;
            if keep[i] {
                indices.push(remap[i] as u32);
                values.push(v);
            }
        }
        indptr.push(indices.len());
    }
    let w: Vec<f64> = rows.iter().map(|&i| x.weights[i]).collect();
    SparseDesign::new(rows.len(), x.ncols, indptr, indices, values, Some(&w))
        .expect("subset of a valid design is valid")
}

fn fit_path_family(
    x: &SparseDesign,
    y: &[f64],
    family: Family,
    alpha: f64,
    lambdas: &[f64],
) -> Vec<PathFit> {
    match family {
        Family::Gaussian => path::fit_path_gaussian(x, y, alpha, Some(lambdas)),
        Family::Binomial => binomial::fit_path(x, y, alpha, lambdas)
            .into_iter()
            .zip(lambdas.iter())
            .map(|(f, &l)| {
                let df = f.beta.iter().filter(|b| **b != 0.0).count();
                PathFit {
                    lambda: l,
                    intercept: f.intercept,
                    beta: f.beta,
                    df,
                }
            })
            .collect(),
    }
}

/// Cross-validate over the path.
///
/// `fold_ids` overrides the deterministic assignment (pyseer passes lineage
/// clusters here so folds respect population structure).
pub fn cv_fit(
    x: &SparseDesign,
    y: &[f64],
    family: Family,
    alpha: f64,
    nfolds: usize,
    seed: u64,
    fold_ids: Option<&[usize]>,
) -> Option<CvFit> {
    if x.nrows != y.len() || nfolds < 2 {
        return None;
    }

    // Fix the lambda sequence on the full data so every fold is scored at the
    // same penalties.
    let lambdas = {
        let w_sum: f64 = x.weights.iter().sum();
        match family {
            Family::Gaussian => {
                let ym: f64 =
                    y.iter().zip(x.weights.iter()).map(|(a, b)| a * b).sum::<f64>() / w_sum;
                let yc: Vec<f64> = y.iter().map(|v| v - ym).collect();
                let lmax = path::lambda_max(x, &yc, alpha);
                path::lambda_path(lmax, path::lambda_min_ratio(x.nrows, x.ncols), path::NLAMBDA)
            }
            Family::Binomial => {
                let lmax = binomial::lambda_max(x, y, alpha);
                path::lambda_path(lmax, path::lambda_min_ratio(x.nrows, x.ncols), path::NLAMBDA)
            }
        }
    };
    if lambdas.is_empty() {
        return None;
    }

    let folds = match fold_ids {
        Some(f) if f.len() == x.nrows => f.to_vec(),
        Some(_) => return None,
        None => assign_folds(x.nrows, nfolds, seed),
    };
    let nfolds = folds.iter().copied().max().map_or(0, |m| m + 1).max(2);

    // Each fold is an independent path fit — the expensive part, and trivially
    // parallel. pyseer hands this to a multiprocessing pool.
    let per_fold: Vec<Vec<f64>> = (0..nfolds)
        .into_par_iter()
        .map(|k| {
            let train: Vec<usize> = (0..x.nrows).filter(|&i| folds[i] != k).collect();
            let test: Vec<usize> = (0..x.nrows).filter(|&i| folds[i] == k).collect();
            if train.is_empty() || test.is_empty() {
                return vec![f64::NAN; lambdas.len()];
            }
            let keep_train: Vec<bool> = folds.iter().map(|&f| f != k).collect();
            let xt = subset(x, &train, &keep_train);
            let yt: Vec<f64> = train.iter().map(|&i| y[i]).collect();

            let fits = fit_path_family(&xt, &yt, family, alpha, &lambdas);

            fits.iter()
                .map(|f| {
                    let mut acc = 0.0;
                    let mut wsum = 0.0;
                    for &i in &test {
                        let mut eta = f.intercept;
                        for j in 0..x.ncols {
                            if f.beta[j] != 0.0 {
                                let (idx, val) = x.column(j);
                                // Only the nonzeros of column j touch row i.
                                if let Ok(pos) = idx.binary_search(&(i as u32)) {
                                    eta += f.beta[j] * val[pos];
                                }
                            }
                        }
                        acc += x.weights[i] * deviance(family, y[i], eta);
                        wsum += x.weights[i];
                    }
                    if wsum > 0.0 {
                        acc / wsum
                    } else {
                        f64::NAN
                    }
                })
                .collect()
        })
        .collect();

    // Mean and standard error across folds, per lambda.
    let mut cvm = vec![0.0; lambdas.len()];
    let mut cvsd = vec![0.0; lambdas.len()];
    for l in 0..lambdas.len() {
        let vals: Vec<f64> = per_fold
            .iter()
            .map(|f| f[l])
            .filter(|v| v.is_finite())
            .collect();
        if vals.is_empty() {
            cvm[l] = f64::INFINITY;
            cvsd[l] = f64::NAN;
            continue;
        }
        let m = vals.iter().sum::<f64>() / vals.len() as f64;
        cvm[l] = m;
        cvsd[l] = if vals.len() > 1 {
            let var = vals.iter().map(|v| (v - m) * (v - m)).sum::<f64>()
                / (vals.len() - 1) as f64;
            (var / vals.len() as f64).sqrt()
        } else {
            f64::NAN
        };
    }

    let index_min = cvm
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)?;

    // Full-data fit at the selected penalty.
    let full = fit_path_family(x, y, family, alpha, &lambdas);
    let best = &full[index_min];

    Some(CvFit {
        lambda_min: lambdas[index_min],
        lambdas,
        cvm,
        cvsd,
        index_min,
        intercept: best.intercept,
        beta: best.beta.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn design(cols: &[Vec<f64>]) -> SparseDesign {
        let n = cols[0].len();
        let p = cols.len();
        let mut indptr = vec![0usize];
        let mut indices = Vec::new();
        let mut values = Vec::new();
        for c in cols {
            for (i, &v) in c.iter().enumerate() {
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
    fn folds_are_deterministic_and_balanced() {
        let a = assign_folds(200, 10, 42);
        let b = assign_folds(200, 10, 42);
        assert_eq!(a, b, "same seed must give the same partition");
        let c = assign_folds(200, 10, 43);
        assert_ne!(a, c, "different seeds should differ");
        // Balanced to within one: a fold of one sample would make its
        // held-out deviance almost pure noise.
        for &(n, k) in &[(200usize, 10usize), (50, 10), (7, 3), (10, 10)] {
            let f = assign_folds(n, k, 3);
            let mut counts = vec![0usize; k];
            for &v in &f {
                counts[v] += 1;
            }
            let lo = *counts.iter().min().unwrap();
            let hi = *counts.iter().max().unwrap();
            assert!(hi - lo <= 1, "n={n} k={k} unbalanced: {counts:?}");
        }
    }

    #[test]
    fn deviance_is_zero_for_a_perfect_gaussian_prediction() {
        assert_eq!(deviance(Family::Gaussian, 2.5, 2.5), 0.0);
        assert!(deviance(Family::Gaussian, 2.5, 3.5) > 0.0);
    }

    #[test]
    fn binomial_deviance_rewards_confident_correct_predictions() {
        let good = deviance(Family::Binomial, 1.0, 5.0);
        let bad = deviance(Family::Binomial, 1.0, -5.0);
        assert!(good < bad, "{good} vs {bad}");
        assert!(good > 0.0);
    }

    #[test]
    fn cv_recovers_the_informative_variant() {
        // One column drives y; two are noise. CV should keep the first.
        let n = 120;
        let mut c1 = vec![0.0; n];
        let mut c2 = vec![0.0; n];
        let mut c3 = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            c1[i] = (i % 2) as f64;
            c2[i] = ((i / 7) % 2) as f64;
            c3[i] = ((i / 11) % 2) as f64;
            y[i] = 4.0 * c1[i] + 0.01 * (i % 3) as f64;
        }
        let x = design(&[c1, c2, c3]);
        let fit = cv_fit(&x, &y, Family::Gaussian, 1.0, 5, 7, None).unwrap();
        let sel = fit.selected();
        assert!(sel.contains(&0), "informative variant dropped: {sel:?}");
        assert!(fit.lambda_min > 0.0);
        assert_eq!(fit.cvm.len(), fit.lambdas.len());
    }

    #[test]
    fn explicit_fold_ids_are_honoured() {
        let n = 60;
        let c: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
        let y: Vec<f64> = c.iter().map(|v| 3.0 * v).collect();
        let x = design(&[c]);
        let folds: Vec<usize> = (0..n).map(|i| i % 4).collect();
        let a = cv_fit(&x, &y, Family::Gaussian, 1.0, 4, 0, Some(&folds)).unwrap();
        let b = cv_fit(&x, &y, Family::Gaussian, 1.0, 4, 999, Some(&folds)).unwrap();
        // With folds pinned, the seed must not matter.
        assert_eq!(a.lambda_min, b.lambda_min);
        assert_eq!(a.beta, b.beta);
    }

    #[test]
    fn rejects_malformed_input() {
        let x = design(&[vec![0.0, 1.0, 0.0, 1.0]]);
        assert!(cv_fit(&x, &[1.0, 2.0], Family::Gaussian, 1.0, 5, 0, None).is_none());
        assert!(cv_fit(&x, &[1.0; 4], Family::Gaussian, 1.0, 1, 0, None).is_none());
    }
}
