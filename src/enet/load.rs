// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! Building the whole-genome variant matrix for the elastic net.
//!
//! Port of `enet.py:load_all_vars` and `enet.py:correlation_filter`. Unlike the
//! fixed-effects scan, which streams one variant at a time, the elastic net
//! needs every variant resident at once — hence the sparse matrix.

use crate::enet::matrix::SparseDesign;
use crate::error::{Error, Result};
use crate::variants::VariantSource;

/// Allele-frequency filter for the elastic-net path.
///
/// **The bounds are exclusive here, unlike the fixed-effects scan.**
/// `enet.py:95` keeps a variant when `af > min_af and af < max_af and
/// missing < max_missing`, while `input.py:608` keeps it when
/// `min_af <= af <= max_af` and `missing <= max_missing`. A variant sitting
/// exactly on `--min-af` is therefore analysed by one model and dropped by the
/// other. Reproduced rather than unified, since either choice changes which
/// variants a real run reports.
#[derive(Debug, Clone, Copy)]
pub struct EnetAfFilter {
    pub min_af: f64,
    pub max_af: f64,
    pub max_missing: f64,
}

impl EnetAfFilter {
    fn keeps(&self, af: f64, missing: f64) -> bool {
        af > self.min_af && af < self.max_af && missing < self.max_missing
    }
}

/// The variant matrix plus the input positions of its columns.
pub struct LoadedVars {
    pub design: SparseDesign,
    /// Index in the input stream of each retained column, so the second pass
    /// can find them again.
    pub var_indices: Vec<usize>,
    /// Total variants read, including rejected ones.
    pub total_read: usize,
}

/// Read every variant into a sparse design.
///
/// Columns are variants, rows are samples.
///
/// # Minor-allele encoding
///
/// A variant carried by more than half the samples is stored *inverted*
/// (`enet.py:96-99`): whichever state is rarer becomes the stored `1`. This is
/// what keeps the matrix sparse for common variants, and it flips the sign of
/// that variant's coefficient relative to the presence/absence encoding the
/// fixed-effects model uses. `flipped` records where that happened.
pub fn load_all_vars<S: VariantSource + ?Sized>(
    source: &mut S,
    nsamples: usize,
    af: &EnetAfFilter,
) -> Result<(LoadedVars, Vec<bool>)> {
    let mut indptr = vec![0usize];
    let mut indices: Vec<u32> = Vec::new();
    let mut values: Vec<f64> = Vec::new();
    let mut var_indices = Vec::new();
    let mut flipped = Vec::new();
    let mut var_idx = 0usize;

    while let Some(slot) = source.next_variant()? {
        if let Some(v) = slot {
            if af.keeps(v.af, v.missing) {
                // Store the rarer state.
                let pres = if v.af > 0.5 { 0.0 } else { 1.0 };
                for (i, &obs) in v.k.iter().enumerate() {
                    if obs == pres {
                        indices.push(i as u32);
                        values.push(1.0);
                    }
                }
                indptr.push(indices.len());
                var_indices.push(var_idx);
                flipped.push(pres == 0.0);
            }
            var_idx += 1;
        }
    }

    if var_indices.is_empty() {
        return Err(Error::input("No variants passed filters"));
    }

    let ncols = var_indices.len();
    let design = SparseDesign::new(nsamples, ncols, indptr, indices, values, None)
        .ok_or_else(|| Error::input("could not build the variant matrix"))?;

    Ok((
        LoadedVars {
            design,
            var_indices,
            total_read: var_idx,
        },
        flipped,
    ))
}

/// Keep variants whose absolute correlation with the phenotype is above the
/// `quantile`-th percentile (`enet.py:correlation_filter`).
///
/// With the default `--cor-filter 0.25` this discards the least-correlated
/// quarter before the expensive path fit.
///
/// Returns the column indices to keep.
pub fn correlation_filter(x: &SparseDesign, y: &[f64], quantile: f64) -> Vec<usize> {
    let n = x.nrows as f64;
    let ybar: f64 = y.iter().sum::<f64>() / n;
    let b: Vec<f64> = y.iter().map(|v| v - ybar).collect();
    let sum_b2: f64 = b.iter().map(|v| v * v).sum();

    let mut cors: Vec<f64> = Vec::with_capacity(x.ncols);
    for j in 0..x.ncols {
        let (idx, val) = x.column(j);
        let sum_k: f64 = val.iter().sum();
        let k_mean = sum_k / n;
        if k_mean == 0.0 {
            // An all-zero column has no correlation to speak of; pyseer records
            // NaN here and it drops out of the comparison below.
            cors.push(f64::NAN);
            continue;
        }
        let kb: f64 = idx
            .iter()
            .zip(val.iter())
            .map(|(&i, &v)| v * b[i as usize])
            .sum();
        let sum_b: f64 = b.iter().sum();
        let ab = kb - k_mean * sum_b;
        let sum_k2: f64 = val.iter().map(|v| v * v).sum();
        let sum_a2 = sum_k2 - 2.0 * k_mean * sum_k + k_mean * k_mean * n;
        let denom = (sum_a2 * sum_b2).sqrt();
        cors.push(if denom > 0.0 { (ab / denom).abs() } else { f64::NAN });
    }

    // Percentile over the finite values, then keep strictly above it.
    let mut finite: Vec<f64> = cors.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return (0..x.ncols).collect();
    }
    finite.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let cutoff = percentile_linear(&finite, quantile * 100.0);

    (0..x.ncols).filter(|&j| cors[j] > cutoff).collect()
}

/// `numpy.percentile` with the default linear interpolation.
fn percentile_linear(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (q / 100.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (pos - lo as f64) * (sorted[hi] - sorted[lo])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn af_bounds_are_exclusive_unlike_the_scan() {
        let f = EnetAfFilter {
            min_af: 0.01,
            max_af: 0.99,
            max_missing: 0.05,
        };
        assert!(!f.keeps(0.01, 0.0), "min_af boundary must be dropped");
        assert!(!f.keeps(0.99, 0.0), "max_af boundary must be dropped");
        assert!(f.keeps(0.011, 0.0));
        assert!(!f.keeps(0.5, 0.05), "max_missing boundary must be dropped");
        assert!(f.keeps(0.5, 0.049));
    }

    #[test]
    fn percentile_matches_numpy_linear_interpolation() {
        let v = vec![1.0, 2.0, 3.0, 4.0];
        // np.percentile([1,2,3,4], 25) == 1.75
        assert!((percentile_linear(&v, 25.0) - 1.75).abs() < 1e-12);
        // np.percentile([1,2,3,4], 50) == 2.5
        assert!((percentile_linear(&v, 50.0) - 2.5).abs() < 1e-12);
        assert!((percentile_linear(&v, 0.0) - 1.0).abs() < 1e-12);
        assert!((percentile_linear(&v, 100.0) - 4.0).abs() < 1e-12);
    }

    #[test]
    fn correlation_filter_keeps_the_associated_variants() {
        // col0 tracks y exactly, col1 is unrelated, col2 is all zero.
        let n = 8;
        let y: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
        let mut indptr = vec![0usize];
        let mut indices: Vec<u32> = Vec::new();
        let mut values: Vec<f64> = Vec::new();
        for i in 0..n {
            if i % 2 == 1 {
                indices.push(i as u32);
                values.push(1.0);
            }
        }
        indptr.push(indices.len());
        for i in 0..n {
            if i < 3 {
                indices.push(i as u32);
                values.push(1.0);
            }
        }
        indptr.push(indices.len());
        indptr.push(indices.len()); // empty column
        let x = SparseDesign::new(n, 3, indptr, indices, values, None).unwrap();

        let keep = correlation_filter(&x, &y, 0.5);
        assert!(keep.contains(&0), "perfectly correlated column dropped: {keep:?}");
        assert!(!keep.contains(&2), "all-zero column kept: {keep:?}");
    }
}
