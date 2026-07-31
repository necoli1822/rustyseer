// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! Lineage effects (`--lineage`).
//!
//! Port of `input.py:load_lineage`, `model.py:fit_lineage_effect` and the
//! lineage set-up in `__main__.py:400-447`.
//!
//! For each variant a logistic regression `k ~ lineages + covariates` is fitted
//! and the lineage with the largest Wald statistic is reported. It answers
//! "which part of the population does this variant track", which is how a hit
//! driven purely by clonal structure is spotted.

use crate::error::{Error, Result};
use crate::io::reader::{open, trim_eol};
use crate::io::samples::SampleIndex;
use crate::model::linalg::Design;
use crate::model::logit;
use std::path::Path;

/// Lineage cluster membership as a binary design.
pub struct Lineages {
    /// One column per lineage, `n` rows.
    pub design: Design,
    /// Lineage labels, in column order.
    pub names: Vec<String>,
}

/// Read a two-column `sample<TAB>lineage` file.
///
/// Duplicated samples keep their first assignment (`input.py:158`, which drops
/// later duplicates rather than erroring — unlike the phenotype loader).
/// Every phenotyped sample must be present.
pub fn load_lineage(path: &Path, samples: &SampleIndex) -> Result<Lineages> {
    let mut rdr = open(path)?;
    let mut line = String::new();
    let mut names = Vec::new();
    let mut labels = Vec::new();
    let mut lineno = 0usize;

    loop {
        line.clear();
        lineno += 1;
        if rdr.read_line(&mut line).map_err(|e| Error::io(path, e))? == 0 {
            break;
        }
        let l = trim_eol(&line);
        if l.trim().is_empty() {
            continue;
        }
        let mut it = l.split_whitespace();
        let s = it
            .next()
            .ok_or_else(|| Error::parse(path, lineno, "missing sample name"))?;
        let lin = it
            .next()
            .ok_or_else(|| Error::parse(path, lineno, "missing lineage label"))?;
        names.push(s.to_string());
        labels.push(lin.to_string());
    }

    let (index, kept) = SampleIndex::from_names_dedup(names);
    let labels: Vec<String> = kept.into_iter().map(|i| labels[i].clone()).collect();

    if !samples.difference(&index).is_empty() {
        return Err(Error::input(
            "All samples with a phenotype must be present in lineage file",
        ));
    }

    // The label set covers the *phenotyped* samples only.
    //
    // `input.py:165` subsets with `lin.loc[p.index.intersection(lin.index)]`
    // before `sorted(set(lin.values))`, so a cluster that appears in the file
    // but not among the analysed samples contributes no column. Taking the
    // labels from the whole file instead adds all-zero columns, which is not
    // merely cosmetic: on the test data it turns 19 lineages into 35, and a
    // 34-column design over 50 samples is saturated enough that the logistic
    // fit stops being invertible and every variant reports `NA`.
    let n = samples.len();
    let mine: Vec<&String> = samples
        .names()
        .iter()
        .map(|s| &labels[index.get(s).expect("checked above")])
        .collect();
    let mut uniq: Vec<String> = mine.iter().map(|s| (*s).clone()).collect();
    uniq.sort();
    uniq.dedup();

    let mut design = Design::zeros(n, uniq.len());
    for (row, label) in mine.iter().enumerate() {
        let col = uniq
            .iter()
            .position(|u| &u == label)
            .expect("label is in uniq");
        design.set(row, col, 1.0);
    }

    Ok(Lineages {
        design,
        names: uniq,
    })
}

/// Which lineage a variant tracks most strongly.
///
/// Port of `model.py:fit_lineage_effect`: fit `k ~ 1 + lineages + covariates`
/// by logistic regression and take `argmax(|beta| / se)` over the lineage
/// columns only, excluding the intercept and the covariates.
///
/// # The caller must drop one lineage column first
///
/// One-hot lineage columns sum to the intercept, so the full design is rank
/// deficient and no coefficient is identified. pyseer removes the lineage least
/// associated with the phenotype before it gets here (`__main__.py:404-418`);
/// [`drop_weakest_lineage`] does the same. Handing back every column is not an
/// error on either side — upstream returns an arbitrary index rather than
/// refusing — so the reduction is the caller's responsibility.
///
/// Returns `None` when the fit fails, which pyseer treats as "no lineage".
pub fn fit_lineage_effect(
    lineages: &Design,
    covariates: &[Vec<f64>],
    k: &[f64],
) -> Option<usize> {
    let n = k.len();
    if lineages.nrows != n {
        return None;
    }
    let ncov = covariates.len();
    let ncols = 1 + lineages.ncols + ncov;
    let mut x = Design::zeros(n, ncols);
    for i in 0..n {
        x.set(i, 0, 1.0);
        for c in 0..lineages.ncols {
            x.set(i, 1 + c, lineages.get(i, c));
        }
        for (c, col) in covariates.iter().enumerate() {
            x.set(i, 1 + lineages.ncols + c, col[i]);
        }
    }

    // Zeros, not the empirical log-odds this crate uses elsewhere.
    //
    // `model.py:188` calls `lineage_mod.fit(method='newton')` without
    // `start_params`, so statsmodels falls back to its documented default of an
    // all-zero vector — unlike `fit_null` and the variant fit, which are both
    // handed a `start_vec` whose intercept is `log(p/(1-p))`. Starting from the
    // log-odds instead sends Newton off on a different trajectory, and with a
    // near-saturated lineage design (35 clusters over 50 samples) it diverges
    // rather than converging.
    let start = vec![0.0; ncols];
    let fit = logit::fit(&x, k, &start).ok()?;

    let mut best = None;
    let mut best_stat = f64::NEG_INFINITY;
    for c in 0..lineages.ncols {
        let idx = 1 + c;
        let se = fit.bse[idx];
        if se <= 0.0 || !se.is_finite() {
            continue;
        }
        let stat = fit.params[idx].abs() / se;
        if stat.is_finite() && stat > best_stat {
            best_stat = stat;
            best = Some(c);
        }
    }
    best
}

/// Drop the lineage least associated with the phenotype.
///
/// The one-hot design is rank deficient once the intercept is included, so one
/// column has to go. pyseer picks the weakest by fitting each lineage on its
/// own against the phenotype and taking the smallest Wald statistic
/// (`__main__.py:404-418`) — lineages are orthogonal, so the single-variable
/// fits agree with the joint one.
///
/// Returns the reduced design, its labels, the index that was dropped, and the
/// Wald statistic of every input lineage — including the dropped one, which
/// `--lineage-file` still reports.
pub fn drop_weakest_lineage(
    lineages: &Design,
    names: &[String],
    phenotype: &[f64],
    covariates: &[Vec<f64>],
    continuous: bool,
) -> Option<LineageReduction> {
    let n = phenotype.len();
    if lineages.nrows != n || lineages.ncols < 2 {
        return None;
    }

    let mut wald = vec![f64::NAN; lineages.ncols];
    let mut weakest = 0usize;
    let mut weakest_stat = f64::INFINITY;
    for c in 0..lineages.ncols {
        let ncols = 2 + covariates.len();
        let mut x = Design::zeros(n, ncols);
        for i in 0..n {
            x.set(i, 0, 1.0);
            x.set(i, 1, lineages.get(i, c));
            for (j, col) in covariates.iter().enumerate() {
                x.set(i, 2 + j, col[i]);
            }
        }
        let stat = if continuous {
            crate::model::ols::fit(&x, phenotype)
                .map(|f| (f.params[1] / f.bse[1]).abs())
        } else {
            let start = logit::start_params(phenotype, ncols);
            logit::fit(&x, phenotype, &start)
                .ok()
                .map(|f| (f.params[1] / f.bse[1]).abs())
        };
        // A lineage whose fit fails is the least useful predictor there is.
        let stat = stat.filter(|v| v.is_finite()).unwrap_or(f64::NEG_INFINITY);
        wald[c] = stat;
        if stat < weakest_stat {
            weakest_stat = stat;
            weakest = c;
        }
    }

    let mut out = Design::zeros(n, lineages.ncols - 1);
    let mut kept_names = Vec::with_capacity(lineages.ncols - 1);
    let mut col = 0usize;
    for c in 0..lineages.ncols {
        if c == weakest {
            continue;
        }
        for i in 0..n {
            out.set(i, col, lineages.get(i, c));
        }
        kept_names.push(names[c].clone());
        col += 1;
    }
    Some(LineageReduction {
        design: out,
        names: kept_names,
        dropped: weakest,
        wald,
    })
}

/// The identifiable lineage design, plus what was removed to get there.
pub struct LineageReduction {
    /// One column per retained lineage.
    pub design: Design,
    /// Labels of the retained columns.
    pub names: Vec<String>,
    /// Index (into the *input* columns) of the lineage used as the reference.
    pub dropped: usize,
    /// Wald statistic per input column, in input order.
    pub wald: Vec<f64>,
}

/// Write the `--lineage-file` table.
///
/// Port of `__main__.py:437-447`: lineages sorted by Wald statistic, most
/// associated first, with a two-sided normal p-value.
///
/// pyseer computes that p-value as `2 * (1 - norm.cdf(wald))`, which underflows
/// to exactly zero past a Wald of about 8.3 and so cannot rank the strongest
/// lineages against each other. The survival function is used instead, for the
/// same reason it is used in the pre-filter.
pub fn write_lineage_file(
    path: &std::path::Path,
    names: &[String],
    wald: &[f64],
) -> Result<()> {
    use statrs::distribution::{ContinuousCDF, Normal};
    use std::io::Write;

    let normal = Normal::new(0.0, 1.0).expect("standard normal is valid");
    let mut order: Vec<usize> = (0..names.len()).collect();
    // Descending by statistic; NaN (a lineage whose fit failed) sorts last.
    order.sort_by(|&a, &b| {
        wald[b]
            .partial_cmp(&wald[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut f = std::io::BufWriter::new(
        std::fs::File::create(path).map_err(|e| Error::io(path, e))?,
    );
    writeln!(f, "lineage\twald_test\tp-value").map_err(|e| Error::io(path, e))?;
    for i in order {
        let w = wald[i];
        let p = if w.is_finite() {
            2.0 * normal.sf(w)
        } else {
            f64::NAN
        };
        writeln!(f, "{}\t{}\t{}", names[i], w, p).map_err(|e| Error::io(path, e))?;
    }
    f.flush().map_err(|e| Error::io(path, e))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples(n: usize) -> SampleIndex {
        SampleIndex::from_names((0..n).map(|i| format!("s{i}")).collect(), "test").unwrap()
    }

    #[test]
    fn design_is_one_hot_and_labels_are_sorted() {
        let dir = std::env::temp_dir().join("rustyseer_lineage_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("lin.txt");
        // Deliberately unsorted labels and a duplicate sample.
        std::fs::write(
            &path,
            "s0\tzeta\ns1\talpha\ns2\tzeta\ns3\tmu\ns1\tomega\n",
        )
        .unwrap();

        let lin = load_lineage(&path, &samples(4)).unwrap();
        assert_eq!(lin.names, vec!["alpha", "mu", "zeta"]);
        // s1 keeps its *first* assignment, alpha, not omega.
        assert_eq!(lin.design.get(1, 0), 1.0);
        assert_eq!(lin.design.get(1, 2), 0.0);
        // Each row is one-hot.
        for r in 0..4 {
            let s: f64 = (0..3).map(|c| lin.design.get(r, c)).sum();
            assert_eq!(s, 1.0, "row {r} is not one-hot");
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn missing_samples_are_rejected() {
        let dir = std::env::temp_dir().join("rustyseer_lineage_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("short.txt");
        std::fs::write(&path, "s0\ta\ns1\tb\n").unwrap();
        assert!(load_lineage(&path, &samples(4)).is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn picks_the_lineage_the_variant_tracks() {
        // Three lineages, but only two columns are passed: with the intercept
        // present the one-hot set is rank deficient, so the caller drops one.
        // Here lineage 2 is the dropped reference and the variant tracks the
        // column that remains at index 1.
        let n = 90;
        let mut lin = Design::zeros(n, 2);
        let mut k = vec![0.0; n];
        for i in 0..n {
            let g = i % 3;
            if g < 2 {
                lin.set(i, g, 1.0);
            }
            if g == 1 {
                k[i] = 1.0;
            }
        }
        // Blur a couple of samples so the fit is not perfectly separable.
        k[1] = 0.0;
        k[0] = 1.0;
        let got = fit_lineage_effect(&lin, &[], &k);
        assert_eq!(got, Some(1), "expected lineage 1, got {got:?}");
    }

    /// A rank-deficient design still produces an answer, as it does upstream —
    /// an arbitrary one, which is why the caller drops a column first.
    #[test]
    fn full_rank_deficient_design_is_not_an_error() {
        // All one-hot columns plus the intercept: unidentifiable.
        let n = 60;
        let mut lin = Design::zeros(n, 3);
        let mut k = vec![0.0; n];
        for i in 0..n {
            lin.set(i, i % 3, 1.0);
            if i % 3 == 1 {
                k[i] = 1.0;
            }
        }
        k[1] = 0.0;
        k[0] = 1.0;
        assert!(fit_lineage_effect(&lin, &[], &k).is_some());
    }

    #[test]
    fn weakest_lineage_is_the_one_dropped() {
        // Lineage 0 tracks the phenotype, lineage 2 does not.
        let n = 90;
        let mut lin = Design::zeros(n, 3);
        let mut y = vec![0.0; n];
        for i in 0..n {
            let g = i % 3;
            lin.set(i, g, 1.0);
            y[i] = if g == 0 { 1.0 } else { 0.0 };
        }
        y[3] = 0.0;
        y[1] = 1.0;
        let names = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let r = drop_weakest_lineage(&lin, &names, &y, &[], false).unwrap();
        assert_eq!(r.design.ncols, 2);
        assert_eq!(r.names.len(), 2);
        assert!(!r.names.contains(&names[r.dropped]));
        // Every input lineage keeps a statistic, including the dropped one, so
        // --lineage-file can report all of them.
        assert_eq!(r.wald.len(), 3);
    }

    #[test]
    fn lineage_file_is_sorted_by_wald() {
        let dir = std::env::temp_dir().join("rustyseer_lineage_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("effects.txt");
        let names = vec!["low".to_string(), "high".to_string(), "mid".to_string()];
        write_lineage_file(&path, &names, &[0.5, 9.0, 3.0]).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let rows: Vec<&str> = text.lines().collect();
        assert_eq!(rows[0], "lineage\twald_test\tp-value");
        assert!(rows[1].starts_with("high\t"), "{}", rows[1]);
        assert!(rows[2].starts_with("mid\t"), "{}", rows[2]);
        assert!(rows[3].starts_with("low\t"), "{}", rows[3]);
        // A Wald of 9 underflows `1 - cdf` to zero; the survival function keeps
        // it, which is the whole point of the divergence.
        let p: f64 = rows[1].split('\t').nth(2).unwrap().parse().unwrap();
        assert!(p > 0.0 && p < 1e-18, "{p}");
        std::fs::remove_file(&path).ok();
    }
}
