// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! CLI for the fixed-effects (SEER) association scan.
//!
//! `--dump` / `--dump-covariates` expose the parsed input instead of running the
//! scan; the input-parity harness under `experiments/input_parity` drives those.

use clap::Parser;
use rustyseer::enet::cv::{cv_fit, CvFit, Family};
use rustyseer::enet::load::{correlation_filter, load_all_vars, EnetAfFilter};
use rustyseer::enet::matrix::SparseDesign;
use rustyseer::io::cache::{CacheReader, CacheWriter};
use rustyseer::io::covariates::load_covariates;
use rustyseer::lmm::likelihood::find_h2;
use rustyseer::lmm::run::{fit_block, LmmContext, LmmInput};
use rustyseer::lmm::spectral::{decompose, Linreg, Spectral};
use rustyseer::io::table::{load_phenotypes, read_table};
use rustyseer::model::cmdscale::{cmdscale, normalise_columns};
use rustyseer::model::lineage::{
    drop_weakest_lineage, fit_lineage_effect, load_lineage, write_lineage_file,
};
use rustyseer::model::linalg::Design;
use rustyseer::model::pattern::hash_pattern;
use rustyseer::model::run::{run, AfFilter};
use rustyseer::model::prefilter::pre_filtering;
use rustyseer::model::seer::{fit_null, fit_variant, strains, SeerContext};
use rustyseer::variants::{
    kmer::KmerSource,
    rtab::RtabSource,
    vcf::{VcfBurdenSource, VcfSource},
    NameOrder, VariantSource,
};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser, Debug)]
#[command(name = "rustyseer", version, about = "Rust port of pyseer")]
struct Args {
    /// Phenotype file (tab separated, sample names in column 1)
    #[arg(long)]
    phenotypes: PathBuf,

    /// Phenotype column name (defaults to the last column)
    #[arg(long)]
    phenotype_column: Option<String>,

    /// Treat the phenotype as continuous even if it looks binary
    #[arg(long)]
    continuous: bool,

    /// k-mer variant file (plain or gzipped)
    #[arg(long, group = "variants")]
    kmers: Option<PathBuf>,

    /// Rtab presence/absence variant file
    #[arg(long, group = "variants")]
    pres: Option<PathBuf>,

    /// VCF variant file
    #[arg(long, group = "variants")]
    vcf: Option<PathBuf>,

    /// Burden region file (VCF only)
    #[arg(long)]
    burden: Option<PathBuf>,

    /// Distance matrix; its columns are used as fixed effects
    #[arg(long)]
    distances: Option<PathBuf>,

    /// Run without population structure correction
    #[arg(long)]
    no_distances: bool,

    /// Number of structure dimensions to retain
    #[arg(long, default_value_t = 10)]
    max_dimensions: usize,

    /// Covariate file
    #[arg(long)]
    covariates: Option<PathBuf>,

    /// Covariate columns to use, e.g. `2q 3`
    #[arg(long, num_args = 1.., value_name = "COL")]
    use_covariates: Option<Vec<String>>,

    #[arg(long, default_value_t = 0.01)]
    min_af: f64,

    #[arg(long, default_value_t = 0.99)]
    max_af: f64,

    #[arg(long, default_value_t = 0.05)]
    max_missing: f64,

    /// Pre-filtering p-value threshold (1 = keep everything, pyseer's default)
    #[arg(long, default_value_t = 1.0)]
    filter_pvalue: f64,

    /// Post-fitting p-value threshold
    #[arg(long, default_value_t = 1.0)]
    lrt_pvalue: f64,

    /// k-mer file is not gzipped
    #[arg(long)]
    uncompressed: bool,

    /// Print the samples carrying and not carrying each variant
    #[arg(long)]
    print_samples: bool,

    /// File to write variant patterns to (for counting unique patterns)
    #[arg(long, value_name = "FILE")]
    output_patterns: Option<PathBuf>,

    /// Prefix for saving the population-structure projection
    #[arg(long, value_name = "PREFIX")]
    save_m: Option<PathBuf>,

    /// Load a previously saved population-structure projection
    #[arg(long, value_name = "FILE")]
    load_m: Option<PathBuf>,

    /// MDS algorithm for --distances
    #[arg(long, default_value = "classic", value_name = "TYPE")]
    mds: String,

    /// Report lineage effects
    #[arg(long)]
    lineage: bool,

    /// Custom clusters to use as lineages
    #[arg(long, value_name = "FILE")]
    lineage_clusters: Option<PathBuf>,

    /// File to write lineage associations to
    #[arg(long, default_value = "lineage_effects.txt", value_name = "FILE")]
    lineage_file: PathBuf,

    /// Fit a linear mixed model (requires --similarity or --load-lmm)
    #[arg(long)]
    lmm: bool,

    /// Kinship / similarity matrix for --lmm
    #[arg(long)]
    similarity: Option<PathBuf>,

    /// Save the LMM eigendecomposition here
    #[arg(long)]
    save_lmm: Option<PathBuf>,

    /// Load a previously saved LMM eigendecomposition
    #[arg(long)]
    load_lmm: Option<PathBuf>,

    /// Whole-genome model instead of the per-variant scan
    #[arg(long, value_name = "MODEL")]
    wg: Option<String>,

    /// Elastic net mixing parameter (0 = ridge, 1 = lasso)
    #[arg(long, default_value_t = 0.0069)]
    alpha: f64,

    /// Cross-validation folds for --wg enet
    #[arg(long, default_value_t = 10)]
    n_folds: usize,

    /// Drop this bottom quantile of variants by phenotype correlation
    #[arg(long, default_value_t = 0.25)]
    cor_filter: f64,

    /// Save the fitted elastic-net model here
    #[arg(long, value_name = "PREFIX")]
    save_model: Option<PathBuf>,

    /// Save cross-validated predictions here
    #[arg(long, value_name = "FILE")]
    save_predictions: Option<PathBuf>,

    /// Save the loaded variant matrix here
    #[arg(long, value_name = "PREFIX")]
    save_vars: Option<PathBuf>,

    /// Load a previously saved variant matrix
    #[arg(long, value_name = "PREFIX")]
    load_vars: Option<PathBuf>,

    /// Downweight samples by lineage size (needs --lineage-clusters)
    #[arg(long)]
    sequence_reweighting: bool,

    /// Seed for cross-validation fold assignment
    #[arg(long, default_value_t = 1)]
    cv_seed: u64,

    /// Also print variants that were filtered out
    #[arg(long)]
    print_filtered: bool,

    /// Worker threads (0 = rayon default)
    #[arg(long, default_value_t = 0)]
    cpu: usize,

    /// Variants handed to each worker at a time
    ///
    /// pyseer spells this `--block_size`; the underscore is kept so an existing
    /// command line transfers unchanged.
    #[arg(long = "block_size", default_value_t = rustyseer::model::run::BLOCK, value_name = "N")]
    block_size: usize,

    /// Saddlepoint-correct the binary score test (rustyseer extension)
    ///
    /// Adds `spa-pvalue` alongside the usual columns rather than replacing
    /// anything, so a single run shows what the correction is worth.
    #[arg(long)]
    spa: bool,

    /// Re-estimate h2 per variant instead of reusing the null's (rustyseer extension)
    #[arg(long)]
    exact_h2: bool,

    /// Dump parsed variants instead of running the scan
    #[arg(long)]
    dump: bool,

    /// Dump the encoded covariate matrix and exit
    #[arg(long)]
    dump_covariates: bool,
}

/// `'%.2E' % Decimal(v)` as Python renders it, which is what pyseer writes.
///
/// Rust's `{:.2E}` gives `1.23E-5`; Python pads the exponent to two digits and
/// always signs it, so `1.23E-05`.
fn e2(v: f64) -> String {
    if v.is_nan() {
        return "NA".to_string();
    }
    let s = format!("{:.2E}", v);
    match s.split_once('E') {
        Some((m, e)) => {
            let (sign, digits) = match e.strip_prefix('-') {
                Some(d) => ("-", d),
                None => ("+", e.trim_start_matches('+')),
            };
            format!("{m}E{sign}{digits:0>2}")
        }
        None => s,
    }
}

/// Open the variant stream the arguments select.
///
/// Factored out because the elastic net reads the file twice: once to build the
/// matrix, once to print the variants the fit kept.
fn open_source(
    args: &Args,
    p: &rustyseer::io::table::Phenotypes,
) -> rustyseer::Result<Box<dyn VariantSource>> {
    // `--uncompressed` is accepted for compatibility but not needed: the reader
    // sniffs the gzip magic bytes, so it handles either form regardless. pyseer
    // needs the flag because `gzip.open` would fail on a plain file.
    let _ = args.uncompressed;
    if let Some(k) = &args.kmers {
        Ok(Box::new(KmerSource::open(k, p.samples.clone(), None)?))
    } else if let Some(r) = &args.pres {
        Ok(Box::new(RtabSource::open(r, p.samples.clone(), None)?))
    } else if let Some(v) = &args.vcf {
        match &args.burden {
            Some(b) => Ok(Box::new(VcfBurdenSource::open(
                v,
                b,
                p.samples.clone(),
                None,
            )?)),
            None => Ok(Box::new(VcfSource::open(v, p.samples.clone(), None)?)),
        }
    } else {
        Err(rustyseer::Error::input(
            "one of --kmers, --pres or --vcf is required",
        ))
    }
}

/// Cross-flag validation, run before anything is read.
///
/// Port of the checks at `__main__.py:257-305`, in the same order and with the
/// same wording, plus the two models rustyseer does not provide. Combinations
/// that cannot be honoured are refused here rather than silently ignored: a run
/// that accepts an argument and drops it looks like it did what was asked.
fn validate(args: &Args) -> rustyseer::Result<()> {
    let wg = args.wg.is_some();
    if args.lmm && wg {
        return Err(rustyseer::Error::input(
            "Choose only one alternative model. Either --lmm, --wg or neither",
        ));
    }
    if args.max_dimensions < 1 {
        return Err(rustyseer::Error::input(
            "Minimum number of dimensions after MDS is 1",
        ));
    }
    if args.burden.is_some() && args.vcf.is_none() {
        return Err(rustyseer::Error::input(
            "Burden test can only be performed with VCF input",
        ));
    }
    if args.lmm && args.similarity.is_none() && args.load_lmm.is_none() {
        return Err(rustyseer::Error::input(
            "Must provide a similarity matrix or lmm cache for random effects",
        ));
    }

    let has_m = args.distances.is_some() || args.load_m.is_some();
    let has_k = args.similarity.is_some() || args.load_lmm.is_some();
    if !args.no_distances {
        if (args.lmm && has_m && !args.lineage) || (!args.lmm && has_k) {
            return Err(rustyseer::Error::input(
                "Must use distance matrix with fixed effects, or similarity matrix \
                 with random effects. Unless performing a lineage analysis with \
                 random effects",
            ));
        }
        if args.lmm && !has_m && args.lineage {
            return Err(rustyseer::Error::input(
                "Must also provide a distance matrix to report lineage effects",
            ));
        }
        if !args.lmm && !wg && !has_m {
            return Err(rustyseer::Error::input(
                "Option --no-distances must be used when no distance matrix is provided",
            ));
        }
    } else {
        if !args.lmm && !wg && args.lineage_clusters.is_none() && args.lineage {
            return Err(rustyseer::Error::input(
                "Must provide a lineage clusters file when --no-distances and \
                 --lineage are used together in fixed-effects mode",
            ));
        }
        if has_m {
            return Err(rustyseer::Error::input(
                "Cannot use --no-distances with --distances or --load-m",
            ));
        }
        if args.lmm {
            return Err(rustyseer::Error::input("Cannot use --no-distances with --lmm"));
        }
    }

    if wg && args.sequence_reweighting && (args.lineage_clusters.is_none() || args.lineage) {
        return Err(rustyseer::Error::input(
            "Using sequence reweighting requires clusters to weight with. Provide \
             these with --lineage-clusters. Incompatible with --lineage",
        ));
    }
    if wg && args.output_patterns.is_some() {
        return Err(rustyseer::Error::input(
            "Whole genome model does not produce patterns. Re-run without --output-patterns",
        ));
    }
    if args.block_size < 1 {
        return Err(rustyseer::Error::input("Block size must be at least 1"));
    }

    // Two additions of rustyseer's own. Both are refused where they have no
    // meaning rather than quietly doing nothing.
    if args.spa {
        if args.continuous {
            return Err(rustyseer::Error::input(
                "--spa is a correction to the binary score test and needs a binary phenotype",
            ));
        }
        if wg {
            return Err(rustyseer::Error::input(
                "--spa applies to the per-variant scan, not to --wg",
            ));
        }
        if args.lmm {
            // SAIGE pairs the saddlepoint with a logistic *mixed* null, whose
            // fitted probabilities carry the kinship. This LMM has a linear
            // null, so the only probabilities available here would come from a
            // logistic fit that ignores relatedness — which is the thing the
            // mixed model was brought in to handle. Refusing beats shipping a
            // correction built on the wrong null.
            return Err(rustyseer::Error::input(
                "--spa needs a logistic null; it is not available with --lmm, whose null is linear",
            ));
        }
    }
    if args.exact_h2 && !args.lmm {
        return Err(rustyseer::Error::input(
            "--exact-h2 re-estimates the mixed model's variance component and needs --lmm",
        ));
    }

    // Models with no reproducible implementation here. Both are refused rather
    // than approximated: `rf` is scikit-learn's random forest and `blup` needs
    // a mixed-model solver over the full kinship, and neither would match.
    if let Some(m) = &args.wg {
        if m != "enet" {
            return Err(rustyseer::Error::input(format!(
                "--wg {m} is not implemented; only 'enet' is available"
            )));
        }
    }
    Ok(())
}

/// The lineage predictors a run reports effects against.
struct LineageSet {
    /// One column per lineage; identifiable alongside an intercept.
    design: Design,
    /// Labels in column order.
    names: Vec<String>,
    /// Whether per-variant effects are actually fitted.
    ///
    /// `--lineage-clusters` alone makes the column appear — pyseer keys that on
    /// `lineage_dict is not None` (`utils.py:95`) — but only `--lineage` fits
    /// anything, so without it every row reads `NA`.
    fit: bool,
}

/// Set up `--lineage`, writing `--lineage-file` on the way.
///
/// Port of `__main__.py:400-447`. There are two sources of lineages and they
/// behave differently:
///
/// * with `--lineage-clusters`, the one-hot cluster design. It sums to the
///   intercept, so the lineage least associated with the phenotype is dropped
///   to make the fit identifiable.
/// * without, the MDS components themselves, already orthogonal, ranked by
///   their slopes in the null model that has just been fitted.
///
/// `--lineage-clusters` on its own still produces a `LineageSet`, with `fit`
/// false: the output carries a lineage column of `NA`, which is what upstream
/// prints because it keys the column on the cluster labels having been loaded.
///
/// Returns `None` when neither flag was given.
fn build_lineage(
    args: &Args,
    p: &rustyseer::io::table::Phenotypes,
    c_cols: &[Vec<f64>],
    m_cols: &[Vec<f64>],
    continuous: bool,
    null: Option<&rustyseer::model::seer::NullFit>,
) -> rustyseer::Result<Option<LineageSet>> {
    if !args.lineage {
        // The column, but nothing fitted into it.
        return match &args.lineage_clusters {
            Some(path) => {
                let lin = load_lineage(path, &p.samples)?;
                eprintln!("Read {} lineages", lin.names.len());
                Ok(Some(LineageSet {
                    design: lin.design,
                    names: lin.names,
                    fit: false,
                }))
            }
            None => Ok(None),
        };
    }

    let set = match &args.lineage_clusters {
        Some(path) => {
            let lin = load_lineage(path, &p.samples)?;
            eprintln!("Read {} lineages", lin.names.len());
            let r = drop_weakest_lineage(&lin.design, &lin.names, &p.values, c_cols, continuous)
                .ok_or_else(|| {
                    rustyseer::Error::input("Could not fit lineage null model, exiting")
                })?;
            eprintln!("Dropped lineage {} as the reference", lin.names[r.dropped]);
            // The dropped lineage is still reported: it has an effect, it just
            // cannot be a free column.
            write_lineage_file(&args.lineage_file, &lin.names, &r.wald)?;
            LineageSet {
                design: r.design,
                names: r.names,
                fit: true,
            }
        }
        None => {
            let null = null.ok_or_else(|| {
                rustyseer::Error::input("Could not fit null model, exiting")
            })?;
            let names: Vec<String> = (1..=m_cols.len()).map(|i| format!("MDS{i}")).collect();
            // Null design is `[1, m..., c...]`, so the MDS slopes start at 1.
            let wald: Vec<f64> = (0..m_cols.len())
                .map(|i| match (null.params.get(i + 1), null.bse.get(i + 1)) {
                    (Some(&b), Some(&se)) if se > 0.0 => (b / se).abs(),
                    _ => f64::NAN,
                })
                .collect();
            write_lineage_file(&args.lineage_file, &names, &wald)?;

            let n = p.len();
            let mut design = Design::zeros(n, m_cols.len());
            for (c, col) in m_cols.iter().enumerate() {
                for i in 0..n {
                    design.set(i, c, col[i]);
                }
            }
            LineageSet {
                design,
                names,
                fit: true,
            }
        }
    };

    eprintln!("Writing lineage effects to {}", args.lineage_file.display());
    Ok(Some(set))
}

fn run_main(args: &Args) -> rustyseer::Result<()> {
    validate(args)?;
    if args.cpu > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(args.cpu)
            .build_global()
            .ok();
    }

    let p = load_phenotypes(&args.phenotypes, args.phenotype_column.as_deref())?;
    let continuous = args.continuous || !p.looks_binary();

    let cov = match &args.covariates {
        Some(path) => load_covariates(path, args.use_covariates.as_deref(), &p.samples)?,
        None => Default::default(),
    };

    if args.dump_covariates {
        println!("{}", cov.names.join("\t"));
        for r in 0..cov.nrows {
            let row: Vec<String> = (0..cov.ncols())
                .map(|c| format!("{:.6}", cov.get(r, c)))
                .collect();
            println!("{}", row.join("\t"));
        }
        return Ok(());
    }

    let mut source = open_source(args, &p)?;

    if args.dump {
        eprintln!("Read {} phenotypes", p.len());
        let order = NameOrder::new(&p.samples);
        let mut total = 0usize;
        let mut skipped = 0usize;
        while let Some(slot) = source.next_variant()? {
            match slot {
                None => skipped += 1,
                Some(v) => {
                    total += 1;
                    println!(
                        "{}\t{:.6}\t{:.6}\t{}",
                        v.name,
                        v.af,
                        v.missing,
                        v.kstrains(&order, &p.samples).join(",")
                    );
                }
            }
        }
        eprintln!("Read {total} variants ({skipped} skipped)");
        return Ok(());
    }

    eprintln!(
        "Read {} phenotypes ({})",
        p.len(),
        if continuous { "continuous" } else { "binary" }
    );

    let c_cols: Vec<Vec<f64>> = (0..cov.ncols())
        .map(|j| (0..cov.nrows).map(|i| cov.get(i, j)).collect())
        .collect();
    if !c_cols.is_empty() {
        eprintln!("Using {} covariate columns", c_cols.len());
    }

    // A whole-genome run given a distance matrix still fits the fixed-effects
    // model for the variants the net selected, so that the printed rows carry a
    // p-value rather than just a slope (`__main__.py:334-336`, `enet_seer`).
    let enet_seer = args.wg.is_some() && (args.distances.is_some() || args.load_m.is_some());
    // Population structure and the null model are only needed by the paths that
    // regress the phenotype on it: fixed effects always, the whole-genome model
    // when it is also reporting SEER statistics, and any run that ranks MDS
    // components as lineages (`__main__.py:339`).
    let need_structure =
        (args.lineage && args.lineage_clusters.is_none()) || enet_seer || !(args.lmm || args.wg.is_some());

    // Population structure, projected out of the distance matrix by MDS.
    let m_cols: Vec<Vec<f64>> = if !need_structure || args.no_distances {
        Vec::new()
    } else if let Some(path) = &args.load_m {
        // Saved projection: samples x components, with the sample order stored
        // alongside so it can be reindexed onto the phenotype.
        let cache = CacheReader::open(path)?;
        let names = cache.strings("samples")?;
        let vals = cache.f64_vec("m")?;
        let shape = cache
            .shape("m")
            .ok_or_else(|| rustyseer::Error::Cache("cache has no m".into()))?;
        if shape.len() != 2 || shape[0] != names.len() {
            return Err(rustyseer::Error::Cache("malformed projection cache".into()));
        }
        let ncomp = args.max_dimensions.min(shape[1]);
        eprintln!(
            "Loaded projection with dimension ({}, {})",
            shape[0], shape[1]
        );
        let pos: std::collections::HashMap<&str, usize> =
            names.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
        (0..ncomp)
            .map(|j| {
                p.samples
                    .names()
                    .iter()
                    .map(|n| pos.get(n.as_str()).map_or(f64::NAN, |&i| vals[i * shape[1] + j]))
                    .collect()
            })
            .collect()
    } else {
        // `validate` has already established that a matrix is present whenever
        // this branch is reachable.
        match &args.distances {
        None => Vec::new(),
        Some(path) => {
            if args.mds != "classic" {
                return Err(rustyseer::Error::input(format!(
                    "--mds {} is not implemented; only 'classic' is available. \
                     The metric and non-metric variants are scikit-learn's \
                     iterative SMACOF, whose output depends on its own random \
                     initialisation and would not reproduce.",
                    args.mds
                )));
            }
            let t = read_table(path, "Structure file", false)?;
            eprintln!(
                "Structure matrix has dimension ({}, {})",
                t.nrows(),
                t.ncols()
            );

            // pyseer intersects on rows *and* columns before running MDS, so
            // the projection is computed on the analysed samples only
            // (`input.py:98-99`).
            let by_row = p.samples.intersection(&t.index);
            let keep: Vec<String> = by_row
                .into_iter()
                .filter(|n| t.columns.iter().any(|c| c == n))
                .collect();
            if keep.is_empty() {
                return Err(rustyseer::Error::input(
                    "None of the phenotyped samples were found in population structure matrix",
                ));
            }

            let k = keep.len();
            let mut d = vec![0.0f64; k * k];
            for (i, ri) in keep.iter().enumerate() {
                let row = t.index.get(ri).expect("in intersection");
                for (j, cj) in keep.iter().enumerate() {
                    let col = t.column(cj).expect("in intersection");
                    d[i * k + j] = t.get(row, col);
                }
            }

            let mut mds = cmdscale(&d, k)
                .ok_or_else(|| rustyseer::Error::input("MDS failed on the distance matrix"))?;
            normalise_columns(&mut mds.coords);

            let ncomp = args.max_dimensions.min(mds.coords.len());
            if args.max_dimensions > mds.coords.len() {
                eprintln!(
                    "Population MDS scaling restricted to {} dimensions instead of requested {}",
                    mds.coords.len(),
                    args.max_dimensions
                );
            }
            eprintln!("Analysing {k} samples found in both phenotype and structure matrix");

            // Reindex the projection onto phenotype order.
            let pos: std::collections::HashMap<&str, usize> = keep
                .iter()
                .enumerate()
                .map(|(i, n)| (n.as_str(), i))
                .collect();
            (0..ncomp)
                .map(|j| {
                    p.samples
                        .names()
                        .iter()
                        .map(|n| pos.get(n.as_str()).map_or(f64::NAN, |&i| mds.coords[j][i]))
                        .collect()
                })
                .collect()
        }
        }
    };

    if let Some(path) = &args.save_m {
        let ncomp = m_cols.len();
        let mut flat = Vec::with_capacity(p.len() * ncomp);
        for i in 0..p.len() {
            for c in m_cols.iter() {
                flat.push(c[i]);
            }
        }
        let mut w = CacheWriter::new();
        w.strings("samples", p.samples.names())?;
        w.f64("m", &[p.len(), ncomp], &flat)?;
        w.write(path)?;
        eprintln!("Saved projection to {}", path.display());
    }

    let mut ctx = SeerContext {
        p: &p.values,
        m: &m_cols,
        c: &c_cols,
        continuous,
        pret: args.filter_pvalue,
        lrtt: args.lrt_pvalue,
        null_llf: f64::NAN,
        null_firth: f64::NAN,
    };

    // Firth's null is only wanted where a Firth fallback can happen: binary
    // fixed effects, including the whole-genome run's SEER pass.
    let null = if need_structure {
        let n = fit_null(&ctx, !continuous && !args.lmm)
            .ok_or_else(|| rustyseer::Error::input("Could not fit null model, exiting"))?;
        ctx.null_llf = n.llf;
        ctx.null_firth = n.firth_llf;
        Some(n)
    } else {
        None
    };

    let lineage = build_lineage(args, &p, &c_cols, &m_cols, continuous, null.as_ref())?;

    if args.lmm {
        return run_lmm(args, &p, &cov, &mut *source, continuous, lineage.as_ref(), &c_cols);
    }

    if args.wg.is_some() {
        return run_enet(
            args,
            &p,
            &cov,
            &ctx,
            enet_seer,
            lineage.as_ref(),
            &mut *source,
            continuous,
        );
    }

    let af = AfFilter {
        min_af: args.min_af,
        max_af: args.max_af,
        max_missing: args.max_missing,
    };

    // Saddlepoint test (`--spa`). The null is the same logistic fit the scan
    // already made; only its fitted probabilities are new, so this costs one
    // pass over the null design.
    let spa = if args.spa {
        let null = null
            .as_ref()
            .filter(|n| !n.params.is_empty())
            .ok_or_else(|| {
                rustyseer::Error::input(
                    "--spa needs the null logistic fit, which did not converge",
                )
            })?;
        let x = ctx.null_design();
        let mu: Vec<f64> = (0..p.len())
            .map(|i| {
                let eta: f64 = (0..x.ncols).map(|c| x.get(i, c) * null.params[c]).sum();
                1.0 / (1.0 + (-eta).exp())
            })
            .collect();
        Some(
            rustyseer::model::spa::SpaNull::new(x, p.values.clone(), mu).ok_or_else(|| {
                rustyseer::Error::input("--spa: the null design is degenerate")
            })?,
        )
    } else {
        None
    };

    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let mut header = vec![
        "variant".to_string(),
        "af".into(),
        "filter-pvalue".into(),
        "lrt-pvalue".into(),
        "beta".into(),
        "beta-std-err".into(),
        "intercept".into(),
    ];
    for i in 1..=m_cols.len() {
        header.push(format!("PC{i}"));
    }
    // pyseer emits the covariate column names verbatim, with no prefix
    // (`__main__.py:503`, `header += [x for x in cov.columns]`).
    for name in &cov.names {
        header.push(name.clone());
    }
    if spa.is_some() {
        header.push("spa-pvalue".into());
        header.push("score-z".into());
    }
    if lineage.is_some() {
        header.push("lineage".into());
    }
    if args.print_samples {
        header.push("k-samples".into());
        header.push("nk-samples".into());
    }
    header.push("notes".into());
    writeln!(out, "{}", header.join("\t"))?;

    let ncols_after_intercept = m_cols.len() + c_cols.len();
    let print_filtered = args.print_filtered;
    let print_samples = args.print_samples;
    let order = NameOrder::new(&p.samples);
    let mut patterns = match &args.output_patterns {
        Some(path) => Some(BufWriter::new(
            std::fs::File::create(path).map_err(|e| rustyseer::Error::io(path, e))?,
        )),
        None => None,
    };
    let need_k = patterns.is_some() || print_samples || lineage.is_some() || spa.is_some();
    let stats = run(&mut *source, &ctx, &af, need_k, |batch| {
        for r in batch {
            // Patterns are written for every *tested* variant, before the
            // p-value filter: the Bonferroni denominator counts tests, not hits.
            if let Some(w) = patterns.as_mut() {
                if !r.prefilter {
                    let _ = writeln!(w, "{}", hash_pattern(&r.k));
                }
            }
            // pyseer only emits pre-filtered / filtered rows under
            // --print-filtered (`__main__.py:574-589`).
            if (r.prefilter || r.filter) && !print_filtered {
                continue;
            }
            let mut row = vec![r.variant.clone(), e2(r.af)];
            if r.prefilter {
                // pyseer emits the columns it has and leaves the rest empty.
                row.push(e2(r.prep));
                for _ in 0..(4 + ncols_after_intercept) {
                    row.push(String::new());
                }
            } else {
                row.push(e2(r.prep));
                row.push(e2(r.pvalue));
                row.push(e2(r.kbeta));
                row.push(e2(r.bse));
                row.push(e2(r.intercept));
                for b in &r.betas {
                    row.push(e2(*b));
                }
            }
            if let Some(s) = &spa {
                if r.prefilter {
                    row.push("NA".into());
                    row.push("NA".into());
                } else {
                    let t = s.test(&r.k);
                    row.push(e2(t.pvalue));
                    row.push(format!("{:.4}", t.z));
                }
            }
            if let Some(lin) = &lineage {
                let label = if r.prefilter || !lin.fit {
                    "NA".to_string()
                } else {
                    match fit_lineage_effect(&lin.design, &c_cols, &r.k) {
                        Some(i) => lin.names[i].clone(),
                        None => "NA".to_string(),
                    }
                };
                row.push(label);
            }
            if print_samples {
                row.push(r.kstrains(&order, &p.samples).join(","));
                row.push(r.nkstrains(&order, &p.samples).join(","));
            }
            row.push(r.notes_string());
            let _ = writeln!(out, "{}", row.join("\t"));
        }
    })?;

    out.flush()?;
    eprintln!(
        "{} variants: {} passed, {} pre-filtered, {} filtered ({} skipped)",
        stats.total, stats.passed, stats.prefiltered, stats.filtered, stats.skipped
    );
    Ok(())
}

/// Whole-genome elastic net (`--wg enet`).
///
/// Two passes over the variant file: the first builds the sparse matrix and
/// fits, the second re-reads it to print the variants the model kept. pyseer
/// does the same, because holding every variant's sample labels in memory is
/// not affordable at k-mer scale.
fn run_enet(
    args: &Args,
    p: &rustyseer::io::table::Phenotypes,
    cov: &rustyseer::io::covariates::Covariates,
    ctx: &SeerContext,
    enet_seer: bool,
    lineage: Option<&LineageSet>,
    source: &mut dyn VariantSource,
    continuous: bool,
) -> rustyseer::Result<()> {
    let af = EnetAfFilter {
        min_af: args.min_af,
        max_af: args.max_af,
        max_missing: args.max_missing,
    };
    // The variant matrix is the expensive part of a whole-genome run, so it can
    // be cached. pyseer splits this across a `.npz` and a `.pkl`; one
    // safetensors file carries both halves here.
    let (loaded, flipped) = match &args.load_vars {
        Some(path) => {
            let cache = CacheReader::open(path)?;
            let names = cache.strings("samples")?;
            if names != p.samples.names() {
                return Err(rustyseer::Error::input(
                    "Sample set in the variant cache differs from the phenotype file",
                ));
            }
            let indptr: Vec<usize> = cache.i64_vec("indptr")?.into_iter().map(|v| v as usize).collect();
            let indices: Vec<u32> = cache.i64_vec("indices")?.into_iter().map(|v| v as u32).collect();
            let values = cache.f64_vec("values")?;
            let var_indices: Vec<usize> =
                cache.i64_vec("var_indices")?.into_iter().map(|v| v as usize).collect();
            let flipped: Vec<bool> =
                cache.i64_vec("flipped")?.into_iter().map(|v| v != 0).collect();
            let total_read = cache
                .meta("total_read")
                .and_then(|v| v.parse().ok())
                .unwrap_or(var_indices.len());
            let ncols = var_indices.len();
            let design = SparseDesign::new(p.len(), ncols, indptr, indices, values, None)
                .ok_or_else(|| rustyseer::Error::Cache("malformed variant cache".into()))?;
            eprintln!("Loaded {ncols} variants from cache");
            (
                rustyseer::enet::load::LoadedVars {
                    design,
                    var_indices,
                    total_read,
                },
                flipped,
            )
        }
        None => {
            let r = load_all_vars(source, p.len(), &af)?;
            eprintln!(
                "Loaded {} variants of {} read",
                r.0.var_indices.len(),
                r.0.total_read
            );
            r
        }
    };

    if let Some(path) = &args.save_vars {
        let x = &loaded.design;
        let mut indptr: Vec<i64> = Vec::with_capacity(x.ncols + 1);
        let mut indices: Vec<i64> = Vec::new();
        let mut values: Vec<f64> = Vec::new();
        indptr.push(0);
        for j in 0..x.ncols {
            let (idx, val) = x.column(j);
            indices.extend(idx.iter().map(|&v| v as i64));
            values.extend_from_slice(val);
            indptr.push(indices.len() as i64);
        }
        let vi: Vec<i64> = loaded.var_indices.iter().map(|&v| v as i64).collect();
        let fl: Vec<i64> = flipped.iter().map(|&b| b as i64).collect();
        let mut w = CacheWriter::new();
        w.meta("total_read", loaded.total_read.to_string());
        w.strings("samples", p.samples.names())?;
        w.i64("indptr", &[indptr.len()], &indptr)?;
        w.i64("indices", &[indices.len()], &indices)?;
        w.f64("values", &[values.len()], &values)?;
        w.i64("var_indices", &[vi.len()], &vi)?;
        w.i64("flipped", &[fl.len()], &fl)?;
        w.write(path)?;
        eprintln!("Saved variants to {}", path.display());
    }

    let keep: Vec<usize> = if args.cor_filter > 0.0 {
        let k = correlation_filter(&loaded.design, &p.values, args.cor_filter);
        eprintln!("Correlation filter kept {} variants", k.len());
        k
    } else {
        (0..loaded.design.ncols).collect()
    };
    if keep.is_empty() {
        return Err(rustyseer::Error::input(
            "No variants passed the correlation filter",
        ));
    }

    // Lineage-aware folds and weights. pyseer uses the cluster assignment both
    // as the fold id — so a fold is a whole lineage, not a random slice — and,
    // under --sequence-reweighting, to downweight big lineages so they cannot
    // dominate the fit (`__main__.py:650-659`).
    let clusters = match &args.lineage_clusters {
        Some(path) => Some(load_lineage(path, &p.samples)?),
        None => None,
    };
    let (fold_ids, weights) = match &clusters {
        Some(lin) => {
            let mut ids = vec![0usize; p.len()];
            let mut counts = vec![0usize; lin.names.len()];
            for (i, id) in ids.iter_mut().enumerate() {
                for c in 0..lin.design.ncols {
                    if lin.design.get(i, c) != 0.0 {
                        *id = c;
                        counts[c] += 1;
                        break;
                    }
                }
            }
            let w = if args.sequence_reweighting {
                eprintln!("Reweighting samples by lineage size");
                // `lineage_clusters @ (1/clus_totals)`: one over the size of the
                // sample's own cluster, since the design is one-hot.
                Some(
                    ids.iter()
                        .map(|&c| 1.0 / counts[c].max(1) as f64)
                        .collect::<Vec<f64>>(),
                )
            } else {
                None
            };
            eprintln!("Using {} lineages as cross-validation folds", lin.names.len());
            (Some(ids), w)
        }
        None => (None, None),
    };

    // Covariates join the design ahead of the variants and are penalised with
    // them, exactly as `enet.py:174` hstacks them. Their coefficients therefore
    // occupy the first columns of the fit.
    let ncov = cov.ncols();
    let sub = subset_columns(&loaded.design, &keep, cov, weights.as_deref())
        .ok_or_else(|| rustyseer::Error::input("could not build the elastic net design"))?;

    let family = if continuous {
        Family::Gaussian
    } else {
        Family::Binomial
    };

    eprintln!("Fitting elastic net to top {} variants", keep.len());
    let fit = cv_fit(
        &sub,
        &p.values,
        family,
        args.alpha,
        args.n_folds,
        args.cv_seed,
        fold_ids.as_deref(),
    )
    .ok_or_else(|| rustyseer::Error::input("cross-validation failed"))?;
    eprintln!(
        "Best penalty (lambda) from cross-validation: {}",
        e2(fit.lambda_min)
    );
    if !continuous {
        eprintln!(
            "Best model deviance from cross-validation: {:.3} ± {}",
            fit.cvm[fit.index_min],
            e2(fit.cvsd[fit.index_min])
        );
    }

    // In-sample predictions at the chosen penalty, and the R^2 they give.
    let predictions = predict(&sub, &fit, continuous);
    let r2 = r_squared(&p.values, &predictions);
    eprintln!("Best R^2 from cross-validation: {r2:.3}");
    if let (Some(ids), Some(lin)) = (fold_ids.as_deref(), clusters.as_ref()) {
        eprintln!("Predictions within each lineage");
        write_fold_predictions(&p.values, &predictions, ids, &lin.names, continuous);
    }
    if let Some(path) = &args.save_predictions {
        eprintln!("Writing predictions to {}", path.display());
        write_predictions(
            path,
            p,
            &predictions,
            fold_ids.as_deref(),
            clusters.as_ref().map(|l| l.names.as_slice()),
        )?;
    }

    // Map fitted columns back to positions in the input stream. Covariates own
    // the leading columns, so variant `i` of the filtered set is column
    // `ncov + i` (`enet.py:470`).
    let mut wanted: Vec<(usize, f64)> = Vec::new();
    for (col, &b) in fit.beta.iter().enumerate().skip(ncov) {
        if b != 0.0 {
            let orig = keep[col - ncov];
            // Minor-allele encoding stored some variants inverted; report the
            // coefficient on the presence/absence scale the user supplied.
            let beta = if flipped[orig] { -b } else { b };
            wanted.push((loaded.var_indices[orig], beta));
        }
    }
    wanted.sort_by_key(|w| w.0);
    eprintln!("Elastic net selected {} variants", wanted.len());

    for (c, name) in cov.names.iter().enumerate() {
        let b = fit.beta[c];
        if b != 0.0 {
            eprintln!("Kept covariate '{}', slope: {}", name, e2(b));
        }
    }

    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut header: Vec<String> = vec![
        "variant".into(),
        "af".into(),
        "filter-pvalue".into(),
        "lrt-pvalue".into(),
        "beta".into(),
    ];
    if lineage.is_some() {
        header.push("lineage".into());
    }
    if args.print_samples {
        header.push("k-samples".into());
        header.push("nk-samples".into());
    }
    header.push("notes".into());
    writeln!(out, "{}", header.join("\t"))?;

    eprintln!("Finding and printing selected variants");
    let order = NameOrder::new(&p.samples);
    // `pred_model` for --save-model: the intercept, the kept covariates keyed by
    // their mean, and each selected variant keyed by its allele frequency.
    let mut model_vars: Vec<(String, f64, f64)> = Vec::new();

    let mut source2 = open_source(args, p)?;
    let mut idx = 0usize;
    let mut w = 0usize;
    while w < wanted.len() {
        let Some(slot) = source2.next_variant()? else {
            break;
        };
        let Some(v) = slot else { continue };
        if idx == wanted[w].0 {
            let mut row = vec![v.name.clone(), e2(v.af)];
            let notes;
            if enet_seer {
                // With a distance matrix in hand the selected variants get the
                // full fixed-effects fit, so the row carries a p-value rather
                // than only a slope (`enet.py:494-501`).
                let r = fit_variant(ctx, &v.name, &v.k, v.af, false);
                row.push(e2(r.prep));
                row.push(e2(r.pvalue));
                notes = r.notes_string();
            } else {
                let pf = pre_filtering(&p.values, &v.k, continuous);
                row.push(e2(pf.p));
                row.push("NA".into());
                notes = if pf.bad_chisq {
                    "bad-chisq".to_string()
                } else {
                    String::new()
                };
            }
            row.push(e2(wanted[w].1));
            if let Some(lin) = lineage {
                row.push(if lin.fit {
                    match fit_lineage_effect(&lin.design, ctx.c, &v.k) {
                        Some(i) => lin.names[i].clone(),
                        None => "NA".to_string(),
                    }
                } else {
                    "NA".to_string()
                });
            }
            if args.print_samples {
                row.push(strains(&v.k, &order, &p.samples, true).join(","));
                row.push(strains(&v.k, &order, &p.samples, false).join(","));
            }
            row.push(notes);
            writeln!(out, "{}", row.join("\t"))?;
            model_vars.push((v.name.clone(), v.af, wanted[w].1));
            w += 1;
        }
        idx += 1;
    }
    out.flush()?;

    if let Some(path) = &args.save_model {
        save_model(path, continuous, fit.intercept, cov, &fit.beta, &model_vars)?;
        eprintln!("Saved enet model as {}", path.display());
    }
    Ok(())
}

/// In-sample prediction at the fitted penalty.
///
/// For a continuous phenotype this is the linear predictor; for a binary one it
/// is the predicted class, which is what `cvglmnetPredict(ptype='class')`
/// returns and what the reported R^2 is computed against (`enet.py:238-242`).
fn predict(x: &SparseDesign, fit: &CvFit, continuous: bool) -> Vec<f64> {
    let mut eta = vec![fit.intercept; x.nrows];
    for (col, &b) in fit.beta.iter().enumerate() {
        if b == 0.0 {
            continue;
        }
        let (idx, val) = x.column(col);
        for (&i, &v) in idx.iter().zip(val.iter()) {
            eta[i as usize] += b * v;
        }
    }
    if continuous {
        eta
    } else {
        // Class label at the 0.5 probability boundary, i.e. the sign of eta.
        eta.iter().map(|&e| if e > 0.0 { 1.0 } else { 0.0 }).collect()
    }
}

/// `1 - SSerr/SStot`, or NaN for a constant response.
fn r_squared(y: &[f64], pred: &[f64]) -> f64 {
    let n = y.len() as f64;
    let mean = y.iter().sum::<f64>() / n;
    let sstot: f64 = y.iter().map(|v| (v - mean).powi(2)).sum();
    if sstot == 0.0 {
        return f64::NAN;
    }
    let sserr: f64 = y.iter().zip(pred).map(|(a, b)| (a - b).powi(2)).sum();
    1.0 - sserr / sstot
}

/// Per-fold prediction quality, as `enet.py:write_lineage_predictions` reports it.
fn write_fold_predictions(
    y: &[f64],
    pred: &[f64],
    fold_ids: &[usize],
    names: &[String],
    continuous: bool,
) {
    let mut head = String::from("Lineage\tSize\tR2");
    if !continuous {
        head.push_str("\tTP\tTN\tFP\tFN");
    }
    eprintln!("{head}");
    for (f, name) in names.iter().enumerate() {
        let rows: Vec<usize> = (0..y.len()).filter(|&i| fold_ids[i] == f).collect();
        if rows.is_empty() {
            continue;
        }
        let yt: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
        let yp: Vec<f64> = rows.iter().map(|&i| pred[i]).collect();
        let r2 = r_squared(&yt, &yp);
        let mut line = format!("{name}\t{}\t{r2:.3}", rows.len());
        if !continuous {
            let (mut tp, mut tn, mut fp, mut fna) = (0usize, 0usize, 0usize, 0usize);
            for (t, q) in yt.iter().zip(yp.iter()) {
                match (*t != 0.0, *q != 0.0) {
                    (true, true) => tp += 1,
                    (false, false) => tn += 1,
                    (false, true) => fp += 1,
                    (true, false) => fna += 1,
                }
            }
            line.push_str(&format!("\t{tp}\t{tn}\t{fp}\t{fna}"));
        }
        eprintln!("{line}");
    }
}

/// Write `--save-predictions`.
///
/// Column layout follows `enet.py:write_predictions`: the lineage and fold id
/// appear only when clusters were supplied.
fn write_predictions(
    path: &std::path::Path,
    p: &rustyseer::io::table::Phenotypes,
    pred: &[f64],
    fold_ids: Option<&[usize]>,
    names: Option<&[String]>,
) -> rustyseer::Result<()> {
    let mut f = BufWriter::new(
        std::fs::File::create(path).map_err(|e| rustyseer::Error::io(path, e))?,
    );
    let with_folds = fold_ids.is_some() && names.is_some();
    let mut header = vec!["sample"];
    if with_folds {
        header.push("lineage");
        header.push("fold_id");
    }
    header.push("true_value");
    header.push("predicted_value");
    writeln!(f, "{}", header.join("\t"))?;

    for i in 0..p.len() {
        let mut row = vec![p.samples.name(i).to_string()];
        if let (Some(ids), Some(nm)) = (fold_ids, names) {
            row.push(nm[ids[i]].clone());
            row.push(ids[i].to_string());
        }
        row.push(p.values[i].to_string());
        row.push(pred[i].to_string());
        writeln!(f, "{}", row.join("\t"))?;
    }
    f.flush()?;
    Ok(())
}

/// Write `--save-model`.
///
/// pyseer pickles a `{name: (reference_value, slope)}` dict plus the
/// continuous flag, so that `pyseer_predict` can score new samples. A pickle
/// cannot be read without Python, so the same content goes out as JSON: it is
/// a handful of named scalars, not a numeric block, and JSON keeps it legible
/// and portable. The `reference_value` is the covariate's mean or the variant's
/// allele frequency, which prediction uses to impute a value it cannot observe.
fn save_model(
    path: &std::path::Path,
    continuous: bool,
    intercept: f64,
    cov: &rustyseer::io::covariates::Covariates,
    beta: &[f64],
    variants: &[(String, f64, f64)],
) -> rustyseer::Result<()> {
    let mut entries: Vec<String> = Vec::new();
    let esc = |s: &str| serde_json::to_string(s).expect("string is serialisable");
    for (c, name) in cov.names.iter().enumerate() {
        if beta[c] == 0.0 {
            continue;
        }
        let mean: f64 = (0..cov.nrows).map(|i| cov.get(i, c)).sum::<f64>() / cov.nrows as f64;
        entries.push(format!(
            "    {}: {{\"reference\": {}, \"beta\": {}}}",
            esc(name),
            j(mean),
            j(beta[c])
        ));
    }
    for (name, af, b) in variants {
        entries.push(format!(
            "    {}: {{\"reference\": {}, \"beta\": {}}}",
            esc(name),
            j(*af),
            j(*b)
        ));
    }

    let body = format!(
        "{{\n  \"continuous\": {continuous},\n  \"intercept\": {},\n  \"terms\": {{\n{}\n  }}\n}}\n",
        j(intercept),
        entries.join(",\n")
    );
    std::fs::write(path, body).map_err(|e| rustyseer::Error::io(path, e))?;
    Ok(())
}

/// A finite `f64` as JSON, with non-finite values spelled out as strings —
/// JSON has no NaN literal and a silent `null` would read as "no coefficient".
fn j(v: f64) -> String {
    if v.is_finite() {
        let s = format!("{v}");
        // `1e30` is valid JSON but `inf` is not; a plain Display is enough here.
        s
    } else {
        format!("\"{v}\"")
    }
}

/// Build the elastic net design: covariate columns first, then the variants
/// `keep` selects, all sharing `weights`.
///
/// Returns `None` if the weights cannot be applied.
fn subset_columns(
    x: &SparseDesign,
    keep: &[usize],
    cov: &rustyseer::io::covariates::Covariates,
    weights: Option<&[f64]>,
) -> Option<SparseDesign> {
    let mut indptr = vec![0usize];
    let mut indices: Vec<u32> = Vec::new();
    let mut values: Vec<f64> = Vec::new();
    // Covariates are dense, so every row is a nonzero unless it happens to be
    // exactly zero; storing them sparsely keeps one matrix type.
    for c in 0..cov.ncols() {
        for i in 0..cov.nrows {
            let v = cov.get(i, c);
            if v != 0.0 {
                indices.push(i as u32);
                values.push(v);
            }
        }
        indptr.push(indices.len());
    }
    for &j in keep {
        let (idx, val) = x.column(j);
        indices.extend_from_slice(idx);
        values.extend_from_slice(val);
        indptr.push(indices.len());
    }
    SparseDesign::new(
        x.nrows,
        cov.ncols() + keep.len(),
        indptr,
        indices,
        values,
        weights,
    )
}

/// Linear mixed model scan (`--lmm`).
fn run_lmm(
    args: &Args,
    p: &rustyseer::io::table::Phenotypes,
    cov: &rustyseer::io::covariates::Covariates,
    source: &mut dyn VariantSource,
    continuous: bool,
    lineage: Option<&LineageSet>,
    c_cols: &[Vec<f64>],
) -> rustyseer::Result<()> {
    // Covariate design: the supplied columns plus an intercept, matching
    // pyseer's `np.c_[cov.values, ones]` (`lmm.py:54`) — intercept last.
    let n = p.len();
    let d = cov.ncols() + 1;
    let mut covar = Design::zeros(n, d);
    for i in 0..n {
        for c in 0..cov.ncols() {
            covar.set(i, c, cov.get(i, c));
        }
        covar.set(i, d - 1, 1.0);
    }

    let (spectral, h2) = match &args.load_lmm {
        Some(path) => {
            let cache = CacheReader::open(path)?;
            let s = cache.f64_vec("S")?;
            let u = cache.f64_vec("U")?;
            let h2: f64 = cache
                .meta("h2")
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| rustyseer::Error::Cache("cache has no h2".into()))?;
            let shape = cache
                .shape("U")
                .ok_or_else(|| rustyseer::Error::Cache("cache has no U".into()))?;
            if shape.len() != 2 || shape[0] != n {
                return Err(rustyseer::Error::input(
                    "Phenotype different length from cache file",
                ));
            }
            let k = shape[1];
            let mut um = faer::Mat::<f64>::zeros(n, k);
            for i in 0..n {
                for j in 0..k {
                    um[(i, j)] = u[i * k + j];
                }
            }
            eprintln!("Loaded LMM cache (rank {k}, h2 {h2:.6})");
            (
                Spectral {
                    s,
                    u: um,
                    n,
                    // The covariates come from this run's arguments, not from
                    // the cache: pyseer rebuilds `lmm_cov(X=covar, ...)` and
                    // only overwrites `U`/`S` (`lmm.py:66-70`), so a cache made
                    // without covariates is reused with them.
                    d,
                    linreg: Linreg::new(&covar).ok_or_else(|| {
                        rustyseer::Error::input("covariate matrix could not be inverted")
                    })?,
                },
                h2,
            )
        }
        None => {
            let path = args.similarity.as_ref().ok_or_else(|| {
                rustyseer::Error::input(
                    "Must provide a similarity matrix or lmm cache for random effects",
                )
            })?;
            let t = read_table(path, "Similarity matrix", false)?;
            eprintln!(
                "Similarity matrix has dimension ({}, {})",
                t.nrows(),
                t.ncols()
            );
            let missing = n - p.samples.intersection(&t.index).len();
            if missing > 0 {
                return Err(rustyseer::Error::input(format!(
                    "{missing} of {n} phenotyped samples are missing from the similarity matrix"
                )));
            }
            eprintln!("Analysing {n} samples found in both phenotype and similarity matrix");

            // Reindex onto phenotype order.
            let mut k = vec![0.0f64; n * n];
            for (i, ri) in p.samples.names().iter().enumerate() {
                let row = t.index.get(ri).expect("checked above");
                for (j, cj) in p.samples.names().iter().enumerate() {
                    let col = t
                        .column(cj)
                        .ok_or_else(|| rustyseer::Error::input(format!("{cj} missing as a column")))?;
                    k[i * n + j] = t.get(row, col);
                }
            }

            // pyseer rescales K so its diagonal averages 1 (`lmm.py:110-114`);
            // without it `h2` is not comparable between runs.
            let trace: f64 = (0..n).map(|i| k[i * n + i]).sum();
            if !(trace > 0.0) || !trace.is_finite() {
                return Err(rustyseer::Error::input(
                    "Invalid similarity matrix. Did you use --calc-C?",
                ));
            }
            let factor = n as f64 / trace;
            if (factor - 1.0).abs() > 1e-15 {
                for v in k.iter_mut() {
                    *v *= factor;
                }
            }

            let sp = decompose(&k, n, &covar).ok_or_else(|| {
                rustyseer::Error::input("eigendecomposition of the similarity matrix failed")
            })?;
            let uy = sp.rotate(&p.values);
            let null = find_h2(&sp, &uy, 10);
            eprintln!("h2 = {:.6}", null.h2);
            (sp, null.h2)
        }
    };

    if let Some(path) = &args.save_lmm {
        let k = spectral.rank();
        let mut flat = Vec::with_capacity(n * k);
        for i in 0..n {
            for j in 0..k {
                flat.push(spectral.u[(i, j)]);
            }
        }
        let mut w = CacheWriter::new();
        w.meta("h2", format!("{h2}"));
        w.f64("S", &[k], &spectral.s)?;
        w.f64("U", &[n, k], &flat)?;
        w.write(path)?;
        eprintln!("Saved LMM cache to {}", path.display());
    }

    let uy = spectral.rotate(&p.values);
    let ctx = LmmContext {
        spectral: &spectral,
        uy: &uy,
        p: &p.values,
        h2,
        continuous,
        pret: args.filter_pvalue,
        lrtt: args.lrt_pvalue,
        exact_h2: args.exact_h2,
    };

    let af = AfFilter {
        min_af: args.min_af,
        max_af: args.max_af,
        max_missing: args.max_missing,
    };

    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut header: Vec<String> = vec![
        "variant".into(),
        "af".into(),
        "filter-pvalue".into(),
        "lrt-pvalue".into(),
        "beta".into(),
        "beta-std-err".into(),
        "variant_h2".into(),
    ];
    if args.exact_h2 {
        header.push("h2".into());
    }
    if lineage.is_some() {
        header.push("lineage".into());
    }
    if args.print_samples {
        header.push("k-samples".into());
        header.push("nk-samples".into());
    }
    header.push("notes".into());
    writeln!(out, "{}", header.join("\t"))?;

    let print_filtered = args.print_filtered;
    let print_samples = args.print_samples;
    let order = NameOrder::new(&p.samples);
    let mut patterns = match &args.output_patterns {
        Some(path) => Some(BufWriter::new(
            std::fs::File::create(path).map_err(|e| rustyseer::Error::io(path, e))?,
        )),
        None => None,
    };
    let mut block: Vec<LmmInput> = Vec::with_capacity(args.block_size);
    let mut total = 0usize;
    let mut passed = 0usize;
    let mut prefiltered = 0usize;
    let mut filtered = 0usize;

    let mut flush = |block: &mut Vec<LmmInput>,
                     out: &mut BufWriter<std::io::StdoutLock>|
     -> rustyseer::Result<()> {
        if block.is_empty() {
            return Ok(());
        }
        let rows = fit_block(&ctx, block);
        for r in rows {
            total += 1;
            if r.prefilter {
                prefiltered += 1;
            } else if r.filter {
                filtered += 1;
            } else {
                passed += 1;
            }
            // Patterns cover every tested variant, filtered or not — the
            // Bonferroni denominator counts tests.
            if let Some(w) = patterns.as_mut() {
                if !r.prefilter {
                    writeln!(w, "{}", hash_pattern(&block[r.index].k))?;
                }
            }
            if (r.prefilter || r.filter) && !print_filtered {
                continue;
            }
            let mut row = vec![r.variant.clone(), e2(r.af), e2(r.prep)];
            if r.prefilter {
                for _ in 0..4 {
                    row.push(String::new());
                }
            } else {
                row.push(e2(r.pvalue));
                row.push(e2(r.kbeta));
                row.push(e2(r.bse));
                row.push(e2(r.variant_h2));
            }
            if args.exact_h2 {
                row.push(if r.prefilter {
                    String::new()
                } else {
                    format!("{:.4}", r.h2_used)
                });
            }
            if let Some(lin) = lineage {
                // Upstream reuses the `k` left over from the pre-filter loop
                // here (`lmm.py:211`), so every fitted variant in a block gets
                // the last variant's lineage. Each variant is fitted with its
                // own `k` instead.
                let label = if r.prefilter || !lin.fit {
                    "NA".to_string()
                } else {
                    match fit_lineage_effect(&lin.design, c_cols, &block[r.index].k) {
                        Some(i) => lin.names[i].clone(),
                        None => "NA".to_string(),
                    }
                };
                row.push(label);
            }
            if print_samples {
                let k = &block[r.index].k;
                row.push(strains(k, &order, &p.samples, true).join(","));
                row.push(strains(k, &order, &p.samples, false).join(","));
            }
            row.push(r.notes_string());
            writeln!(out, "{}", row.join("\t"))?;
        }
        block.clear();
        Ok(())
    };

    while let Some(slot) = source.next_variant()? {
        let Some(v) = slot else { continue };
        let af_filtered = v.af < af.min_af || v.af > af.max_af || v.missing > af.max_missing;
        block.push(LmmInput {
            name: v.name,
            k: v.k,
            af: v.af,
            af_filtered,
        });
        if block.len() >= args.block_size {
            flush(&mut block, &mut out)?;
        }
    }
    flush(&mut block, &mut out)?;

    out.flush()?;
    eprintln!("{total} variants: {passed} passed, {prefiltered} pre-filtered, {filtered} filtered");
    Ok(())
}

fn main() -> ExitCode {
    let args = Args::parse();
    match run_main(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
