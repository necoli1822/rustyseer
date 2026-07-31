// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! Map significant k-mers onto a reference for a Phandango Manhattan plot.
//!
//! Port of `pyseer/kmer_mapping/phandango_plot.py`. One reference, `bwa mem`,
//! and one row per mapped position carrying `-log10(p)`.
//!
//! The header Phandango expects is `SNP BP minLOG10(P) log10(p) r^2`, while the
//! rows carry `contig . start..end log10p 0`. The names do not describe the
//! columns; that is the format Phandango reads, and it is reproduced as-is.

use clap::Parser;
use rayon::prelude::*;
use rustyseer::annotate::fasta::read_fasta;
use rustyseer::annotate::fmindex::Reference;
use rustyseer::annotate::intervals::Hit;
use rustyseer::annotate::local::LocalAligner;
use rustyseer::annotate::mem;
use rustyseer::io::reader::{open, trim_eol};
use std::collections::HashSet;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser, Debug)]
#[command(
    name = "phandango_mapper",
    version,
    about = "Create a Phandango Manhattan plot from k-mer results"
)]
struct Args {
    /// Significant k-mers, the filtered rustyseer output
    kmers: PathBuf,

    /// Reference FASTA
    reference: PathBuf,

    /// Output file
    output: PathBuf,

    /// Where the alignment comes from: `internal` or a path to bwa-mem2
    ///
    /// The same value `annotate_hits` takes, and the same default. pyseer runs
    /// this tool through the same `bwa_iter` it uses for `annotate_hits`
    /// (`phandango_plot.py:86`), so the two agree or disagree together and it
    /// would be a trap for them to be configured differently.
    #[arg(long, default_value = "internal", value_name = "internal|PATH")]
    aligner: String,

    /// Plot the unadjusted p-value instead of the LRT one
    #[arg(long)]
    use_filter_p: bool,

    /// Worker threads passed to the aligner (0 = its default)
    #[arg(long, default_value_t = 0)]
    cpu: usize,
}

/// `str(float)` as Python renders it.
///
/// Both languages print the shortest string that round-trips, so they agree on
/// everything except an integral value: Rust writes `8`, Python `8.0`. The
/// column is read as a number either way, but the files are compared against
/// each other and a spurious difference on every whole-numbered p-value is not
/// worth having.
fn py_float(v: f64) -> String {
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") {
        s
    } else {
        format!("{s}.0")
    }
}

fn run(args: &Args) -> rustyseer::Result<()> {
    // `none` would leave this tool with nothing to plot, so it is not offered.
    let aligner = match mem::Aligner::parse(&args.aligner)? {
        mem::Aligner::None => {
            return Err(rustyseer::Error::input(
                "--aligner none has nothing to plot here; use internal or a path to bwa-mem2",
            ))
        }
        a => a,
    };
    let wanted = if args.use_filter_p {
        "filter-pvalue"
    } else {
        "lrt-pvalue"
    };

    let mut rdr = open(&args.kmers)?;
    let mut line = String::new();
    rdr.read_line(&mut line)
        .map_err(|e| rustyseer::Error::io(&args.kmers, e))?;
    let header: Vec<String> = trim_eol(&line).split('\t').map(|s| s.to_string()).collect();
    let p_idx = header.iter().position(|c| c == wanted).ok_or_else(|| {
        rustyseer::Error::input(format!("Could not find '{wanted}' field in header"))
    })?;
    let lineage_idx = header.iter().position(|c| c == "lineage");

    let mut seqs: Vec<Vec<u8>> = Vec::new();
    let mut pvals: Vec<f64> = Vec::new();
    let mut lineages: Vec<String> = Vec::new();
    loop {
        line.clear();
        if rdr
            .read_line(&mut line)
            .map_err(|e| rustyseer::Error::io(&args.kmers, e))?
            == 0
        {
            break;
        }
        let l = trim_eol(&line);
        if l.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = l.split('\t').collect();
        if f.is_empty() || f[0].is_empty() {
            continue;
        }
        seqs.push(f[0].as_bytes().to_vec());
        pvals.push(f.get(p_idx).and_then(|v| v.parse().ok()).unwrap_or(f64::NAN));
        lineages.push(
            lineage_idx
                .and_then(|i| f.get(i))
                .map(|s| s.to_string())
                .unwrap_or_default(),
        );
    }

    // `mem::Alignment` either way, so everything downstream is unaware of which
    // aligner produced it. The k-mer's index is passed through because bwa breaks
    // a score tie on a hash of the read's ordinal, and `--aligner external` hands
    // it that ordinal as the FASTA record name.
    let aligned = if aligner == mem::Aligner::Internal {
        let records = read_fasta(&args.reference)?;
        let index = Reference::new(&records).ok_or_else(|| {
            rustyseer::Error::input(format!("could not index {}", args.reference.display()))
        })?;
        let aligner = LocalAligner::new(&index);
        if args.cpu > 0 {
            rayon::ThreadPoolBuilder::new()
                .num_threads(args.cpu)
                .build_global()
                .ok();
        }
        seqs.par_iter()
            .enumerate()
            .map(|(i, q)| {
                let hits: Vec<Hit> = aligner
                    .align_with_id(q, i as u64)
                    .into_iter()
                    .map(|h| h.hit)
                    .collect();
                mem::Alignment {
                    mapped: !hits.is_empty(),
                    hits,
                }
            })
            .collect()
    } else {
        let exe = aligner.exe().expect("not Internal, and `none` is refused above");
        mem::index(exe, &args.reference)?;
        mem::run(exe, &args.reference, &seqs, args.cpu)?
    };

    let mut out = BufWriter::new(
        std::fs::File::create(&args.output)
            .map_err(|e| rustyseer::Error::io(&args.output, e))?,
    );
    let lineage_path = args.output.with_extension(format!(
        "{}.lineage",
        args.output
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
    ));
    let mut lin = match lineage_idx {
        Some(_) => Some(BufWriter::new(
            std::fs::File::create(&lineage_path)
                .map_err(|e| rustyseer::Error::io(&lineage_path, e))?,
        )),
        None => None,
    };

    writeln!(out, "SNP\tBP\tminLOG10(P)\tlog10(p)\tr^2")?;
    let mut contigs: HashSet<String> = HashSet::new();
    let mut mapped = 0usize;
    for ((a, &p), lineage) in aligned.iter().zip(pvals.iter()).zip(lineages.iter()) {
        if !a.mapped || !(p > 0.0) {
            continue;
        }
        mapped += 1;
        let log10p = -p.log10();
        for h in &a.hits {
            if contigs.insert(h.seqid.clone()) && contigs.len() > 2 {
                eprintln!("WARNING: New chromosome/contig observed: {}", h.seqid);
                eprintln!(
                    "WARNING: Points will be overplotted - add previous contig length to BP"
                );
            }
            // 1-based inclusive, as the annotation output prints it.
            writeln!(
                out,
                "{}\t.\t{}..{}\t{}\t0",
                h.seqid,
                h.start + 1,
                h.end,
                py_float(log10p)
            )?;
            if let Some(f) = lin.as_mut() {
                writeln!(f, "{lineage}")?;
            }
        }
    }
    out.flush()?;
    if let Some(mut f) = lin {
        f.flush()?;
    }
    eprintln!("Read {} k-mers", seqs.len());
    eprintln!("Mapped {mapped} k-mers");
    Ok(())
}

fn main() -> ExitCode {
    let args = Args::parse();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
