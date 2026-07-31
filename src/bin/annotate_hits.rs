// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust; the
// external bwa fastmap / gff2bed / bedtools processes are gone.

//! Annotate significant k-mers against reference genomes.
//!
//! Port of `pyseer/kmer_mapping/annotate_hits.py`. The structure is the same:
//! walk the references in order, and for each one try to place the k-mers that
//! nothing has placed yet. A finished reference gets `bwa mem` first and then
//! an exact search; a draft gets the exact search only.
//!
//! What changed is what runs. `bwa fastmap` is an in-process FM-index, and
//! `gff2bed | bedtools intersect | bedtools closest` is a GFF parser and three
//! interval queries. `bwa mem` is still a subprocess — see
//! [`rustyseer::annotate::mem`] for why.

use clap::Parser;
use rayon::prelude::*;
use rustyseer::annotate::fasta::read_fasta;
use rustyseer::annotate::fmindex::{Reference, Search};
use rustyseer::annotate::gff::read_gff;
use rustyseer::annotate::intervals::{Annotation, Hit};
use rustyseer::annotate::local::LocalAligner;
use rustyseer::annotate::mem;
use rustyseer::io::reader::{open, trim_eol};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Parser, Debug)]
#[command(
    name = "annotate_hits",
    version,
    about = "Annotate significant k-mers against reference genomes"
)]
struct Args {
    /// Significant k-mers, the filtered rustyseer output
    kmers: PathBuf,

    /// Reference list: FASTA, GFF, and `ref` or `draft`, tab or space separated
    references: PathBuf,

    /// Output file
    output: PathBuf,

    /// Feature types to annotate against; repeat to add more
    #[arg(long = "feature-type", default_values_t = [String::from("CDS")])]
    feature_type: Vec<String>,

    /// Where the inexact alignment for `ref` entries comes from:
    /// `internal`, `none`, or a path to bwa-mem2
    ///
    /// `internal` is the in-process seed–chain–extend aligner, and the default:
    /// it needs nothing installed, runs several times faster in a third of the
    /// memory, and on both references pyseer ships it produces output identical
    /// to bwa-mem2's, byte for byte.
    ///
    /// Any other value is taken as a `bwa mem`-compatible executable — a name on
    /// `PATH` such as `bwa-mem2`, or an absolute path — and shelled out to, which
    /// is what pyseer itself does. Worth reaching for when a reference is unlike
    /// the two the equivalence was measured on and you would rather have bwa's
    /// own answer than a reimplementation's.
    ///
    /// `none` skips the inexact pass entirely and annotates only exact matches.
    #[arg(long, default_value = "internal", value_name = "internal|none|PATH")]
    aligner: String,

    /// Shortest exact match seeded by --aligner internal (bwa mem's -k)
    ///
    /// The aligner seeds super-maximal exact matches, so this is a floor on
    /// their length rather than a lookup length: bwa's `opt->min_seed_len`, and
    /// it also sets `split_len`, the length above which a match is re-seeded.
    /// The default is 8 because that is what pyseer passes bwa
    /// (`bwa mem -v 1 -k 8`), and matching bwa is what --aligner internal is for.
    #[arg(long, default_value_t = 8)]
    seed_len: usize,

    /// Chains extended per strand for --aligner internal
    #[arg(long, default_value_t = 64)]
    max_chains: usize,

    /// Worker threads (0 = rayon default)
    #[arg(long, default_value_t = 0)]
    cpu: usize,
}

/// One line of the references file.
struct RefEntry {
    fasta: PathBuf,
    gff: PathBuf,
    /// True for a finished genome, which also gets `bwa mem`.
    finished: bool,
}

fn read_references(path: &Path) -> rustyseer::Result<Vec<RefEntry>> {
    let mut rdr = open(path)?;
    let mut line = String::new();
    let mut out = Vec::new();
    let mut lineno = 0usize;
    loop {
        line.clear();
        lineno += 1;
        if rdr.read_line(&mut line).map_err(|e| rustyseer::Error::io(path, e))? == 0 {
            break;
        }
        let l = trim_eol(&line);
        if l.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.len() < 3 {
            return Err(rustyseer::Error::parse(
                path,
                lineno,
                "expected: fasta gff ref|draft",
            ));
        }
        let finished = match f[2] {
            "ref" => true,
            "draft" => false,
            other => {
                eprintln!("Unknown reference type {other} for {}. Assuming draft", f[0]);
                false
            }
        };
        out.push(RefEntry {
            fasta: PathBuf::from(f[0]),
            gff: PathBuf::from(f[1]),
            finished,
        });
    }
    Ok(out)
}

/// A k-mer still looking for a home, with the output line it came from.
struct Pending {
    /// The k-mer itself, column 0.
    seq: Vec<u8>,
    /// The whole input line, reproduced verbatim in the output.
    line: String,
}

/// Render the annotation column for one k-mer's hits.
///
/// `contig:start-end;before;within;after`, comma separated across hits —
/// the layout `annotate_hits.py:180-190` builds.
fn render(ann: &Annotation, hits: &[Hit]) -> String {
    hits.iter()
        .map(|h| {
            let g = ann.annotate(h);
            format!("{};{};{};{}", h.display(), g.before, g.within, g.after)
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn run(args: &Args) -> rustyseer::Result<()> {
    // Before anything is read, so a mistyped `--aligner` is not reported after a
    // minute of indexing.
    let aligner = mem::Aligner::parse(&args.aligner)?;
    if args.cpu > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(args.cpu)
            .build_global()
            .ok();
    }

    let references = read_references(&args.references)?;
    if references.is_empty() {
        return Err(rustyseer::Error::input("No references given"));
    }

    // Read the hits, keeping the header aside.
    let mut rdr = open(&args.kmers)?;
    let mut line = String::new();
    rdr.read_line(&mut line)
        .map_err(|e| rustyseer::Error::io(&args.kmers, e))?; // header
    let mut pending: Vec<Pending> = Vec::new();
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
        let seq = l.split('\t').next().unwrap_or("").as_bytes().to_vec();
        if seq.is_empty() {
            continue;
        }
        pending.push(Pending {
            seq,
            line: l.to_string(),
        });
    }

    let mut out = BufWriter::new(
        std::fs::File::create(&args.output)
            .map_err(|e| rustyseer::Error::io(&args.output, e))?,
    );

    for (i, entry) in references.iter().enumerate() {
        if pending.is_empty() {
            break;
        }
        eprintln!("{} kmers remain", pending.len());
        eprintln!(
            "{} {}",
            if entry.finished {
                "Reference"
            } else {
                "Draft reference"
            },
            i + 1
        );

        let features = read_gff(&entry.gff, &args.feature_type)?;
        if features.is_empty() {
            eprintln!(
                "  no {} features in {}",
                args.feature_type.join("/"),
                entry.gff.display()
            );
        }
        let ann = Annotation::new(features);

        // A finished reference gets the inexact aligner first, then the exact
        // search over whatever it could not place — the two passes pyseer runs
        // (`annotate_hits.py:128-133`).
        if let (true, Some(exe)) = (entry.finished, aligner.exe()) {
            mem::index(exe, &entry.fasta)?;
            let queries: Vec<Vec<u8>> = pending.iter().map(|p| p.seq.clone()).collect();
            let aligned = mem::run(exe, &entry.fasta, &queries, args.cpu)?;
            let mut still: Vec<Pending> = Vec::new();
            for (p, a) in pending.into_iter().zip(aligned) {
                if a.mapped && !a.hits.is_empty() {
                    writeln!(out, "{}\t{}", p.line, render(&ann, &a.hits))?;
                } else {
                    still.push(p);
                }
            }
            pending = still;
            if pending.is_empty() {
                continue;
            }
        }

        let records = read_fasta(&entry.fasta)?;
        let index = Reference::new(&records).ok_or_else(|| {
            rustyseer::Error::input(format!(
                "could not index {}",
                entry.fasta.display()
            ))
        })?;

        if entry.finished && aligner == mem::Aligner::Internal {
            let mut aligner = LocalAligner::new(&index);
            aligner.seeding.min_seed_len = args.seed_len;
            aligner.seeding.max_chains = args.max_chains;
            // The index is the k-mer's position in this pass, which is what
            // `--aligner external` hands the aligner as the FASTA record name
            // and what bwa hashes to break a score tie.
            let found: Vec<Option<String>> = pending
                .par_iter()
                .enumerate()
                .map(|(idx, p)| {
                    let hits = aligner.align_with_id(&p.seq, idx as u64);
                    if hits.is_empty() {
                        None
                    } else {
                        let spans: Vec<Hit> = hits.into_iter().map(|h| h.hit).collect();
                        Some(render(&ann, &spans))
                    }
                })
                .collect();
            let mut still: Vec<Pending> = Vec::new();
            for (p, f) in pending.into_iter().zip(found) {
                match f {
                    Some(a) => writeln!(out, "{}\t{}", p.line, a)?,
                    None => still.push(p),
                }
            }
            pending = still;
            if pending.is_empty() {
                continue;
            }
        }

        // Every k-mer is searched independently against a shared read-only
        // index, so this fans out cleanly. Results are collected in input
        // order, which keeps the output file deterministic.
        let found: Vec<Option<String>> = pending
            .par_iter()
            .map(|p| match index.find(&p.seq) {
                Search::Hits(h) => Some(render(&ann, &h)),
                Search::TooMany => None,
                Search::Absent => None,
            })
            .collect();

        let mut still: Vec<Pending> = Vec::new();
        for (p, f) in pending.into_iter().zip(found) {
            match f {
                Some(annotation) => writeln!(out, "{}\t{}", p.line, annotation)?,
                None => still.push(p),
            }
        }
        pending = still;
    }

    out.flush()?;
    eprintln!("{} kmers remain unannotated", pending.len());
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
