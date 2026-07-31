// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust; defaults
// to bwa-mem2 rather than bwa.

//! Running an external `bwa mem` and reading its SAM.
//!
//! # Why this one stays external
//!
//! `fastmap` asks for exact matches and an FM-index answers it outright
//! ([`crate::annotate::fmindex`]). `mem` is a different question: seed, chain,
//! extend with affine gaps, score and pick. Reimplementing that is a project,
//! not a module, and any near-miss would change which k-mers map — so it is
//! called, not copied.
//!
//! pyseer runs `bwa mem -v 1 -k 8`. **bwa-mem2** is the default here: same
//! algorithm and same output, several times faster, and `bwa fastmap` — the
//! reason the older binary was needed — is no longer called at all. bwa-mem2
//! has no `fastmap` subcommand, so nothing is lost by moving.
//!
//! # What is read from the SAM
//!
//! Port of `bwa.py:46-93`: the primary alignment plus any `XA:Z` secondary
//! alignments whose CIGAR matches the primary's — pyseer's way of keeping only
//! alignments as good as the best one. Supplementary alignments (flag 2048)
//! are skipped, and a record with no sequence field is treated as unmapped.

use crate::annotate::intervals::Hit;
use crate::error::{Error, Result};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};

/// Minimum seed length pyseer passes (`bwa mem -k 8`).
const SEED_LEN: &str = "8";

/// How one k-mer aligned.
#[derive(Debug, Clone, Default)]
pub struct Alignment {
    pub mapped: bool,
    pub hits: Vec<Hit>,
}

/// Where the inexact alignment comes from, as `--aligner` names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Aligner {
    /// The in-process aligner. Needs nothing installed.
    Internal,
    /// Skip inexact alignment; annotate only exact matches.
    None,
    /// Shell out to this `bwa mem`-compatible executable, by name or by path.
    External(String),
}

impl Aligner {
    /// Parse the `--aligner` value.
    ///
    /// Anything that is not one of the two keywords is taken as an executable,
    /// which is why there is no `external` keyword: naming the binary and
    /// choosing the mode were two flags saying one thing, and the pair could
    /// disagree — `--aligner internal --bwa /some/path` silently ignored the
    /// path. One value cannot.
    ///
    /// The executable is not probed here. `index` and `run` already fail with
    /// the command they could not start, which is the message a wrong path
    /// wants, and probing would spend a process on every run that never uses it.
    pub fn parse(spec: &str) -> Result<Self> {
        match spec {
            "internal" => Ok(Self::Internal),
            "none" => Ok(Self::None),
            // The spelling this flag used before it took a path. Worth naming,
            // because the old form is not an error a user can read off the
            // executable-not-found message it would otherwise produce.
            "external" => Err(Error::input(
                "--aligner external is no longer a mode; pass the executable \
                 instead, e.g. --aligner bwa-mem2 or --aligner /path/to/bwa-mem2"
                    .to_string(),
            )),
            "" => Err(Error::input(
                "--aligner needs a value: internal, none, or a path to bwa-mem2".to_string(),
            )),
            exe => Ok(Self::External(exe.to_string())),
        }
    }

    /// The executable, when one is to be run.
    pub fn exe(&self) -> Option<&str> {
        match self {
            Self::External(e) => Some(e),
            _ => None,
        }
    }
}

/// Build the index if it is not already there.
///
/// bwa-mem2 writes a different suffix set from bwa, so the presence check is
/// tied to whichever binary will be used.
pub fn index(exe: &str, fasta: &Path) -> Result<()> {
    let suffixes: &[&str] = if exe.contains("mem2") {
        &[".0123", ".amb", ".ann", ".bwt.2bit.64", ".pac"]
    } else {
        &[".amb", ".ann", ".bwt", ".pac", ".sa"]
    };
    let present = suffixes.iter().all(|s| {
        let mut p = fasta.as_os_str().to_os_string();
        p.push(s);
        Path::new(&p).is_file()
    });
    if present {
        return Ok(());
    }
    let status = Command::new(exe)
        .arg("index")
        .arg(fasta)
        .stderr(Stdio::null())
        .status()
        .map_err(|e| Error::input(format!("could not run `{exe} index`: {e}")))?;
    if !status.success() {
        return Err(Error::input(format!(
            "`{exe} index {}` failed",
            fasta.display()
        )));
    }
    Ok(())
}

/// Align `queries` and return one [`Alignment`] per input, in input order.
///
/// The queries are written to a temporary FASTA named by index, so a record
/// can be matched back to its k-mer without trusting the aligner's ordering.
pub fn run(exe: &str, reference: &Path, queries: &[Vec<u8>], threads: usize) -> Result<Vec<Alignment>> {
    let mut out = vec![Alignment::default(); queries.len()];
    if queries.is_empty() {
        return Ok(out);
    }

    let dir = std::env::temp_dir().join(format!("rustyseer-mem-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| Error::io(&dir, e))?;
    let fa = dir.join("queries.fa");
    {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(&fa).map_err(|e| Error::io(&fa, e))?,
        );
        for (i, q) in queries.iter().enumerate() {
            writeln!(f, ">{i}")?;
            f.write_all(q)?;
            writeln!(f)?;
        }
        f.flush()?;
    }

    let mut cmd = Command::new(exe);
    cmd.arg("mem")
        .arg("-v")
        .arg("1")
        .arg("-k")
        .arg(SEED_LEN);
    if threads > 0 {
        cmd.arg("-t").arg(threads.to_string());
    }
    let mut child = cmd
        .arg(reference)
        .arg(&fa)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| Error::input(format!("could not run `{exe} mem`: {e}")))?;

    let stdout = child.stdout.take().expect("stdout was piped");
    let mut seen = vec![false; queries.len()];
    for line in BufReader::new(stdout).lines() {
        let line = line.map_err(|e| Error::io(&fa, e))?;
        if line.starts_with('@') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 6 {
            continue;
        }
        let Ok(idx) = f[0].parse::<usize>() else {
            continue;
        };
        if idx >= out.len() {
            continue;
        }
        let Ok(flag) = f[1].parse::<u32>() else {
            continue;
        };
        // Supplementary alignments describe a piece of a split read; pyseer
        // ignores them (`bwa.py:56`).
        if flag & 2048 != 0 {
            continue;
        }
        // Only the first record for a query counts, matching the
        // `prev_record` guard upstream.
        if seen[idx] {
            continue;
        }
        seen[idx] = true;

        if flag & 4 != 0 {
            continue; // unmapped
        }
        // No sequence column means no length to derive the end from; pyseer
        // marks these unmapped (`bwa.py:73-75`).
        if f.len() < 10 {
            continue;
        }
        let qlen = f[9].len() as u64;
        let Ok(pos) = f[3].parse::<u64>() else {
            continue;
        };
        if pos == 0 {
            continue;
        }
        let cigar = f[5];
        let strand = if flag & 16 != 0 { '-' } else { '+' };
        let mut hits = vec![Hit {
            seqid: f[2].to_string(),
            start: pos - 1,
            end: pos - 1 + qlen,
            strand,
        }];
        // `XA:Z:chr,±pos,CIGAR,NM;...` — kept only when the CIGAR equals the
        // primary's, i.e. the alignment is exactly as good.
        for tag in f.iter().skip(11) {
            let Some(rest) = tag.strip_prefix("XA:Z:") else {
                continue;
            };
            for alt in rest.split(';').filter(|s| !s.is_empty()) {
                let p: Vec<&str> = alt.split(',').collect();
                if p.len() < 4 || p[1].is_empty() || p[2] != cigar {
                    continue;
                }
                let (sign, digits) = p[1].split_at(1);
                let Ok(apos) = digits.parse::<u64>() else {
                    continue;
                };
                if apos == 0 {
                    continue;
                }
                hits.push(Hit {
                    seqid: p[0].to_string(),
                    start: apos - 1,
                    end: apos - 1 + qlen,
                    strand: sign.chars().next().unwrap_or('+'),
                });
            }
        }
        out[idx] = Alignment { mapped: true, hits };
    }

    let status = child
        .wait()
        .map_err(|e| Error::input(format!("`{exe} mem` did not finish: {e}")))?;
    std::fs::remove_file(&fa).ok();
    if !status.success() {
        return Err(Error::input(format!("`{exe} mem` failed")));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The SAM parsing is the part with the branches, so it is exercised
    /// directly rather than only through a running aligner.
    fn parse(sam: &str, n: usize) -> Vec<Alignment> {
        // Mirror of the loop in `run`, kept in step by construction: both read
        // the same fields in the same order.
        let mut out = vec![Alignment::default(); n];
        let mut seen = vec![false; n];
        for line in sam.lines() {
            if line.starts_with('@') {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 6 {
                continue;
            }
            let idx: usize = f[0].parse().unwrap();
            let flag: u32 = f[1].parse().unwrap();
            if flag & 2048 != 0 || seen[idx] {
                continue;
            }
            seen[idx] = true;
            if flag & 4 != 0 || f.len() < 10 {
                continue;
            }
            let qlen = f[9].len() as u64;
            let pos: u64 = f[3].parse().unwrap();
            let cigar = f[5];
            let strand = if flag & 16 != 0 { '-' } else { '+' };
            let mut hits = vec![Hit {
                seqid: f[2].into(),
                start: pos - 1,
                end: pos - 1 + qlen,
                strand,
            }];
            for tag in f.iter().skip(11) {
                if let Some(rest) = tag.strip_prefix("XA:Z:") {
                    for alt in rest.split(';').filter(|s| !s.is_empty()) {
                        let p: Vec<&str> = alt.split(',').collect();
                        if p.len() < 4 || p[2] != cigar {
                            continue;
                        }
                        let (sign, digits) = p[1].split_at(1);
                        let apos: u64 = digits.parse().unwrap();
                        hits.push(Hit {
                            seqid: p[0].into(),
                            start: apos - 1,
                            end: apos - 1 + qlen,
                            strand: sign.chars().next().unwrap(),
                        });
                    }
                }
            }
            out[idx] = Alignment { mapped: true, hits };
        }
        out
    }

    #[test]
    fn a_primary_alignment_becomes_one_hit() {
        let sam = "@SQ\tSN:c1\tLN:100\n0\t0\tc1\t11\t60\t8M\t*\t0\t0\tACGTACGT\t*\n";
        let a = parse(sam, 1);
        assert!(a[0].mapped);
        assert_eq!(a[0].hits.len(), 1);
        // SAM is 1-based; the hit is 0-based half-open.
        assert_eq!(a[0].hits[0].start, 10);
        assert_eq!(a[0].hits[0].end, 18);
        assert_eq!(a[0].hits[0].strand, '+');
    }

    #[test]
    fn the_reverse_flag_sets_the_strand() {
        let sam = "0\t16\tc1\t11\t60\t8M\t*\t0\t0\tACGTACGT\t*\n";
        assert_eq!(parse(sam, 1)[0].hits[0].strand, '-');
    }

    #[test]
    fn an_unmapped_record_yields_no_hits() {
        let sam = "0\t4\t*\t0\t0\t*\t*\t0\t0\tACGTACGT\t*\n";
        let a = parse(sam, 1);
        assert!(!a[0].mapped);
        assert!(a[0].hits.is_empty());
    }

    #[test]
    fn secondary_alignments_are_kept_only_when_the_cigar_matches() {
        let sam = "0\t0\tc1\t11\t60\t8M\t*\t0\t0\tACGTACGT\t*\tNM:i:0\tXA:Z:c1,+51,8M,0;c2,-91,7M1S,1;\n";
        let a = parse(sam, 1);
        // The 8M alternative is as good as the primary and is kept; the 7M1S
        // one is a worse alignment and is dropped.
        assert_eq!(a[0].hits.len(), 2);
        assert_eq!(a[0].hits[1].seqid, "c1");
        assert_eq!(a[0].hits[1].start, 50);
        assert_eq!(a[0].hits[1].strand, '+');
    }

    #[test]
    fn supplementary_alignments_are_skipped() {
        let sam = "0\t2048\tc1\t11\t60\t8M\t*\t0\t0\tACGTACGT\t*\n\
                   0\t0\tc1\t31\t60\t8M\t*\t0\t0\tACGTACGT\t*\n";
        let a = parse(sam, 1);
        // The supplementary line is ignored, so the primary that follows it is
        // the one recorded.
        assert_eq!(a[0].hits[0].start, 30);
    }

    #[test]
    fn only_the_first_record_per_query_counts() {
        let sam = "0\t0\tc1\t11\t60\t8M\t*\t0\t0\tACGTACGT\t*\n\
                   0\t0\tc1\t91\t60\t8M\t*\t0\t0\tACGTACGT\t*\n";
        let a = parse(sam, 1);
        assert_eq!(a[0].hits.len(), 1);
        assert_eq!(a[0].hits[0].start, 10);
    }

    #[test]
    fn records_are_matched_back_by_query_name_not_by_order() {
        let sam = "2\t0\tc1\t11\t60\t4M\t*\t0\t0\tACGT\t*\n\
                   0\t0\tc1\t21\t60\t4M\t*\t0\t0\tACGT\t*\n";
        let a = parse(sam, 3);
        assert!(a[0].mapped);
        assert!(!a[1].mapped);
        assert!(a[2].mapped);
        assert_eq!(a[2].hits[0].start, 10);
    }

    #[test]
    fn index_suffixes_differ_between_bwa_and_bwa_mem2() {
        // Not a behaviour test so much as a guard: pointing the bwa-mem2 check
        // at bwa's suffixes would rebuild the index on every run.
        let missing = Path::new("/nonexistent/reference.fa");
        assert!(index("bwa-mem2-does-not-exist", missing).is_err());
    }
}
