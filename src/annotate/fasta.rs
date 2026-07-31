// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! Minimal multi-record FASTA reader.
//!
//! Only what the annotation step needs: sequence names and their bases. A
//! reference here is one finished genome or a few dozen draft contigs, so the
//! whole file is held in memory — the FM-index built from it is larger anyway.

use crate::error::{Error, Result};
use crate::io::reader::{open, trim_eol};
use std::path::Path;

/// One FASTA record.
#[derive(Debug, Clone)]
pub struct Record {
    /// Name up to the first whitespace, as every aligner reports it.
    pub name: String,
    /// Bases, uppercased; anything outside `ACGT` is left as read.
    pub seq: Vec<u8>,
}

/// Read every record in a (optionally gzipped) FASTA file.
pub fn read_fasta(path: &Path) -> Result<Vec<Record>> {
    let mut rdr = open(path)?;
    let mut line = String::new();
    let mut out: Vec<Record> = Vec::new();
    let mut name: Option<String> = None;
    let mut seq: Vec<u8> = Vec::new();

    loop {
        line.clear();
        if rdr.read_line(&mut line).map_err(|e| Error::io(path, e))? == 0 {
            break;
        }
        let l = trim_eol(&line);
        if let Some(h) = l.strip_prefix('>') {
            if let Some(n) = name.take() {
                out.push(Record {
                    name: n,
                    seq: std::mem::take(&mut seq),
                });
            }
            name = Some(h.split_whitespace().next().unwrap_or("").to_string());
        } else if name.is_some() {
            seq.extend(l.trim().bytes().map(|b| b.to_ascii_uppercase()));
        }
        // Bases before the first header are not part of any record; ignored,
        // which is what every reader does with a leading stray line.
    }
    if let Some(n) = name {
        out.push(Record { name: n, seq });
    }
    if out.is_empty() {
        return Err(Error::input(format!(
            "{} contains no FASTA records",
            path.display()
        )));
    }
    Ok(out)
}

/// Reverse complement, mapping anything non-`ACGT` to `N`.
///
/// The index is built over the forward strand only and queried with both the
/// k-mer and this, which is how a hit gets a strand.
pub fn revcomp(seq: &[u8]) -> Vec<u8> {
    seq.iter()
        .rev()
        .map(|&b| match b {
            b'A' | b'a' => b'T',
            b'C' | b'c' => b'G',
            b'G' | b'g' => b'C',
            b'T' | b't' => b'A',
            _ => b'N',
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmp(name: &str, body: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("rustyseer_fasta_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(body.as_bytes()).unwrap();
        p
    }

    #[test]
    fn reads_multiple_records_and_wrapped_lines() {
        let p = tmp(
            "multi.fa",
            ">contig_1 some description\nACGT\nACGT\n>contig_2\nTTTT\n",
        );
        let r = read_fasta(&p).unwrap();
        assert_eq!(r.len(), 2);
        // The name stops at the first whitespace.
        assert_eq!(r[0].name, "contig_1");
        assert_eq!(r[0].seq, b"ACGTACGT");
        assert_eq!(r[1].name, "contig_2");
        assert_eq!(r[1].seq, b"TTTT");
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn lowercase_is_folded_up() {
        let p = tmp("lower.fa", ">c\nacgtNn\n");
        let r = read_fasta(&p).unwrap();
        assert_eq!(r[0].seq, b"ACGTNN");
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn an_empty_file_is_an_error() {
        let p = tmp("empty.fa", "");
        assert!(read_fasta(&p).is_err());
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn revcomp_is_an_involution_on_acgt() {
        let s = b"ACGTTGCAAT".to_vec();
        assert_eq!(revcomp(&revcomp(&s)), s);
        assert_eq!(revcomp(b"ACGT"), b"ACGT");
        assert_eq!(revcomp(b"AAAC"), b"GTTT");
    }

    #[test]
    fn ambiguity_codes_become_n() {
        // An `N` cannot match a k-mer base, and neither can any other
        // ambiguity code, so collapsing them all is safe and keeps the
        // alphabet at five symbols.
        assert_eq!(revcomp(b"RYKM"), b"NNNN");
    }
}
