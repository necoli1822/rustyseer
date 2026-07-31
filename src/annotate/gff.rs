// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust; replaces
// the `gff2bed` + `pybedtools` pipeline with an in-process parser.

//! GFF3 feature parser.
//!
//! pyseer shells out to `gff2bed` (bedops) and hands the result to
//! `pybedtools`, which needs bedtools on `PATH`. Both are replaced here: the
//! only thing the annotation step reads from a GFF is the interval, the strand
//! and a display name, and that does not justify two external tools.
//!
//! # Coordinates
//!
//! GFF is 1-based inclusive. Everything downstream of this module is 0-based
//! half-open, which is the convention interval arithmetic wants, so the
//! conversion happens once, here.
//!
//! # The name
//!
//! `extract_genes` in `annotate_hits.py` takes the `gene=` attribute if there
//! is one, else the first `ID=`, else the empty string. Reproduced, including
//! the preference order — the annotation column is read by humans and changing
//! which of the two wins would silently rename genes.
//!
//! Values are unquoted: this file's own test data writes `ID="FM211187.2"`,
//! and carrying the quotes through into the output would be an artefact of the
//! writer rather than the annotation.

use crate::error::{Error, Result};
use crate::io::reader::{open, trim_eol};
use std::path::Path;

/// One annotated feature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Feature {
    pub seqid: String,
    /// 0-based, inclusive.
    pub start: u64,
    /// 0-based, exclusive.
    pub end: u64,
    pub strand: char,
    /// `gene=`, else `ID=`, else empty.
    pub name: String,
    /// Column 3, e.g. `CDS`.
    pub kind: String,
}

/// Read a GFF3 file, keeping only the requested feature types.
///
/// Parsing stops at `##FASTA`, which the reference GFFs in pyseer's own test
/// data use to append the sequence to the annotation.
pub fn read_gff(path: &Path, keep: &[String]) -> Result<Vec<Feature>> {
    let mut rdr = open(path)?;
    let mut line = String::new();
    let mut out = Vec::new();
    let mut lineno = 0usize;

    loop {
        line.clear();
        lineno += 1;
        if rdr.read_line(&mut line).map_err(|e| Error::io(path, e))? == 0 {
            break;
        }
        let l = trim_eol(&line);
        if l.starts_with("##FASTA") {
            break;
        }
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 8 {
            // Short lines are skipped rather than fatal: real GFFs collected
            // from several tools routinely carry stray rows, and refusing the
            // whole file over one would be worse than ignoring it.
            continue;
        }
        let kind = f[2];
        if !keep.iter().any(|k| k == kind) {
            continue;
        }
        let start: u64 = f[3]
            .parse()
            .map_err(|_| Error::parse(path, lineno, format!("bad start {:?}", f[3])))?;
        let end: u64 = f[4]
            .parse()
            .map_err(|_| Error::parse(path, lineno, format!("bad end {:?}", f[4])))?;
        if start == 0 || end < start {
            return Err(Error::parse(
                path,
                lineno,
                format!("invalid interval {start}-{end}"),
            ));
        }
        let strand = f[6].chars().next().unwrap_or('.');
        let attrs = f.get(8).copied().unwrap_or("");
        out.push(Feature {
            seqid: f[0].to_string(),
            start: start - 1,
            end,
            strand,
            name: display_name(attrs),
            kind: kind.to_string(),
        });
    }
    Ok(out)
}

/// `gene=` if present, else the first `ID=`, else empty.
fn display_name(attrs: &str) -> String {
    let mut id: Option<&str> = None;
    for tag in attrs.split(';') {
        let Some((key, value)) = tag.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let value = unquote(value.trim());
        if key == "gene" {
            return value.to_string();
        }
        if key == "ID" && id.is_none() {
            id = Some(value);
        }
    }
    id.unwrap_or("").to_string()
}

fn unquote(s: &str) -> &str {
    s.strip_prefix('"')
        .and_then(|t| t.strip_suffix('"'))
        .unwrap_or(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmp(name: &str, body: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("rustyseer_gff_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        std::fs::File::create(&p)
            .unwrap()
            .write_all(body.as_bytes())
            .unwrap();
        p
    }

    const SAMPLE: &str = "\
##gff-version 3
##sequence-region FM211187 1 2221315
FM211187\tEMBL\tdatabank_entry\t1\t2221315\t0.000\t+\t.\tID=\"FM211187.1\";organism=\"S. pneumoniae\"
FM211187\tEMBL\tCDS\t186\t1547\t0.000\t+\t0\tID=\"FM211187.2\";gene=\"dnaA\";locus_tag=\"SPN23F00010\"
FM211187\tEMBL\tCDS\t1717\t2853\t0.000\t-\t0\tID=\"FM211187.4\";locus_tag=\"SPN23F00020\"
FM211187\tEMBL\ttRNA\t3000\t3100\t0.000\t+\t.\tID=\"t1\"
##FASTA
>FM211187
ACGTACGTACGT
";

    #[test]
    fn keeps_only_the_requested_types() {
        let p = tmp("s.gff", SAMPLE);
        let f = read_gff(&p, &["CDS".to_string()]).unwrap();
        assert_eq!(f.len(), 2);
        assert!(f.iter().all(|x| x.kind == "CDS"));
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn converts_to_zero_based_half_open() {
        let p = tmp("coords.gff", SAMPLE);
        let f = read_gff(&p, &["CDS".to_string()]).unwrap();
        // GFF 186..1547 inclusive, 1-based -> [185, 1547) 0-based.
        assert_eq!(f[0].start, 185);
        assert_eq!(f[0].end, 1547);
        // Length is preserved by the conversion.
        assert_eq!(f[0].end - f[0].start, 1547 - 186 + 1);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn gene_beats_id_and_id_is_the_fallback() {
        let p = tmp("names.gff", SAMPLE);
        let f = read_gff(&p, &["CDS".to_string()]).unwrap();
        assert_eq!(f[0].name, "dnaA"); // has gene=
        assert_eq!(f[1].name, "FM211187.4"); // only ID=
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn quotes_are_stripped() {
        assert_eq!(display_name("ID=\"x.1\""), "x.1");
        assert_eq!(display_name("ID=x.1"), "x.1");
    }

    #[test]
    fn a_feature_with_neither_tag_has_an_empty_name() {
        assert_eq!(display_name("locus_tag=\"abc\";product=\"thing\""), "");
        assert_eq!(display_name(""), "");
    }

    #[test]
    fn attribute_order_does_not_matter() {
        // `gene` wins wherever it appears, so a file that lists ID last is
        // read the same as one that lists it first.
        assert_eq!(display_name("gene=\"a\";ID=\"b\""), "a");
        assert_eq!(display_name("ID=\"b\";gene=\"a\""), "a");
    }

    #[test]
    fn parsing_stops_at_the_fasta_section() {
        // The sequence after `##FASTA` has lines that would otherwise be
        // parsed as (malformed) features.
        let p = tmp("fa.gff", SAMPLE);
        let all = read_gff(&p, &["CDS".to_string(), "tRNA".to_string()]).unwrap();
        assert_eq!(all.len(), 3);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn strand_and_seqid_are_carried_through() {
        let p = tmp("strand.gff", SAMPLE);
        let f = read_gff(&p, &["CDS".to_string()]).unwrap();
        assert_eq!(f[0].strand, '+');
        assert_eq!(f[1].strand, '-');
        assert_eq!(f[0].seqid, "FM211187");
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn a_zero_or_inverted_interval_is_rejected() {
        let p = tmp("bad.gff", "c\ts\tCDS\t0\t10\t.\t+\t.\tID=x\n");
        assert!(read_gff(&p, &["CDS".to_string()]).is_err());
        let p2 = tmp("bad2.gff", "c\ts\tCDS\t50\t10\t.\t+\t.\tID=x\n");
        assert!(read_gff(&p2, &["CDS".to_string()]).is_err());
        std::fs::remove_file(&p).ok();
        std::fs::remove_file(&p2).ok();
    }
}
