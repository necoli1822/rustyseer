// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust on noodles
// instead of pysam/htslib.

//! VCF input, plain and burden.
//!
//! Port of `input.py:read_vcf_var` / `load_burden`. Encoding is *dominant*: any
//! non-reference, non-missing allele in any haplotype marks the sample present.
//! A site is skipped when it is multi-allelic (pyseer asks the user to run
//! `bcftools norm` first) or when FILTER is set to anything other than PASS.
//!
//! Burden testing folds every record in a set of regions into one variant, so
//! it needs tabix region query — which is why VCF goes through noodles rather
//! than the plain gzip reader in `io::reader`.

use crate::error::{Error, Result};
use crate::io::reader::{open, trim_eol};
use crate::io::samples::SampleIndex;
use crate::variants::{Variant, VariantBuilder, VariantSource};
use noodles_core::{Position, Region};
use noodles_vcf::{
    self as vcf,
    variant::record::{
        samples::{series::Value as SeriesValue, Series as SeriesTrait},
        AlternateBases as _, Filters as _,
    },
};
use rustc_hash::FxHashSet;
use std::collections::VecDeque;
use std::io::BufRead;
use std::path::{Path, PathBuf};

/// Variant name pyseer builds for a VCF record: `contig_pos_ref_alt...`
/// (`input.py:470`, `"_".join([contig, pos] + alleles)` where `alleles` is
/// `(ref, *alts)`).
pub fn variant_name(contig: &str, pos: usize, reference: &str, alts: &[String]) -> String {
    let mut s = String::with_capacity(contig.len() + reference.len() + 24);
    s.push_str(contig);
    s.push('_');
    s.push_str(&pos.to_string());
    s.push('_');
    s.push_str(reference);
    for a in alts {
        s.push('_');
        s.push_str(a);
    }
    s
}

/// Map VCF sample columns onto phenotype indices.
fn sample_slots(header: &vcf::Header, samples: &SampleIndex) -> Result<Vec<Option<usize>>> {
    let slots: Vec<Option<usize>> = header
        .sample_names()
        .iter()
        .map(|n| samples.get(n))
        .collect();
    if slots.iter().all(Option::is_none) {
        return Err(Error::Vcf(
            "None of the phenotyped samples were found in the VCF".into(),
        ));
    }
    Ok(slots)
}

/// Fold one record's genotypes into `builder`.
///
/// Returns the record's own variant name, or `None` when the site contributes
/// nothing (skipped, filtered, or excluded by `keep`). Shared by the plain and
/// burden readers: burden calls it repeatedly against the *same* builder, which
/// is exactly how pyseer accumulates into one dict `d`.
fn apply_record(
    record: &vcf::Record,
    header: &vcf::Header,
    slots: &[Option<usize>],
    keep: Option<&FxHashSet<String>>,
    builder: &mut VariantBuilder,
) -> Result<Option<String>> {
    let contig = record.reference_sequence_name();
    let pos = match record.variant_start() {
        Some(Ok(p)) => usize::from(p),
        Some(Err(e)) => return Err(Error::Vcf(format!("{contig}: bad position: {e}"))),
        None => return Ok(None),
    };
    let reference = record.reference_bases().to_string();

    let alts: Vec<String> = record
        .alternate_bases()
        .iter()
        .collect::<std::io::Result<Vec<_>>>()
        .map_err(|e| Error::Vcf(format!("{contig}_{pos}: bad ALT: {e}")))?
        .into_iter()
        .map(|s| s.to_string())
        .collect();

    let name = variant_name(contig, pos, &reference, &alts);

    if let Some(keep) = keep {
        if !keep.contains(&name) {
            return Ok(None);
        }
    }

    // pyseer refuses multi-allelic sites outright rather than guessing.
    if alts.len() > 1 {
        eprintln!("Multiple alleles at {contig}_{pos}. Skipping");
        return Ok(None);
    }

    // FILTER: absent ('.') is accepted; otherwise PASS must be present.
    let mut any = false;
    let mut pass = false;
    for f in record.filters().iter(header) {
        let f = f.map_err(|e| Error::Vcf(format!("{name}: bad FILTER: {e}")))?;
        any = true;
        if f == "PASS" {
            pass = true;
        }
    }
    if any && !pass {
        return Ok(None);
    }

    let samples = record.samples();
    let Some(series) = samples.select("GT") else {
        // No GT column: pyseer's `call.get('GT', [None])` default makes every
        // sample missing.
        for slot in slots.iter().flatten() {
            if !builder.has(*slot) {
                builder.set(*slot, f64::NAN);
            }
        }
        return Ok(Some(name));
    };

    // Collect first: `series` borrows `record`, and the loop below needs
    // `builder` mutably.
    let mut calls: Vec<(usize, Vec<Option<usize>>)> = Vec::new();
    for (col, value) in SeriesTrait::iter(&series, header).enumerate() {
        let Some(slot) = slots.get(col).copied().flatten() else {
            continue; // unphenotyped sample column
        };
        let value = value.map_err(|e| Error::Vcf(format!("{name}: GT value: {e}")))?;
        match value {
            Some(SeriesValue::Genotype(genotype)) => {
                let mut haps = Vec::new();
                for allele in genotype.iter() {
                    let (allele, _phasing) =
                        allele.map_err(|e| Error::Vcf(format!("{name}: allele: {e}")))?;
                    haps.push(allele);
                }
                calls.push((slot, haps));
            }
            // '.' for the whole call, or a non-genotype value.
            _ => calls.push((slot, vec![None])),
        }
    }

    // Faithful translation of the elif chain at `input.py:487-498`. Order
    // matters: an explicit ref call clears a previously recorded missing, which
    // is what makes burden accumulation across records behave.
    for (slot, haps) in calls {
        for allele in haps {
            if allele.is_none() && !builder.has(slot) {
                builder.set(slot, f64::NAN);
            } else if allele.is_some_and(|a| a != 0) {
                builder.set(slot, 1.0);
                break;
            } else if builder.has(slot) && builder.value(slot).is_nan() {
                builder.unset(slot);
            }
        }
    }

    Ok(Some(name))
}

// ------------------------------------------------------------ plain VCF

pub struct VcfSource {
    reader: vcf::io::Reader<Box<dyn BufRead>>,
    header: vcf::Header,
    path: PathBuf,
    slots: Vec<Option<usize>>,
    builder: VariantBuilder,
    keep: Option<FxHashSet<String>>,
    record: vcf::Record,
}

impl VcfSource {
    pub fn open(path: &Path, samples: SampleIndex, keep: Option<FxHashSet<String>>) -> Result<Self> {
        let mut reader = vcf::io::reader::Builder::default()
            .build_from_path(path)
            .map_err(|e| Error::io(path, e))?;
        let header = reader
            .read_header()
            .map_err(|e| Error::Vcf(format!("{}: header: {e}", path.display())))?;
        let slots = sample_slots(&header, &samples)?;
        let builder = VariantBuilder::new(samples.len());
        Ok(Self {
            reader,
            header,
            path: path.to_path_buf(),
            slots,
            builder,
            keep,
            record: vcf::Record::default(),
        })
    }
}

impl VariantSource for VcfSource {
    fn next_variant(&mut self) -> Result<Option<Option<Variant>>> {
        let n = self
            .reader
            .read_record(&mut self.record)
            .map_err(|e| Error::io(&self.path, e))?;
        if n == 0 {
            return Ok(None);
        }
        self.builder.reset();
        match apply_record(
            &self.record,
            &self.header,
            &self.slots,
            self.keep.as_ref(),
            &mut self.builder,
        )? {
            None => Ok(Some(None)),
            Some(name) => Ok(Some(Some(self.builder.finish(name)))),
        }
    }
}

// ---------------------------------------------------------------- burden

/// One burden group: a name and the regions whose variants it pools.
#[derive(Debug, Clone)]
pub struct BurdenRegion {
    pub name: String,
    pub regions: Vec<String>,
}

/// Parse a burden region file (`input.py:load_burden`).
///
/// Each line is `NAME<whitespace>contig:start-end[,contig:start-end...]`.
pub fn load_burden(path: &Path) -> Result<VecDeque<BurdenRegion>> {
    let mut rdr = open(path)?;
    let mut out = VecDeque::new();
    let mut line = String::new();
    let mut lineno = 0usize;
    loop {
        line.clear();
        lineno += 1;
        if rdr
            .read_line(&mut line)
            .map_err(|e| Error::io(path, e))?
            == 0
        {
            break;
        }
        let l = trim_eol(&line);
        if l.trim().is_empty() {
            continue;
        }
        let mut it = l.split_whitespace();
        let name = it
            .next()
            .ok_or_else(|| Error::parse(path, lineno, "missing burden region name"))?;
        let regions = it
            .next()
            .ok_or_else(|| Error::parse(path, lineno, "missing regions for burden group"))?;
        out.push_back(BurdenRegion {
            name: name.to_string(),
            regions: regions.split(',').map(|s| s.to_string()).collect(),
        });
    }
    Ok(out)
}

/// Parse `contig:start-end` into a noodles region.
///
/// pyseer uses `^(.+):(\d+)-(\d+)$` — a greedy `.+`, so the *last* colon
/// separates the contig, allowing colons inside contig names. It then calls
/// `fetch(contig, start - 1, end)`, i.e. 0-based half-open `[start-1, end)`,
/// which is the 1-based inclusive interval `[start, end]` that `Region` wants.
fn parse_region(spec: &str) -> Option<Region> {
    let (contig, span) = spec.rsplit_once(':')?;
    let (start, end) = span.split_once('-')?;
    let start: usize = start.parse().ok()?;
    let end: usize = end.parse().ok()?;
    let start = Position::try_from(start).ok()?;
    let end = Position::try_from(end).ok()?;
    if contig.is_empty() || start > end {
        return None;
    }
    Some(Region::new(contig, start..=end))
}

pub struct VcfBurdenSource {
    reader: vcf::io::IndexedReader<noodles_bgzf::io::Reader<std::fs::File>>,
    header: vcf::Header,
    slots: Vec<Option<usize>>,
    builder: VariantBuilder,
    keep: Option<FxHashSet<String>>,
    regions: VecDeque<BurdenRegion>,
}

impl VcfBurdenSource {
    /// Open an indexed VCF for burden testing.
    ///
    /// Requires a tabix/CSI index next to the file; pyseer has the same
    /// requirement by way of `pysam`'s `fetch`.
    pub fn open(
        path: &Path,
        burden_file: &Path,
        samples: SampleIndex,
        keep: Option<FxHashSet<String>>,
    ) -> Result<Self> {
        let mut reader = vcf::io::indexed_reader::Builder::default()
            .build_from_path(path)
            .map_err(|e| {
                Error::Vcf(format!(
                    "{}: could not open with index (burden testing needs a .tbi/.csi): {e}",
                    path.display()
                ))
            })?;
        let header = reader
            .read_header()
            .map_err(|e| Error::Vcf(format!("{}: header: {e}", path.display())))?;
        let slots = sample_slots(&header, &samples)?;
        let builder = VariantBuilder::new(samples.len());
        let regions = load_burden(burden_file)?;
        Ok(Self {
            reader,
            header,
            slots,
            builder,
            keep,
            regions,
        })
    }
}

impl VariantSource for VcfBurdenSource {
    fn next_variant(&mut self) -> Result<Option<Option<Variant>>> {
        let Some(group) = self.regions.pop_front() else {
            return Ok(None);
        };
        self.builder.reset();

        for spec in &group.regions {
            let Some(region) = parse_region(spec) else {
                // pyseer prints and abandons the whole burden variant.
                eprintln!("Could not parse region {spec}");
                return Ok(Some(None));
            };
            let mut query = self
                .reader
                .query(&self.header, &region)
                .map_err(|e| Error::Vcf(format!("query {spec}: {e}")))?;
            // `Query` is not an Iterator; it reads into a reused record.
            let mut record = vcf::Record::default();
            loop {
                let n = query
                    .read_record(&mut record)
                    .map_err(|e| Error::Vcf(format!("query {spec}: {e}")))?;
                if n == 0 {
                    break;
                }
                apply_record(
                    &record,
                    &self.header,
                    &self.slots,
                    self.keep.as_ref(),
                    &mut self.builder,
                )?;
            }
        }

        Ok(Some(Some(self.builder.finish(group.name))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_parsing_matches_pyseer_regex() {
        // Greedy `.+` means the last colon splits, so contigs may contain ':'.
        let r = parse_region("chr1:100-200").unwrap();
        assert_eq!(r.name(), b"chr1".as_slice());
        let r = parse_region("weird:name:5-9").unwrap();
        assert_eq!(r.name(), b"weird:name".as_slice());

        assert!(parse_region("nocolon").is_none());
        assert!(parse_region("chr1:100").is_none());
        assert!(parse_region("chr1:abc-200").is_none());
        assert!(parse_region(":100-200").is_none());
        // Position is 1-based and non-zero in noodles.
        assert!(parse_region("chr1:0-200").is_none());
        assert!(parse_region("chr1:300-200").is_none());
    }

    #[test]
    fn variant_name_matches_pyseer_join() {
        assert_eq!(
            variant_name("FM211187", 16, "G", &["A".to_string()]),
            "FM211187_16_G_A"
        );
        assert_eq!(
            variant_name("FM211187", 23, "G", &["A".to_string(), "T".to_string()]),
            "FM211187_23_G_A_T"
        );
    }
}
