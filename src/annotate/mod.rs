// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! Annotating significant k-mers against reference genomes.
//!
//! Port of `pyseer/kmer_mapping/`. The external dependencies go away: the
//! `bwa fastmap` subprocess becomes an in-process FM-index
//! ([`fmindex`]), and the `gff2bed` + `pybedtools` + `bedtools` chain becomes
//! a parser and a few interval queries ([`gff`], [`intervals`]).
//!
//! `bwa mem`, which pyseer runs for finished references before falling back to
//! fastmap, stays external — see [`mem`].

pub mod fasta;
pub mod fmindex;
pub mod gff;
pub mod intervals;
pub mod local;
pub mod mem;
