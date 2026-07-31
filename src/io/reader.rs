// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! Transparent plain/gzip line input.
//!
//! pyseer reaches for `gzip.open` for k-mer files (gated on `--uncompressed`)
//! and lets pandas sniff `.gz` everywhere else. We sniff the gzip magic bytes
//! instead, which subsumes both and also copes with a mislabelled extension.
//!
//! Decompression is `flate2` on the pure-Rust `zlib-rs` backend. BGZF (the VCF
//! container) is *also* valid multi-member gzip and decodes correctly here, but
//! VCF input goes through `noodles` instead so that tabix region `fetch` works.

use crate::error::{Error, Result};
use flate2::bufread::MultiGzDecoder;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// 64 KiB: k-mer lines carry one field per present sample and get long.
const BUF: usize = 64 * 1024;

fn is_gzip(path: &Path) -> Result<bool> {
    let mut f = File::open(path).map_err(|e| Error::io(path, e))?;
    let mut magic = [0u8; 2];
    match f.read_exact(&mut magic) {
        Ok(()) => Ok(magic == [0x1f, 0x8b]),
        // Shorter than two bytes => empty/tiny file, certainly not gzip.
        Err(ref e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(Error::io(path, e)),
    }
}

/// Open `path`, transparently decompressing if it is gzipped.
///
/// `MultiGzDecoder` (not `GzDecoder`) is deliberate: concatenated gzip members
/// are common in this domain and a single-member decoder stops at the first
/// trailer, silently truncating the input.
pub fn open(path: &Path) -> Result<Box<dyn BufRead + Send>> {
    let gz = is_gzip(path)?;
    let file = File::open(path).map_err(|e| Error::io(path, e))?;
    let buf = BufReader::with_capacity(BUF, file);
    if gz {
        Ok(Box::new(BufReader::with_capacity(
            BUF,
            MultiGzDecoder::new(buf),
        )))
    } else {
        Ok(Box::new(buf))
    }
}

/// Split on any run of whitespace, dropping empty fields — `str::split_whitespace`
/// semantics, matching Python's argument-less `str.split()`.
pub fn split_ws(line: &str) -> impl Iterator<Item = &str> {
    line.split_whitespace()
}

/// Split on single tabs, keeping empty fields.
///
/// Rtab presence/absence rows use this: an empty field is a *missing* call and
/// must not be collapsed away, unlike `split_ws`.
pub fn split_tab(line: &str) -> std::str::Split<'_, char> {
    line.split('\t')
}

/// Strip a trailing `\n`/`\r\n`, matching Python's `str.rstrip()` on line input.
pub fn trim_eol(line: &str) -> &str {
    line.strip_suffix('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .unwrap_or(line)
}
