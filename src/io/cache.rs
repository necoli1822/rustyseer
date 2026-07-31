// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: pyseer's caches are Python
// pickles and `np.savez` archives; this is a different on-disk format.

//! On-disk caches in the **safetensors** container format.
//!
//! pyseer persists three things between runs: the LMM eigendecomposition
//! (`np.savez`), the MDS projection (`pandas.to_pickle`) and the elastic-net
//! model (`pickle`). Pickle is a Python implementation detail — it embeds
//! `pandas.core.internals.BlockManager` and changes shape across pandas
//! releases — so none of it is reproduced here.
//!
//! safetensors is used instead because the format is
//!
//! ```text
//! [u64 LE: header length N][N bytes JSON header][raw tensor bytes]
//! ```
//!
//! which means a large `f64` matrix can be handed out as a borrowed slice
//! straight off an mmap with no parsing and no copy — the LMM `U` matrix is
//! O(n^2) and is the reason this matters. The format is standard, so
//! `safetensors.numpy.load_file` reads these files from Python, which keeps the
//! regression comparison against upstream possible.
//!
//! Implemented in-tree rather than pulled in: the whole format is a length
//! prefix plus a JSON object, and vendoring it costs one dependency
//! (`serde_json`, used without derive) instead of sixteen.

use crate::error::{Error, Result};
use memmap2::Mmap;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

// safetensors stores little-endian. Every target we build for is LE; guard it
// so a big-endian port fails loudly instead of silently producing garbage.
#[cfg(target_endian = "big")]
compile_error!("safetensors caches are little-endian; big-endian targets need byte swapping");

/// Data start is padded to this boundary so `f64` views off an mmap are aligned.
const ALIGN: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F64,
    I64,
    U8,
}

impl Dtype {
    fn as_str(self) -> &'static str {
        match self {
            Dtype::F64 => "F64",
            Dtype::I64 => "I64",
            Dtype::U8 => "U8",
        }
    }

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "F64" => Ok(Dtype::F64),
            "I64" => Ok(Dtype::I64),
            "U8" => Ok(Dtype::U8),
            other => Err(Error::Cache(format!("unsupported dtype {other}"))),
        }
    }

    fn size(self) -> usize {
        match self {
            Dtype::F64 | Dtype::I64 => 8,
            Dtype::U8 => 1,
        }
    }
}

// ---------------------------------------------------------------- writing

#[derive(Default)]
pub struct CacheWriter {
    // BTreeMap: header key order is deterministic, so identical inputs produce
    // byte-identical cache files (helps the regression harness).
    tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    metadata: BTreeMap<String, String>,
}

impl CacheWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a scalar/string annotation (`__metadata__`), e.g. `h2`.
    pub fn meta(&mut self, key: impl Into<String>, value: impl Into<String>) -> &mut Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    pub fn f64(&mut self, name: impl Into<String>, shape: &[usize], data: &[f64]) -> Result<&mut Self> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(Error::Cache(format!(
                "shape {shape:?} implies {n} elements but {} were given",
                data.len()
            )));
        }
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors
            .insert(name.into(), (Dtype::F64, shape.to_vec(), bytes));
        Ok(self)
    }

    pub fn i64(&mut self, name: impl Into<String>, shape: &[usize], data: &[i64]) -> Result<&mut Self> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(Error::Cache(format!(
                "shape {shape:?} implies {n} elements but {} were given",
                data.len()
            )));
        }
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors
            .insert(name.into(), (Dtype::I64, shape.to_vec(), bytes));
        Ok(self)
    }

    /// Store a list of strings as UTF-8 bytes plus an offsets array.
    ///
    /// Two tensors are written: `<name>` (U8, concatenated bytes) and
    /// `<name>__offsets` (I64, length `n + 1`). This is the representation
    /// Arrow uses for string columns; doing it here avoids taking on Arrow just
    /// to store sample and variant names.
    pub fn strings(&mut self, name: &str, values: &[String]) -> Result<&mut Self> {
        let mut bytes = Vec::new();
        let mut offsets = Vec::with_capacity(values.len() + 1);
        offsets.push(0i64);
        for v in values {
            bytes.extend_from_slice(v.as_bytes());
            offsets.push(bytes.len() as i64);
        }
        let nbytes = bytes.len();
        self.tensors
            .insert(name.to_string(), (Dtype::U8, vec![nbytes], bytes));
        self.i64(format!("{name}__offsets"), &[offsets.len()], &offsets)?;
        Ok(self)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let mut header = Map::new();
        if !self.metadata.is_empty() {
            let mut m = Map::new();
            for (k, v) in &self.metadata {
                m.insert(k.clone(), Value::String(v.clone()));
            }
            header.insert("__metadata__".into(), Value::Object(m));
        }

        let mut offset = 0usize;
        for (name, (dtype, shape, bytes)) in &self.tensors {
            let mut e = Map::new();
            e.insert("dtype".into(), Value::String(dtype.as_str().into()));
            e.insert(
                "shape".into(),
                Value::Array(shape.iter().map(|&d| Value::from(d as u64)).collect()),
            );
            e.insert(
                "data_offsets".into(),
                Value::Array(vec![
                    Value::from(offset as u64),
                    Value::from((offset + bytes.len()) as u64),
                ]),
            );
            header.insert(name.clone(), Value::Object(e));
            offset += bytes.len();
        }

        let mut header_bytes = serde_json::to_vec(&Value::Object(header))
            .map_err(|e| Error::Cache(format!("header encode: {e}")))?;
        // Pad with spaces (valid JSON trailing whitespace) so the data block
        // starts 8-byte aligned.
        while (8 + header_bytes.len()) % ALIGN != 0 {
            header_bytes.push(b' ');
        }

        let file = File::create(path).map_err(|e| Error::io(path, e))?;
        let mut w = BufWriter::new(file);
        w.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .map_err(|e| Error::io(path, e))?;
        w.write_all(&header_bytes).map_err(|e| Error::io(path, e))?;
        for (_, (_, _, bytes)) in &self.tensors {
            w.write_all(bytes).map_err(|e| Error::io(path, e))?;
        }
        w.flush().map_err(|e| Error::io(path, e))?;
        Ok(())
    }
}

// ---------------------------------------------------------------- reading

struct Entry {
    dtype: Dtype,
    shape: Vec<usize>,
    begin: usize,
    end: usize,
}

/// A memory-mapped cache file.
///
/// Tensor accessors borrow from the mapping, so a 200 MB `U` costs a page
/// table entry rather than a 200 MB read.
pub struct CacheReader {
    mmap: Mmap,
    data_start: usize,
    entries: BTreeMap<String, Entry>,
    metadata: BTreeMap<String, String>,
}

impl CacheReader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| Error::io(path, e))?;
        // SAFETY: the mapping is read-only and the file is not modified by us.
        // A concurrent external truncation would be UB; that is the same
        // contract every mmap-based reader takes on.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| Error::io(path, e))?;

        if mmap.len() < 8 {
            return Err(Error::Cache("file too short for a header length".into()));
        }
        let n = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(n)
            .ok_or_else(|| Error::Cache("header length overflows".into()))?;
        if data_start > mmap.len() {
            return Err(Error::Cache("header length exceeds file size".into()));
        }

        let json: Value = serde_json::from_slice(&mmap[8..data_start])
            .map_err(|e| Error::Cache(format!("header parse: {e}")))?;
        let obj = json
            .as_object()
            .ok_or_else(|| Error::Cache("header is not a JSON object".into()))?;

        let mut entries = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        let payload = mmap.len() - data_start;

        for (key, value) in obj {
            if key == "__metadata__" {
                if let Some(m) = value.as_object() {
                    for (k, v) in m {
                        if let Some(s) = v.as_str() {
                            metadata.insert(k.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let e = value
                .as_object()
                .ok_or_else(|| Error::Cache(format!("{key}: entry is not an object")))?;
            let dtype = Dtype::from_str(
                e.get("dtype")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::Cache(format!("{key}: missing dtype")))?,
            )?;
            let shape: Vec<usize> = e
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::Cache(format!("{key}: missing shape")))?
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as usize)
                .collect();
            let off = e
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::Cache(format!("{key}: missing data_offsets")))?;
            if off.len() != 2 {
                return Err(Error::Cache(format!("{key}: data_offsets must have 2 items")));
            }
            let begin = off[0].as_u64().unwrap_or(0) as usize;
            let end = off[1].as_u64().unwrap_or(0) as usize;
            if begin > end || end > payload {
                return Err(Error::Cache(format!("{key}: data_offsets out of range")));
            }
            let expect: usize = shape.iter().product::<usize>() * dtype.size();
            if end - begin != expect {
                return Err(Error::Cache(format!(
                    "{key}: shape implies {expect} bytes but offsets span {}",
                    end - begin
                )));
            }
            entries.insert(
                key.clone(),
                Entry {
                    dtype,
                    shape,
                    begin,
                    end,
                },
            );
        }

        Ok(Self {
            mmap,
            data_start,
            entries,
            metadata,
        })
    }

    pub fn meta(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.entries.get(name).map(|e| e.shape.as_slice())
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    fn bytes(&self, name: &str, want: Dtype) -> Result<&[u8]> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| Error::Cache(format!("{name}: not present in cache")))?;
        if e.dtype != want {
            return Err(Error::Cache(format!(
                "{name}: dtype is {} but {} was requested",
                e.dtype.as_str(),
                want.as_str()
            )));
        }
        Ok(&self.mmap[self.data_start + e.begin..self.data_start + e.end])
    }

    /// Borrow an `f64` tensor directly from the mapping.
    ///
    /// Falls back to `None` if the mapping happens not to be 8-byte aligned at
    /// this offset (only possible for a file we did not write); use
    /// [`CacheReader::f64_vec`] when a copy is acceptable.
    pub fn f64_slice(&self, name: &str) -> Result<Option<&[f64]>> {
        let b = self.bytes(name, Dtype::F64)?;
        if b.as_ptr() as usize % std::mem::align_of::<f64>() != 0 {
            return Ok(None);
        }
        // SAFETY: length is a multiple of 8 (checked at open), the pointer is
        // 8-byte aligned (checked immediately above), and f64 has no invalid
        // bit patterns.
        Ok(Some(unsafe {
            std::slice::from_raw_parts(b.as_ptr() as *const f64, b.len() / 8)
        }))
    }

    /// Copy an `f64` tensor out, regardless of alignment.
    pub fn f64_vec(&self, name: &str) -> Result<Vec<f64>> {
        if let Some(s) = self.f64_slice(name)? {
            return Ok(s.to_vec());
        }
        let b = self.bytes(name, Dtype::F64)?;
        Ok(b.chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    pub fn i64_vec(&self, name: &str) -> Result<Vec<i64>> {
        let b = self.bytes(name, Dtype::I64)?;
        Ok(b.chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Read back a string list written by [`CacheWriter::strings`].
    pub fn strings(&self, name: &str) -> Result<Vec<String>> {
        let bytes = self.bytes(name, Dtype::U8)?;
        let offsets = self.i64_vec(&format!("{name}__offsets"))?;
        if offsets.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(offsets.len() - 1);
        for w in offsets.windows(2) {
            let (a, b) = (w[0] as usize, w[1] as usize);
            if a > b || b > bytes.len() {
                return Err(Error::Cache(format!("{name}: offsets out of range")));
            }
            out.push(
                std::str::from_utf8(&bytes[a..b])
                    .map_err(|e| Error::Cache(format!("{name}: invalid UTF-8: {e}")))?
                    .to_string(),
            );
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_f64_i64_strings_and_metadata() {
        let dir = std::env::temp_dir().join("rustyseer_cache_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("roundtrip.safetensors");

        let u: Vec<f64> = (0..12).map(|i| i as f64 * 0.5 - 1.25).collect();
        let s: Vec<f64> = vec![3.5, 2.25, 0.125];
        let idx: Vec<i64> = vec![-1, 0, 7, 1 << 40];
        let names: Vec<String> = vec!["sample_1".into(), "".into(), "ünïcode".into()];

        let mut w = CacheWriter::new();
        w.meta("h2", "0.3125");
        w.f64("U", &[4, 3], &u).unwrap();
        w.f64("S", &[3], &s).unwrap();
        w.i64("idx", &[4], &idx).unwrap();
        w.strings("samples", &names).unwrap();
        w.write(&path).unwrap();

        let r = CacheReader::open(&path).unwrap();
        assert_eq!(r.meta("h2"), Some("0.3125"));
        assert_eq!(r.shape("U"), Some(&[4usize, 3][..]));
        // Borrowed straight off the mmap: the whole point of the format.
        assert_eq!(r.f64_slice("U").unwrap().unwrap(), &u[..]);
        assert_eq!(r.f64_vec("S").unwrap(), s);
        assert_eq!(r.i64_vec("idx").unwrap(), idx);
        assert_eq!(r.strings("samples").unwrap(), names);

        // Data must start 8-byte aligned or the zero-copy view is unavailable.
        let raw = std::fs::read(&path).unwrap();
        let hlen = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        assert_eq!((8 + hlen) % ALIGN, 0);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn rejects_truncated_and_mismatched_files() {
        let dir = std::env::temp_dir().join("rustyseer_cache_test");
        std::fs::create_dir_all(&dir).unwrap();

        let short = dir.join("short.safetensors");
        std::fs::write(&short, [0u8; 4]).unwrap();
        assert!(CacheReader::open(&short).is_err());

        let bad = dir.join("badlen.safetensors");
        let mut b = 9999u64.to_le_bytes().to_vec();
        b.extend_from_slice(b"{}");
        std::fs::write(&bad, b).unwrap();
        assert!(CacheReader::open(&bad).is_err());

        // shape/offsets disagreement must be caught at open time
        let mism = dir.join("mismatch.safetensors");
        let header = br#"{"a":{"dtype":"F64","shape":[4],"data_offsets":[0,8]}}"#;
        let mut m = (header.len() as u64).to_le_bytes().to_vec();
        m.extend_from_slice(header);
        m.extend_from_slice(&[0u8; 8]);
        std::fs::write(&mism, m).unwrap();
        assert!(CacheReader::open(&mism).is_err());

        std::fs::remove_file(&short).ok();
        std::fs::remove_file(&bad).ok();
        std::fs::remove_file(&mism).ok();
    }
}
