// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! Fixed-effects association models (the original SEER model).
//!
//! Port of `model.py`.

pub mod cmdscale;
pub mod firth;
pub mod linalg;
pub mod lineage;
pub mod logit;
pub mod ols;
pub mod pattern;
pub mod prefilter;
pub mod run;
pub mod seer;
pub mod spa;

pub use prefilter::{pre_filtering, PreFilter};
