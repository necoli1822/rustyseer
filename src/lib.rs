// Copyright 2026 Sunju Kim
//
// rustyseer — a Rust port of pyseer
// (Copyright 2017 Marco Galardini and John Lees; Apache License 2.0)
// LMM likelihood machinery derives from FaST-LMM
// (Copyright 2014 Microsoft Corporation; Apache License 2.0).
// Notice of changes: reimplemented in Rust with different parallelism,
// linear-algebra backends and on-disk cache formats.
//
// Licensed under the Apache License, Version 2.0.

pub mod annotate;
pub mod enet;
pub mod error;
pub mod io;
pub mod lmm;
pub mod model;
pub mod variants;

pub use error::{Error, Result};
