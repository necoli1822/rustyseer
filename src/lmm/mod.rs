// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0).
//
// The mixed-model likelihood follows FaST-LMM
// (Copyright 2014 Microsoft Corporation, Apache License 2.0), which pyseer
// vendors as `pyseer/fastlmm/lmm_cov.py` with its own notice of changes.
// Notice of changes: reimplemented in Rust on faer; only the single-kernel,
// full-rank path pyseer actually uses is provided, and the n x n intermediates
// of the reference are avoided.

//! Linear mixed model association (`--lmm`).
//!
//! Port of `lmm.py` and the parts of `fastlmm/lmm_cov.py` it reaches.
//!
//! # Why this is the expensive model, and why it is still cheap
//!
//! Testing millions of variants against a kinship matrix would mean inverting
//! an `n x n` covariance per variant. FaST-LMM's contribution is that a single
//! spectral decomposition `K = U S U'` makes every subsequent variant an O(n)
//! operation: rotating by `U'` diagonalises the covariance, so
//!
//! ```text
//! Sd     = h2 * S + (1 - h2)          (diagonal, in the rotated basis)
//! y'Ky   = sum_i (U'y)_i^2 / Sd_i
//! x'Kx   = sum_i (U'x)_i^2 / Sd_i
//! beta   = (x'Ky) / (x'Kx)
//! ```
//!
//! The decomposition costs O(n^3) once. For bacterial GWAS `n` is hundreds to a
//! few thousand, so that is seconds — which is why the approximations that
//! BOLT-LMM and REGENIE use to avoid it are not worth their loss of exactness
//! here.
//!
//! # What pyseer actually uses
//!
//! `lmm.py` calls exactly three things: build from `K`, `findH2()`, and
//! `nLLeval(h2, snps=block)`. It does **not** re-estimate `h2` per variant —
//! that is fixed once under the null — and the reported p-value is a Wald test
//! against an F distribution, despite the option being spelled `--lrt-pvalue`.

pub mod likelihood;
pub mod run;
pub mod spectral;

pub use likelihood::{nll_eval, LmmResult, NullFit};
pub use spectral::Spectral;
