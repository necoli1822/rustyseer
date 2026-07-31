// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0).
//
// INDEPENDENT IMPLEMENTATION NOTICE
// --------------------------------
// The elastic-net solver in this module was written from the published
// algorithm:
//
//   J. Friedman, T. Hastie, R. Tibshirani (2010),
//   "Regularization Paths for Generalized Linear Models via Coordinate
//    Descent", Journal of Statistical Software 33(1).
//
// No source from the glmnet Fortran library or its Python wrapper was read or
// translated. Those are GPL-2, which cannot be combined with the Apache-2.0
// licence this crate inherits from pyseer. A transliteration would not have
// reproduced glmnet bit-for-bit in any case: Fortran and Rust differ in
// floating-point expression ordering, FMA contraction, and libm transcendental
// implementations.
//
// The target is therefore *statistical* equivalence — the same selected
// variants, and coefficients agreeing within the solver's own convergence
// tolerance — rather than bit parity. See docs/crate_survey.md.

pub mod binomial;
pub mod cv;
pub mod gaussian;
pub mod load;
pub mod matrix;
pub mod path;

pub use matrix::SparseDesign;
