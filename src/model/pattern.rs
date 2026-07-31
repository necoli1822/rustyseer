// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust.

//! Presence/absence pattern hashing (`--output-patterns`).
//!
//! Port of `input.py:hash_pattern`. Many k-mers share an identical
//! presence/absence vector across samples — they are the same test repeated —
//! so the number of *distinct* patterns, not the number of k-mers, is the right
//! denominator for a Bonferroni threshold. `scripts/count_patterns.py` pipes
//! this output through `sort -u | wc -l` and divides `alpha` by the result.
//!
//! ```python
//! pattern = k.view(np.uint8)      # raw bytes of the float64 vector
//! hashed  = hashlib.md5(pattern)
//! return binascii.b2a_base64(hashed.digest())
//! ```
//!
//! # The dtype is part of the hash
//!
//! `k.view(np.uint8)` reinterprets the array's raw bytes, so the result depends
//! on numpy's **dtype**, which pyseer never sets explicitly. `read_variant`
//! builds `np.array([d[x] for x in p.index ...])` from a list whose entries are
//! Python `int` 1/0 — unless some sample is missing, in which case one entry is
//! `np.nan` and the whole array is promoted to `float64`.
//!
//! So the same presence/absence pattern hashes differently depending on whether
//! the variant has any missing call:
//!
//! ```text
//! [1,0,1,1,0]        -> int64   -> dzyMzKOsVGvVC4fpFo6lxw==
//! [1,0,1,1,0] as f64 -> float64 -> g4FvGiC7o2bLIH6xkywvqA==
//! ```
//!
//! That is almost certainly unintended, but it decides which patterns are
//! counted as distinct, and therefore the Bonferroni denominator. Reproduced.

use base64::Engine;
use md5::{Digest, Md5};

/// Hash one presence/absence vector, returning pyseer's base64 line.
///
/// Any non-finite entry makes the whole vector hash as `float64`, matching
/// numpy's promotion; otherwise the values are hashed as `int64`. See the
/// module note — this is not cosmetic.
///
/// `b2a_base64` appends a newline, which pyseer writes straight to the patterns
/// file; the newline is left to the caller here.
pub fn hash_pattern(k: &[f64]) -> String {
    let has_missing = k.iter().any(|v| !v.is_finite());
    let mut hasher = Md5::new();
    if has_missing {
        for v in k {
            hasher.update(v.to_le_bytes());
        }
    } else {
        for v in k {
            hasher.update((*v as i64).to_le_bytes());
        }
    }
    base64::engine::general_purpose::STANDARD.encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values taken from pyseer's own `hash_pattern` on the same input, so
    /// this pins the byte layout — not just self-consistency.
    #[test]
    fn matches_pyseer_hashes() {
        // No missing call: numpy holds int64, so the int bit pattern is hashed.
        assert_eq!(
            hash_pattern(&[1.0, 0.0, 1.0, 1.0, 0.0]),
            "dzyMzKOsVGvVC4fpFo6lxw=="
        );
        // One missing call promotes the array to float64 and changes the hash
        // of *every* element, not just the missing one.
        assert_eq!(
            hash_pattern(&[1.0, 0.0, f64::NAN, 1.0, 0.0]),
            "j7GlqgWYL2eRDVrvcaTwvA=="
        );
    }

    #[test]
    fn dtype_promotion_changes_the_hash() {
        // Same 0/1 pattern in the first two positions, but the presence of a
        // NaN elsewhere flips the whole array to float64.
        let ints = hash_pattern(&[1.0, 0.0, 1.0]);
        let floats = hash_pattern(&[1.0, 0.0, f64::NAN]);
        assert_ne!(ints, floats);
    }

    #[test]
    fn identical_patterns_hash_identically() {
        let a = vec![1.0, 0.0, 1.0, 1.0, 0.0];
        let b = vec![1.0, 0.0, 1.0, 1.0, 0.0];
        assert_eq!(hash_pattern(&a), hash_pattern(&b));
    }

    #[test]
    fn different_patterns_differ() {
        let a = vec![1.0, 0.0, 1.0];
        let b = vec![1.0, 1.0, 1.0];
        assert_ne!(hash_pattern(&a), hash_pattern(&b));
        // Order matters: the same multiset in a different arrangement is a
        // different test.
        let c = vec![0.0, 1.0, 1.0];
        assert_ne!(hash_pattern(&a), hash_pattern(&c));
    }

    #[test]
    fn output_is_base64_of_a_16_byte_digest() {
        let h = hash_pattern(&[1.0, 0.0]);
        // md5 is 16 bytes -> 24 base64 characters with one '=' of padding.
        assert_eq!(h.len(), 24, "{h}");
        assert!(h.ends_with('='), "{h}");
        assert!(base64::engine::general_purpose::STANDARD
            .decode(&h)
            .is_ok_and(|d| d.len() == 16));
    }

    /// The hash covers the raw float bytes, so a missing call has to be encoded
    /// as a NaN with the same bit pattern numpy writes.
    #[test]
    fn missing_calls_participate_in_the_hash() {
        let with_missing = vec![1.0, f64::NAN, 0.0];
        let without = vec![1.0, 0.0, 0.0];
        // Different both in the missing entry and in the dtype it forces.
        assert_ne!(hash_pattern(&with_missing), hash_pattern(&without));
        // And the standard quiet NaN is stable across constructions.
        let again = vec![1.0, f64::NAN, 0.0];
        assert_eq!(hash_pattern(&with_missing), hash_pattern(&again));
    }
}
