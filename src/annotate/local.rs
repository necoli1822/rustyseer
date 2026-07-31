// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: no counterpart upstream; this
// replaces the external `bwa mem` process with an in-process local aligner.

//! Seed–chain–extend local alignment (`--aligner internal`).
//!
//! # What this is for
//!
//! `bwa fastmap` is answered outright by an exact search
//! ([`crate::annotate::fmindex`]), but `mem` is not marginal: on pyseer's own
//! test data it maps 3,245 of 5,349 significant k-mers to the finished
//! reference where exact search alone maps 1,625. Half of the annotation comes
//! from inexact alignment. Breaking those 2,418 alignments down by shape:
//!
//! ```text
//! 2,000  full length, no gaps    (798 exact, the rest 1-9 mismatches)
//!   382  soft-clipped            (median 76% of the query aligned, min 30%)
//!    36  gapped
//! ```
//!
//! So a replacement needs mismatches, local ends, and gaps — which is to say
//! seed, chain, extend. The seeding is the FM-index that is already built; the
//! extension is `ksw_extend2`, ported from bwa-mem2 (MIT), because the whole
//! point is to answer as bwa answers and that is the recurrence bwa runs.
//!
//! # How close this gets to `bwa mem`, and where it stops
//!
//! What `annotate_hits` writes is identical, and that is the deliverable: on
//! pyseer's test data all 3,399 annotated k-mers carry byte-identical annotation
//! columns against the `bwa mem` path on the finished Spn23F reference, and all
//! 2,998 against the 48-contig draft 6952_7#3
//! (`experiments/local_parity/second_reference.sh`).
//!
//! The *alignment list* is not identical, and the distance is measured rather
//! than asserted. `tests/list_vs_bwa.rs` compares it against bwa's own
//! (primary + `XA` + supplementary) over the same data:
//!
//! ```text
//! 2,418 queries:  list identical 98.3%   extra 0   missing 42   crossed 0
//!                 bwa's primary present in 2418 of 2418, and first in all of them
//!                 alignments scoring higher than bwa's primary: 0
//!                 equals the set pyseer keeps: 2418 of 2418
//! ```
//!
//! Nothing is reported that bwa does not report. What is missing is what pyseer
//! throws away out of bwa's own output — supplementary records (`bwa.py:57`) and
//! `XA` entries whose CIGAR differs from the primary's (`bwa.py:91`) — and
//! against the set that survives those two filters, `primary + XA-with-equal-
//! CIGAR`, the two lists are equal on every one of the 2,418 queries.
//!
//! What is ported, with the C it came from (bwa-mem2, MIT — see `NOTICE`):
//!
//! * the scoring model: match `+1`, mismatch `-4`, gap `-(6 + n)`, X-drop `100`,
//!   minimum score `30`, `pen_clip5/3 = 5`
//! * `ksw_extend2`'s `gscore`/`gtle` recurrence, for the clip rule
//!   (`LocalAligner::ksw_extend`)
//! * `mem_collect_smem`'s three seeding passes (`bwamem.cpp:626`) —
//!   SMEM collection, re-seeding of long rare SMEMs, and `bwt_seed_strategy1`
//! * `mem_chain_flt`'s chain filter, `-D 0.5` (`LocalAligner::chain_flt`).
//!   It changes no alignment on this data and is a 3.5x speedup; the reason it
//!   changes nothing is recorded on the function.
//! * `mem_chain2aln`'s seed loop and its coverage test
//!   (`LocalAligner::extend_chain_seeds`, `LocalAligner::seed_covered`)
//! * `mem_sort_dedup_patch`'s redundancy pass
//!   (`LocalAligner::dedup_redundant`)
//! * `mem_mark_primary_se`'s tie-break, `hash_64` and both orderings
//!   (`LocalAligner::rb_key`)
//! * `mem_gen_alt`'s `XA_drop_ratio` and its all-or-nothing cap
//!
//! What is not, and what it costs:
//!
//! * **`max_occ` subsampling.** bwa keeps up to 500 evenly spaced occurrences of
//!   an over-frequent match (`step = p->s / opt->max_occ`, `bwamem.cpp:887`);
//!   this drops the match outright. Nothing on either reference reaches the
//!   threshold, so it is unobserved rather than measured.
//! * **`mem_mark_primary_se_core`'s secondary grouping** (`bwamem.cpp:1392`) —
//!   `XA` is emitted per group (`XA[secondary_all]`, `mem_gen_alt`), and
//!   `mem_reg2sam` writes one SAM record per group, so bwa's `XA` cap counts
//!   within a query region rather than over the whole list as this does. Not
//!   measurable from `tests/list_vs_bwa.rs`, which reads `XA` only off
//!   non-supplementary records.
//! * **`mem_patch_reg`** — the merge of two alignments across a long gap.
//! * **MAPQ** — not computed; `annotate_hits` does not read it.
//! * **supplementary records** — an alignment bwa would emit as one is reported
//!   here like any other, and pyseer discards bwa's (`bwa.py:57`). Together with
//!   the `XA` entries pyseer's CIGAR test rejects, this is the whole of the 42
//!   "missing" `tests/list_vs_bwa.rs` shows against bwa's raw list, and none of
//!   it reaches the output.
//!
//! The extension began as `block-aligner`, an X-drop kernel whose local score
//! agreed with bwa's `AS:i:` wherever both placed a k-mer at the same locus.
//! `ksw_extend` replaced it once it was ported for `gscore`, because it returns
//! everything the caller needs and running both was a second full DP over the
//! same rectangle. Measured over 256,895 extensions the two agree on all but
//! 104, and on those it is `block-aligner` that departs from bwa: its recurrence
//! clamps at zero and may restart inside the window, reporting a segment that
//! need not contain the seed, where an extension anchored at `h0` cannot.
//! Dropping it removed a divergence, 61% of the instructions this binary
//! retires, and the crate's last architecture-specific dependency.
//!
//! # Structure
//!
//! * **Seed.** `mem_collect_smem`'s three passes: every super-maximal exact
//!   match of at least `min_seed_len` bases; then each long, rare SMEM
//!   re-searched from its midpoint for the copies it hid; then a greedy tiling by
//!   short, moderately unique matches. All three read one table of left
//!   extensions, indexed by a match's right end, which is what an FM-index with
//!   no bidirectional `bwt_extend` can offer in place of `bwt_smem1a`'s forward
//!   walk. See `LocalAligner::left_extensions` and `SeedTable`.
//!
//!   This used to be a fixed-length lookup at every query offset, merged into
//!   maximal runs afterwards. That is strictly *more* sensitive than bwa — it
//!   reaches every 12-mer occurrence, including those inside a longer match that
//!   occurs elsewhere — and the surplus was visible in the output as four k-mers
//!   carrying loci `bwa mem` never reports.
//! * **Chain.** Seeds are grouped by diagonal `ref - query`. Nearby diagonals
//!   merge, which is what admits a gap. Both strands' chains then go through
//!   `mem_chain_flt` together, which drops the chains a stronger chain over the
//!   same query already explains and leaves the rest weight-descending.
//! * **Extend.** Every seed of a chain, longest first, unless an alignment
//!   already produced would only rediscover it. X-drop leftwards over the
//!   reversed prefixes then rightwards over the suffixes — that order, because
//!   the right extension's `h0` is the running total and `h0` decides the clip.
//! * **Filter.** Redundancy, then primary selection, then `XA` drop ratio and
//!   cap — bwa's order, because each stage is defined over the array the one
//!   before it produced.

use crate::annotate::fasta::revcomp;
use crate::annotate::fmindex::Reference;
use crate::annotate::intervals::Hit;

/// Alignment scoring, defaulting to `bwa mem`'s.
#[derive(Debug, Clone, Copy)]
pub struct Scoring {
    pub match_score: i8,
    pub mismatch: i8,
    /// Cost of opening a gap, *excluding* the first extension (bwa's `-O`).
    pub gap_open: i8,
    /// Cost per gap base (bwa's `-E`).
    pub gap_extend: i8,
    /// X-drop threshold (bwa's `-d`).
    pub x_drop: i32,
    /// Minimum score to report an alignment (bwa's `-T`).
    pub min_score: i32,
    /// Penalty for clipping the 5' end rather than extending to the query
    /// start, and the same for the 3' end (bwa's `-L 5,5`).
    ///
    /// bwa does not simply take the best local extension. It also computes the
    /// best score that *reaches the end of the query* and prefers that unless it
    /// falls more than this behind (`bwamem.cpp:2498`, `:2715`):
    ///
    /// ```c
    /// if (gscore <= 0 || gscore <= a->score - opt->pen_clip5) {
    ///     a->qb -= sp->qle; a->rb -= sp->tle;   // local
    /// } else {
    ///     a->qb = 0; a->rb -= sp->gtle;         // out to the query start
    /// }
    /// ```
    ///
    /// Without it the alignment stops at the local optimum, which is where the
    /// reported start disagreed with bwa on 219 of 2,418 alignments even though
    /// every score matched.
    pub pen_clip5: i32,
    pub pen_clip3: i32,
    /// How many qualifying loci may be reported before the list is dropped.
    ///
    /// bwa's `-h 5`, and the rule is all-or-nothing rather than a cap
    /// (`bwamem_extra.cpp`, `mem_gen_alt`):
    ///
    /// ```c
    /// if (cnt[r] > opt->max_XA_hits_alt || (!has_alt[r] && cnt[r] > opt->max_XA_hits)) continue;
    /// ```
    ///
    /// Past the limit no `XA` is emitted at all, so only the primary alignment
    /// survives. Reproduced: on this data bwa never reports more than five loci
    /// for a k-mer, while an uncapped list reached sixty-six.
    pub max_alt_hits: usize,
    /// Fraction of the best score an alternative locus must reach to be
    /// reported alongside it — bwa's `XA_drop_ratio`, `0.80` (`bwamem.cpp:130`).
    ///
    /// `1.0` reports only exact ties. bwa's 0.8 keeps the copies of a repeat
    /// family whose scores differ by a point or two, which exact equality drops.
    ///
    /// # It is an `f32` because bwa's is, and the width decides two k-mers here
    ///
    /// `opt->XA_drop_ratio` is declared `float` (`bwamem.h:100`) and
    /// `get_pri_idx` takes it as `double` (`bwamem_extra.cpp:122`), so the
    /// comparison is against `0.8f` *widened*, `0.800000011920928955078125`, not
    /// against the nearest double to 0.8:
    ///
    /// ```c
    /// if (k >= 0 && a[i].score >= a[k].score * XA_drop_ratio) return k;
    /// ```
    ///
    /// The gap between the two is 1.5e-8 and it is decisive whenever the ratio
    /// lands on an integer. Against a primary scoring 60, `60 * 0.8f` is
    /// 48.0000007 and a locus scoring exactly 48 is dropped; in `f64`,
    /// `60.0 * 0.8` rounds to exactly 48.0 and it is kept. Both cases occur on
    /// pyseer's data, and both went the wrong way before this was `f32`:
    /// `TGAGAGAAAGTCC...` gained FM211187:986131 (48 against 60) and
    /// `ATAGGCTCCATAA...` lost three loci, because the three score-40 alternatives
    /// `50 * 0.8f` excludes pushed its `XA` count from five to eight and past
    /// [`Scoring::max_alt_hits`], which is all-or-nothing.
    pub tie_fraction: f32,
}

impl Default for Scoring {
    fn default() -> Self {
        Self {
            match_score: 1,
            mismatch: -4,
            gap_open: 6,
            gap_extend: 1,
            x_drop: 100,
            min_score: 30,
            pen_clip5: 5,
            pen_clip3: 5,
            max_alt_hits: 5,
            tie_fraction: 0.8,
        }
    }
}

/// Tuning that is not part of the scoring model.
#[derive(Debug, Clone, Copy)]
pub struct Seeding {
    /// bwa's `-k`, `opt->min_seed_len`: the shortest exact match any pass keeps.
    ///
    /// **Not** the C default of 19 (`bwamem.cpp:123`). pyseer invokes
    /// `bwa mem -v 1 -k 8` (`bwa.py`), so 8 is the number parity is against, and
    /// it is what makes [`Seeding::split_len`] 12 rather than 29.
    pub min_seed_len: usize,
    /// Seeds occurring more often than this are skipped as uninformative.
    pub max_seed_occ: usize,
    /// Diagonals within this distance chain together, which is what allows a
    /// gap of up to this length.
    pub max_diag_drift: usize,
    /// Reference bases to make available on each side of the chain.
    pub flank: usize,
    /// Band width for the end-to-end pass (bwa's `-w 100`).
    pub band: usize,
    /// Chains to extend per strand, best-seeded first. A cap is needed because
    /// a repetitive query can seed thousands of diagonals, and extending all of
    /// them costs more than the answer is worth.
    pub max_chains: usize,
    /// bwa's `split_factor` (`bwamem.cpp:132`), the multiplier behind
    /// [`Seeding::split_len`].
    pub split_factor: f64,
    /// bwa's `split_width` (`bwamem.cpp:124`): an SMEM occurring more often than
    /// this is not re-seeded.
    ///
    /// The gate reads `p->s > opt->split_width` (`bwamem.cpp:699`), so it is the
    /// *occurrence count* of the SMEM being split, not a length.
    pub split_width: usize,
    /// bwa's `max_mem_intv` (`bwamem.cpp:121`): the third pass stops extending a
    /// short seed as soon as it occurs fewer than this many times.
    pub max_mem_intv: usize,
}

impl Default for Seeding {
    fn default() -> Self {
        Self {
            min_seed_len: 8,
            max_seed_occ: 500,
            max_diag_drift: 16,
            flank: 32,
            band: 100,
            max_chains: 64,
            split_factor: 1.5,
            split_width: 10,
            max_mem_intv: 20,
        }
    }
}

impl Seeding {
    /// bwa's `split_len` (`bwamem.cpp:639`):
    ///
    /// ```c
    /// int split_len = (int)(opt->min_seed_len * opt->split_factor + .499);
    /// ```
    ///
    /// The shortest SMEM worth re-seeding. With `-k 8` it is
    /// `(int)(8 * 1.5 + .499) == 12`, so on this data the length half of the
    /// re-seeding gate admits any SMEM of 12 bases or more and the occurrence
    /// half (`split_width`) is what selects.
    pub fn split_len(&self) -> usize {
        (self.min_seed_len as f64 * self.split_factor + 0.499) as usize
    }
}

/// bwa's 64-bit integer mix (`utils.h:117`, bwa-mem2, MIT).
fn hash_64(mut key: u64) -> u64 {
    key = key.wrapping_add(!(key << 32));
    key ^= key >> 22;
    key = key.wrapping_add(!(key << 13));
    key ^= key >> 8;
    key = key.wrapping_add(key << 3);
    key ^= key >> 15;
    key = key.wrapping_add(!(key << 27));
    key ^= key >> 31;
    key
}

/// One local alignment.
///
/// `hit` is the span pyseer *reports* — the query length placed at the alignment
/// start, see the note in `LocalAligner::extend_from`. The four extents below
/// are the alignment's own, bwa's `qb`/`qe`/`rb`/`re`, and they are what its
/// redundancy and chain tests are defined over. Reporting one and comparing the
/// other is not an inconsistency: bwa does the same.
#[derive(Debug, Clone)]
pub struct LocalHit {
    pub hit: Hit,
    pub score: i32,
    /// Query bases aligned, out of the query length.
    pub query_aligned: usize,
    /// Aligned query interval, half-open, in *forward* query coordinates.
    ///
    /// The reverse strand is searched by aligning the reverse complement, so the
    /// extension works in a flipped frame; these are converted back, because
    /// bwa's `qb`/`qe` are forward-frame and its overlap tests compare
    /// alignments that may differ in strand.
    pub qb: usize,
    pub qe: usize,
    /// Aligned reference interval, half-open, in forward contig coordinates.
    pub ab: u64,
    pub ae: u64,
}

/// Everything `ksw_extend2` reports for one extension (`ksw.cpp:432`).
///
/// All five are scores and extents *including* `h0`, as bwa's are, because the
/// clip test compares `gscore` against `score` and neither is meaningful shifted.
#[derive(Debug, Clone, Copy, Default)]
struct Ksw {
    /// Best local score, bwa's `a->score` and the value that becomes `AS:i:`.
    score: i32,
    /// Query and reference bases the local optimum consumed.
    qle: usize,
    tle: usize,
    /// Best score that consumes the *whole* query, and the reference it used.
    /// `gtle == 0` means no row ever did.
    gscore: i32,
    gtle: usize,
}

/// A reference prepared for local alignment.
pub struct LocalAligner<'a> {
    reference: &'a Reference,
    pub scoring: Scoring,
    pub seeding: Seeding,
}

/// A run of seeds on one diagonal of one contig.
struct Chain<'a> {
    contig: &'a str,
    /// Contig length, for clipping the window.
    contig_len: usize,
    /// `reference - query` for this chain.
    diag: i64,
    /// Maximal exact matches on `diag`, as `(query begin, length)`, ascending.
    ///
    /// bwa's `mem_seed_t`, and the length is load-bearing twice over. It is the
    /// `h0` the extension starts from (`bwamem.cpp:2232`, `s->len * opt->a`), and
    /// it is the key the seed loop orders by (`:2189`).
    ///
    /// The three seeding passes can land two matches on one diagonal that
    /// overlap or abut — a re-seeded match sits inside the SMEM that spawned it,
    /// and on the SMEM's own diagonal that is one exact match, not two.
    /// [`LocalAligner::merge_runs`] collapses those, which is what makes `s->len`
    /// mean what bwa means by it.
    seeds: Vec<(usize, usize)>,
    /// Bases this chain's seeds cover — `mem_chain_weight`.
    weight: usize,
}

/// The exact-match counts every seeding pass is a question about.
///
/// bwa indexes the reference *and its reverse complement* in one FMD-index, so
/// its `p->s` — the number `min_intv`, `split_width`, `max_mem_intv` and
/// `max_occ` are all compared against — counts a match on either strand. This
/// index covers the forward text only ([`crate::annotate::fmindex`]) and the
/// aligner reaches the other strand by aligning the reverse complement of the
/// query. Two forward tables recover bwa's count exactly:
///
/// ```text
/// occ_fmd(P) = occ_T(P) + occ_T(revcomp(P))
/// ```
///
/// and `occ_T(revcomp(query[b..e]))` is `occ_T(rc[n - e .. n - b])`, one cell of
/// the table built for `rc = revcomp(query)`. Seeds are still placed only at the
/// forward-text occurrences; a match present only on the other strand seeds
/// nothing here, because the other strand's pass is where it belongs.
///
/// # This is not bookkeeping, it decides which matches are SMEMs
///
/// A match is an SMEM when no *longer* match containing it occurs at all, and
/// "at all" is the two-strand count. On the reverse strand of
/// `TCATTAGCAATAGCTGTAAAGGCACGAATCATTTGCGTCTGGGTCACTGAAATCC...`, `q[5..16)`
/// occurs twice in the forward text while `q[4..16)` and `q[5..17)` occur not at
/// all — forward-only counts make it an SMEM. But `q[4..17)` does occur, once, on
/// the other strand, so for bwa `q[5..16)` is a contained match and never a seed.
/// Seeding it anyway cost the port bwa's primary on that k-mer: the extra anchor
/// produced a second alignment scoring 45, tied with the one bwa reports, and
/// `mem_sort_dedup_patch` kept the wrong one of the two.
struct SeedTable<'t> {
    /// `fwd.col(e)[j]`: interval of `query[e - 1 - j .. e]` in the forward text.
    fwd: &'t ExtTable,
    /// The same for `revcomp(query)`, which is where the other strand's count is.
    rev: &'t ExtTable,
    /// Query length, for mirroring an interval into the `rev` frame.
    n: usize,
}

/// [`LocalAligner::left_extensions`]'s output: one ragged column per right end.
///
/// Flat rather than `Vec<Vec<_>>`. A column holds about eleven intervals against
/// a 2.2 Mb reference, so a per-column `Vec` reaches that through three
/// reallocations, and a hundred-base query pays for some three hundred
/// allocate/free pairs per table. Two allocations for the whole table instead is
/// worth 1.4% of the `--cpu 1` run's cycles, 8.43 G to 8.31 G; on wall clock
/// that is inside the noise at 3.35 s against 3.34 s. It retires slightly *more*
/// instructions than the nested version — the bounds arithmetic is not free —
/// and still wins, which is the measure of what the allocator was costing.
struct ExtTable {
    /// Columns end to end; column `e` is `data[bounds[e]..bounds[e + 1]]`.
    data: Vec<(usize, usize)>,
    /// `n + 2` offsets into `data`.
    bounds: Vec<usize>,
}

impl ExtTable {
    #[inline]
    fn col(&self, e: usize) -> &[(usize, usize)] {
        &self.data[self.bounds[e]..self.bounds[e + 1]]
    }
}

/// The two tables a query needs, owned, so that both strands can borrow them.
///
/// A query and its reverse complement need the *same* pair — the minus strand
/// simply reads them with the roles exchanged — so the pair is built once per
/// query and viewed twice, rather than per strand. See [`LocalAligner::seed_table`].
struct SeedTables {
    fwd: ExtTable,
    rev: ExtTable,
    n: usize,
}

impl SeedTables {
    /// Counts in the frame these were built in.
    fn plus(&self) -> SeedTable<'_> {
        SeedTable {
            fwd: &self.fwd,
            rev: &self.rev,
            n: self.n,
        }
    }

    /// Counts in the reverse-complement frame: the same two, exchanged.
    fn minus(&self) -> SeedTable<'_> {
        SeedTable {
            fwd: &self.rev,
            rev: &self.fwd,
            n: self.n,
        }
    }
}

impl SeedTable<'_> {
    #[inline]
    fn cell(t: &ExtTable, e: usize, b: usize) -> Option<(usize, usize)> {
        t.col(e).get(e - 1 - b).copied()
    }

    /// bwa's `p->s` for `query[b..e]`.
    #[inline]
    fn count(&self, b: usize, e: usize) -> usize {
        let span = |iv: Option<(usize, usize)>| iv.map_or(0, |(lo, hi)| hi - lo);
        span(Self::cell(self.fwd, e, b)) + span(Self::cell(self.rev, self.n - b, self.n - e))
    }

    /// Forward-text interval of `query[b..e]`; empty when it occurs only on the
    /// other strand.
    fn interval(&self, b: usize, e: usize) -> (usize, usize) {
        Self::cell(self.fwd, e, b).unwrap_or((0, 0))
    }

    /// `bwt_smem1`'s backward half: the longest match ending at `e` that still
    /// occurs `min_intv` times, as `(query begin, count)`.
    ///
    /// Left-maximal by construction — one more base to the left would drop the
    /// count below `min_intv` — and since counts only fall as a match grows, the
    /// qualifying begins are a run down from `e - 1` and the scan stops at the
    /// first failure. A non-ACGT base needs no test of its own: both tables
    /// truncate at one, so the count there is 0.
    fn longest_at(&self, e: usize, min_intv: usize) -> Option<(usize, usize)> {
        let mut best = None;
        for b in (0..e).rev() {
            let s = self.count(b, e);
            if s < min_intv {
                break;
            }
            best = Some((b, s));
        }
        best
    }
}

impl<'a> LocalAligner<'a> {
    pub fn new(reference: &'a Reference) -> Self {
        Self {
            reference,
            scoring: Scoring::default(),
            seeding: Seeding::default(),
        }
    }

    /// Align one query, returning the loci `annotate_hits` would report.
    ///
    /// Note what this is not: it is not bwa's alignment list. It is what pyseer
    /// keeps of that list — the primary plus the `XA` entries surviving
    /// `XA_drop_ratio`, the `max_XA_hits` cap and pyseer's own CIGAR-equality test.
    /// Alignments bwa would emit as *supplementary* records are absent, because
    /// `bwa_iter` discards them (`bwa.py:57`), and they outnumber the `XA` entries
    /// on this data: measured against bwa's full list, 41 of 53 apparent losses
    /// are supplementary records that pyseer never reports either.
    ///
    /// Keeping that straight matters, because the two views move in opposite
    /// directions. Agreement with bwa's list and agreement with pyseer's output are
    /// different measurements, and only the second is the deliverable.
    pub fn align(&self, query: &[u8]) -> Vec<LocalHit> {
        self.align_with_id(query, 0)
    }

    /// As [`Self::align`], but told which read this is.
    ///
    /// The index is the query's 0-based position in the input, which is what bwa
    /// hashes to break a score tie: `a[i].hash = hash_64(id + i)` with
    /// `id = n_processed + i` (`bwamem.cpp:1325`, `:1428`). Passing the wrong
    /// index only changes which of several equal-scoring loci is called primary,
    /// and that is exactly what has to match.
    pub fn align_with_id(&self, query: &[u8], read_index: u64) -> Vec<LocalHit> {
        let mut all = self.collect_alignments(query);
        if all.is_empty() {
            return all;
        }
        // From here the pipeline follows bwa's, in bwa's order, because each
        // stage is defined over the array the stage before it produced:
        //
        //   mem_sort_dedup_patch  -> mem_mark_primary_se -> mem_gen_alt
        //   (drop redundant)         (hash, pick primary)  (XA drop ratio, cap)
        //
        // The `XA_drop_ratio` filter used to run *first*, which was wrong in a way
        // that is invisible in the filter's own output: it shortens the array
        // before the hashes are stamped over it, so it silently moves every index
        // the tie-break depends on.

        // Several diagonals can converge on exactly the same span.
        all.sort_by(|a, b| {
            a.hit
                .seqid
                .cmp(&b.hit.seqid)
                .then(a.hit.start.cmp(&b.hit.start))
                .then(a.hit.strand.cmp(&b.hit.strand))
        });
        all.dedup_by(|a, b| a.hit == b.hit);
        self.dedup_redundant(&mut all);

        // Which locus is primary, as bwa decides it.
        //
        // Two orderings, and the second depends on the first.
        // `mem_sort_dedup_patch` leaves the array in `alnreg_slt` order — score
        // descending, then `rb` ascending, then `qb` (`bwamem.cpp:152`) — and
        // `mem_mark_primary_se` then stamps `hash_64(id + i)` onto entry `i` of
        // *that* order before re-sorting by `alnreg_hlt`: score descending,
        // `is_alt` ascending, hash ascending (`:1428`, `:155`).
        //
        // So the hash is not a property of an alignment. It is a property of
        // where the alignment sat beforehand, which makes the first ordering
        // load-bearing: get it wrong and a tie resolves to the wrong locus with
        // no other symptom.
        //
        // Sorting on the forward coordinate bwa *reports* is wrong, which is
        // what made a first attempt at this worse rather than better. See
        // `Self::rb_key`.
        all.sort_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| self.rb_key(a).cmp(&self.rb_key(b)))
        });
        // `is_alt` is always false here — annotation references carry no ALT
        // contigs — so the middle key of `alnreg_hlt` drops out.
        let hashes: Vec<u64> = (0..all.len())
            .map(|i| hash_64(read_index.wrapping_add(i as u64)))
            .collect();
        let mut order: Vec<usize> = (0..all.len()).collect();
        order.sort_by(|&x, &y| {
            all[y]
                .score
                .cmp(&all[x].score)
                .then(hashes[x].cmp(&hashes[y]))
        });
        let mut sorted: Vec<LocalHit> = order.into_iter().map(|i| all[i].clone()).collect();

        // `mem_mark_primary_se_core`: group the alignments by query overlap, so
        // "secondary" means what bwa means by it.
        let secondary = self.mark_secondary(&sorted, query.len());
        // Only the first group survives, because only the first group reaches
        // pyseer. See `Self::mark_secondary`.
        let mut keep: Vec<bool> = secondary.iter().map(|&s| s == Some(0)).collect();
        keep[0] = true;

        // `mem_gen_alt`: an alternative is listed only if it scores within
        // `XA_drop_ratio` of *the primary it is secondary to* — `get_pri_idx`
        // compares against `a[secondary_all]`, not against the global best. Here
        // that is `sorted[0]` for everything still kept.
        //
        // ```c
        // if (k >= 0 && a[i].score >= a[k].score * XA_drop_ratio) return k;
        // ```
        //
        // Written as the C writes it — `int >= double`, no rounding of the
        // threshold to an integer — because a locus scoring exactly the ratio is
        // decided by the last bit of `0.8f`. See [`Scoring::tie_fraction`].
        let cutoff = sorted[0].score as f64 * self.scoring.tie_fraction as f64;
        for (i, k) in keep.iter_mut().enumerate() {
            if i > 0 && (sorted[i].score as f64) < cutoff {
                *k = false;
            }
        }
        let mut i = 0usize;
        sorted.retain(|_| {
            let k = keep[i];
            i += 1;
            k
        });

        // Past bwa's limit the alternatives are dropped wholesale, not trimmed,
        // leaving the primary alone. See `Scoring::max_alt_hits`.
        if sorted.len().saturating_sub(1) > self.scoring.max_alt_hits {
            sorted.truncate(1);
        }

        // pyseer's own filter, applied strictly after everything of bwa's: an `XA`
        // entry is kept only when its CIGAR *string* equals the primary's
        // (`bwa.py:91`, `if cigar == sam_fields[5]`). `--aligner external` does it
        // by literal string comparison over bwa's output (`mem.rs:184`), and doing
        // it here is the same rule expressed in the quantities available.
        //
        // The order is not cosmetic, and putting this before the cap was wrong in a
        // way the filter's own output cannot show. bwa counts `cnt[r]` over the
        // secondaries *it* would emit, CIGAR notwithstanding, and suppresses `XA`
        // wholesale past five; pyseer then filters whatever survived. Filter first
        // and a query with four matching and three mismatching secondaries keeps
        // five loci where bwa emits no `XA` at all and pyseer reports one. Measured:
        // that inversion showed up as extra alignments rising from 6 to 41, which
        // is impossible for a step that only removes — and that impossibility is
        // what located it.
        //
        // Every alignment this aligner produces has the shape `xS yM zS`: the
        // extension records how much query and how much reference it consumed and
        // nothing between, so there is no traceback and no interior operator. Two
        // such strings are equal exactly when `x`, `y` and `z` agree, which is the
        // clip offsets and the reference span. Comparing the span as well is what
        // stops a gapped alignment passing as an ungapped one of the same query
        // extent.
        //
        // The offsets are taken in each record's *own* orientation, because that is
        // the frame bwa writes the CIGAR in and pyseer compares the strings without
        // regard to strand: a primary `58M42S` and an `XA` entry `42S53M5S` on the
        // other strand are unequal as strings even where they align as much query.
        let shape = |h: &LocalHit| -> (usize, usize, u64) {
            let (b, e) = if h.hit.strand == '+' {
                (h.qb, h.qe)
            } else {
                (query.len() - h.qe, query.len() - h.qb)
            };
            (b, e, h.ae - h.ab)
        };
        let primary_shape = shape(&sorted[0]);
        let mut first = true;
        sorted.retain(|h| {
            let keep = first || shape(h) == primary_shape;
            first = false;
            keep
        });
        sorted
    }

    /// Every alignment the seeding and extension produce, before any filtering.
    ///
    /// Both strands feed one list, as bwa's `mem_alnreg_v` does, so a seed on the
    /// reverse strand is tested against forward alignments too. That costs
    /// nothing and it is what makes `extend_chain_seeds`'s coverage test mean
    /// what bwa's means.
    ///
    /// The two strands' chains go into *one* list before `mem_chain_flt` runs and
    /// stay in it for the extension, which is a change of order and not only of
    /// membership. bwa has a single `mem_chain_v` per read — its seeds are all
    /// forward-query offsets against a forward+revcomp reference — so its chains
    /// arrive at `mem_chain2aln` interleaved by weight across strands. Extending
    /// one strand to exhaustion and then the other, as this used to, gives every
    /// forward chain priority over the best reverse one in `seed_covered`.
    fn collect_alignments(&self, query: &[u8]) -> Vec<LocalHit> {
        let mut out: Vec<LocalHit> = Vec::new();
        let rc = revcomp(query);
        // One pair of tables for both strands — see [`Self::seed_table`].
        let tables = self.seed_table(query);
        let mut chains: Vec<(char, Chain<'a>)> = Vec::new();
        for (strand, q, table) in [
            ('+', query, tables.plus()),
            ('-', rc.as_slice(), tables.minus()),
        ] {
            chains.extend(self.chains_from(q, &table).into_iter().map(|c| (strand, c)));
        }
        self.chain_flt(&mut chains, query.len());
        for (strand, chain) in &chains {
            let q = if *strand == '+' { query } else { rc.as_slice() };
            self.extend_chain_seeds(chain, q, *strand, &mut out);
        }
        out
    }

    /// Replay the seed loop for one strand, narrating every decision.
    ///
    /// The coverage test is the one stage whose effect cannot be read off the
    /// output: a skipped seed leaves no trace. This records which alignment did
    /// the covering, so "an anchor reaches bwa's start yet the list lacks it" can
    /// be resolved to a specific earlier alignment rather than guessed at.
    pub fn trace_seed_loop(&self, query: &[u8], strand: char) -> Vec<String> {
        let mut log = Vec::new();
        let mut produced: Vec<LocalHit> = Vec::new();
        for (ci, chain) in self.chains(query).into_iter().enumerate() {
            log.push(format!(
                "chain[{ci}] {} diag={} anchors={} weight={}",
                chain.contig,
                chain.diag,
                chain.seeds.len(),
                chain.weight
            ));
            let mut order: Vec<usize> = (0..chain.seeds.len()).collect();
            order.sort_by_key(|&i| (chain.seeds[i].1, i));
            for &i in order.iter().rev() {
                let (q0, len) = chain.seeds[i];
                if self.seed_covered(&chain, q0, len, strand, query.len(), &produced) {
                    // Name the culprit: the first produced alignment the test
                    // accepts, found by re-running it against one at a time.
                    let by = produced
                        .iter()
                        .position(|p| {
                            self.seed_covered(
                                &chain,
                                q0,
                                len,
                                strand,
                                query.len(),
                                std::slice::from_ref(p),
                            )
                        })
                        .map(|i| {
                            format!(
                                "{}:{}{} score={} ab..ae={}..{}",
                                produced[i].hit.seqid,
                                produced[i].hit.start,
                                produced[i].hit.strand,
                                produced[i].score,
                                produced[i].ab,
                                produced[i].ae
                            )
                        })
                        .unwrap_or_else(|| "?".into());
                    log.push(format!("  q0={q0} len={len} skipped, covered by {by}"));
                    continue;
                }
                match self.extend_from(&chain, q0, len, query, strand) {
                    Some(h) => {
                        log.push(format!(
                            "  q0={q0} len={len} -> {}:{} score={} ab..ae={}..{} qb..qe={}..{}",
                            h.hit.seqid, h.hit.start, h.score, h.ab, h.ae, h.qb, h.qe
                        ));
                        produced.push(h);
                    }
                    None => log.push(format!("  q0={q0} len={len} -> nothing")),
                }
            }
        }
        log
    }

    /// The alignment list before and after the redundancy pass, for diagnosis.
    ///
    /// Which of the two a locus is missing from says which stage dropped it, and
    /// that is the difference between a seeding problem and a dedup problem.
    pub fn align_stages(&self, query: &[u8]) -> (Vec<LocalHit>, Vec<LocalHit>) {
        let mut all = self.collect_alignments(query);
        all.sort_by(|a, b| {
            a.hit
                .seqid
                .cmp(&b.hit.seqid)
                .then(a.hit.start.cmp(&b.hit.start))
                .then(a.hit.strand.cmp(&b.hit.strand))
        });
        all.dedup_by(|a, b| a.hit == b.hit);
        let before = all.clone();
        self.dedup_redundant(&mut all);
        (before, all)
    }

    /// Raw left/right extension numbers for one anchor, for diagnosis.
    ///
    /// `(local score, qle, tle, gscore, gtle)` for the left extension;
    /// `gscore`/`gtle` are `-1`/`0` when the end-to-end pass was refused.
    pub fn diagnose_left(
        &self,
        query: &[u8],
        qpos: usize,
        seed_len: usize,
        rpos: usize,
        contig: &str,
    ) -> Option<(i32, usize, usize, i32, usize)>
    {
        let seq = self.reference.contig_seq(contig)?;
        let ql: Vec<u8> = query[..qpos].iter().rev().copied().collect();
        let rl_start = rpos.saturating_sub(ql.len() + self.seeding.flank);
        let rl: Vec<u8> = seq[rl_start..rpos].iter().rev().copied().collect();
        // The left extension's `h0`, as `extend_from` passes it.
        let seed_score = seed_len as i32 * self.scoring.match_score as i32;
        let k = self.ksw_extend(&ql, &rl, self.seeding.band, seed_score);
        Some((k.score - seed_score, k.qle, k.tle, k.gscore, k.gtle))
    }

    /// Per-anchor extension results for the chain on a given diagonal.
    ///
    /// `(anchor query offset, score, reported start)`. `extend` collapses these
    /// with a max over the score, so when several tie it matters which one the
    /// max returns.
    pub fn diagnose_anchors(
        &self,
        query: &[u8],
        strand: char,
        diag: i64,
    ) -> Vec<(usize, usize, i32, u64)> {
        self.chains(query)
            .into_iter()
            .filter(|c| c.diag == diag)
            .flat_map(|c| {
                c.seeds
                    .iter()
                    .filter_map(|&(q0, len)| {
                        self.extend_from(&c, q0, len, query, strand)
                            .map(|h| (q0, len, h.score, h.hit.start))
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Every seed the three passes produce, before chaining.
    ///
    /// `(contig, reference offset, query begin, length, pass)`, with the pass
    /// numbered 1, 2 or 3 for SMEM collection, re-seeding and `bwt_seed_strategy1`
    /// respectively. The seeding is the one stage whose output is invisible
    /// downstream — chaining, the coverage test and the redundancy pass each
    /// discard some of it — so "bwa reports this locus and this does not" cannot
    /// be attributed without reading it directly.
    ///
    /// The case it was written for is the re-seeding one: whether `q[0..47)` at
    /// 681656 is seeded and 986131 is not is decidable here in one call, and it
    /// is the check that says `min_intv = p->s + 1` was ported right. Every other
    /// symptom of getting that wrong shows up only at the far end of the
    /// pipeline, as one k-mer with one extra or missing locus.
    pub fn diagnose_seeds(&self, query: &[u8]) -> Vec<(String, usize, usize, usize, u8)> {
        let tables = self.seed_table(query);
        let table = tables.plus();
        let smems = self.collect_smem(&table);
        let mut out = Vec::new();
        for (pass, raw) in [1u8, 2, 3].into_iter().zip([
            {
                let mut v = Vec::new();
                for &(b, e, s) in &smems {
                    if s <= self.seeding.max_seed_occ {
                        let (lo, hi) = table.interval(b, e);
                        self.push_seed(lo, hi, b, e - b, &mut v);
                    }
                }
                v
            },
            {
                let mut v = Vec::new();
                self.reseed_smems(&table, &smems, &mut v);
                v
            },
            {
                let mut v = Vec::new();
                self.seed_short(query, &table, &mut v);
                v
            },
        ]) {
            for (name, _, diag, q0, len) in raw {
                out.push((name.to_string(), (diag + q0 as i64) as usize, q0, len, pass));
            }
        }
        out
    }

    /// Chains this query produced, for diagnosing a missing alignment.
    ///
    /// `(contig, diagonal, anchor count, weight, extension score)` per chain,
    /// in the order they are extended. Not part of the alignment path; it exists
    /// because "the locus is missing from the report" has several possible
    /// causes and they are only distinguishable from here.
    pub fn diagnose(&self, query: &[u8], strand: char) -> Vec<(String, i64, usize, usize, Option<i32>)> {
        self.chains(query)
            .into_iter()
            .map(|c| {
                // The real path, so a diagnosis reflects what `align` does: the
                // seeds are walked in `mem_chain2aln`'s order with its coverage
                // test, rather than scored independently.
                let mut produced = Vec::new();
                self.extend_chain_seeds(&c, query, strand, &mut produced);
                let score = produced.into_iter().map(|h| h.score).max();
                (c.contig.to_string(), c.diag, c.seeds.len(), c.weight, score)
            })
            .collect()
    }

    /// Seed and chain, best-supported chains first.
    ///
    /// `mem_collect_intv` (`bwamem.cpp:626`) in three passes, and the order is
    /// forced: the second pass's input is the first pass's SMEM array.
    fn chains(&self, query: &[u8]) -> Vec<Chain<'a>> {
        let tables = self.seed_table(query);
        self.chains_from(query, &tables.plus())
    }

    /// [`Self::chains`] over a table the caller already has.
    ///
    /// The split exists so `collect_alignments` can pay for the tables once and
    /// hand the same pair to both strands; nothing else about the pass differs.
    fn chains_from(&self, query: &[u8], table: &SeedTable<'_>) -> Vec<Chain<'a>> {
        // `if (seq_[l].l_seq < opt->min_seed_len) continue;` (`bwamem.cpp:843`).
        if query.len() < self.seeding.min_seed_len {
            return Vec::new();
        }
        let smems = self.collect_smem(table);
        // `(contig, contig length, diagonal, query offset, match length)` for
        // every occurrence of every seed. The diagonal is offset by the query
        // position so it cannot go negative, and the length is bwa's `s->len`.
        let mut raw: Vec<(&'a str, usize, i64, usize, usize)> = Vec::new();
        for &(b, e, s) in &smems {
            if s > self.seeding.max_seed_occ {
                continue;
            }
            let (lo, hi) = table.interval(b, e);
            self.push_seed(lo, hi, b, e - b, &mut raw);
        }
        self.reseed_smems(table, &smems, &mut raw);
        self.seed_short(query, table, &mut raw);
        if raw.is_empty() {
            return Vec::new();
        }
        raw.sort_by(|a, b| {
            a.0.cmp(b.0)
                .then(a.2.cmp(&b.2))
                .then(a.3.cmp(&b.3))
                .then(a.4.cmp(&b.4))
        });
        // Three passes can find the same occurrence of the same match; bwa's
        // `sortSMEMs` (`bwamem.cpp:783`) leaves duplicates in too, but they cost
        // a redundant extension here where they cost bwa only a tree insert.
        raw.dedup();

        // Merge runs of near-identical diagonals on the same contig.
        //
        // Each candidate is compared against the diagonal the chain *started*
        // on, not against its immediate predecessor. Comparing to the
        // predecessor merges transitively: a dense field of spurious diagonals
        // spaced under the drift limit collapses into one chain covering a wide
        // diagonal range, and its anchor — taken from the first seed — can sit
        // nowhere near the real alignment. That is not hypothetical; with a
        // 10-base seed on a 2.2 Mb reference it swallowed the true diagonal
        // often enough to lose alignments a 12-base seed found, which is the
        // wrong way round for a more sensitive seed.
        let mut chains: Vec<Chain<'a>> = Vec::new();
        let drift = self.seeding.max_diag_drift as i64;
        let mut i = 0usize;
        while i < raw.len() {
            let (name, clen, diag, q0, l0) = raw[i];
            let mut j = i + 1;
            // Every seed of this chain, as `(query offset, reference offset,
            // length)`, for the weight below; `qs` keeps only those usable as
            // anchors.
            let mut members: Vec<(usize, usize, usize)> =
                vec![(q0, (diag + q0 as i64) as usize, l0)];
            let mut qs = vec![(q0, l0)];
            while j < raw.len() && raw[j].0 == name && (raw[j].2 - diag).abs() <= drift {
                let (_, _, d, q, l) = raw[j];
                members.push((q, (d + q as i64) as usize, l));
                // Only seeds exactly on `diag` are usable as anchors; the
                // drifted ones still count as support for extending here.
                if d == diag {
                    qs.push((q, l));
                }
                j += 1;
            }
            let weight = self.chain_weight(&mut members);
            chains.push(Chain {
                contig: name,
                contig_len: clen,
                diag,
                seeds: Self::merge_runs(&qs),
                weight,
            });
            i = j;
        }
        // Weight-descending here is not the ordering the extension consumes —
        // `chain_flt` re-establishes that across both strands at once, which a
        // per-strand sort cannot. It is only what makes `max_chains` a defined
        // cut: the cap is this aligner's cost guard, not bwa's, and it has to
        // keep the best-supported diagonals rather than an arbitrary 64.
        chains.sort_by(|a, b| b.weight.cmp(&a.weight));
        chains.truncate(self.seeding.max_chains);
        chains
    }

    /// Is this base one the index can match at all?
    ///
    /// The reference folds every non-ACGT symbol to `N` and `N` is a real symbol
    /// of the index alphabet, so a match containing one would pair against a run
    /// of reference `N`s. bwa stops a walk dead at an ambiguous base — the
    /// `else` arm of every seeding loop in `bwamem.cpp` — which is the same rule.
    fn base_ok(b: u8) -> bool {
        matches!(b, b'A' | b'C' | b'G' | b'T')
    }

    /// Record every occurrence of one exact match as a chainable seed.
    ///
    /// bwa *subsamples* an over-frequent interval rather than dropping it
    /// (`bwamem.cpp:875`, `step = p->s > opt->max_occ? p->s / opt->max_occ : 1`);
    /// the callers here drop it instead, which is a difference that predates the
    /// SMEM port and is untouched by it.
    fn push_seed(
        &self,
        lo: usize,
        hi: usize,
        q0: usize,
        len: usize,
        raw: &mut Vec<(&'a str, usize, i64, usize, usize)>,
    ) {
        // Bound to `'a` through the field rather than through `&self`, so the
        // contig names outlive this call the way `Chain<'a>` needs them to.
        let r: &'a Reference = self.reference;
        for p in r.positions(lo, hi) {
            if let Some((name, local, clen)) = r.contig_of(p) {
                raw.push((name, clen, local as i64 - q0 as i64, q0, len));
            }
        }
    }

    /// Both halves of bwa's occurrence count for one query — see [`SeedTable`].
    ///
    /// One pair per query, not per strand. The minus strand's pair is this one
    /// exchanged, so building it per strand repeated both halves: four builds
    /// where two say everything. `left_extensions` was 19.3% of a `--cpu 1`
    /// profile before this and half that after, and the run went from 3.74 s to
    /// 3.35 s — 9.39 G cycles to 8.43 G.
    fn seed_table(&self, query: &[u8]) -> SeedTables {
        SeedTables {
            fwd: self.left_extensions(query),
            rev: self.left_extensions(&revcomp(query)),
            n: query.len(),
        }
    }

    /// Every left-maximal match of the query, indexed by its right end.
    ///
    /// `out[e][j]` is the suffix-array interval of `query[e - 1 - j .. e]`, so a
    /// column runs from the single base at `e - 1` outwards and stops at the
    /// first `j` whose match is absent or whose next base is not ACGT. Past the
    /// end of a column the count is not unknown but zero: a match that is absent
    /// stays absent however far it grows, which is why [`SeedTable`] can read a
    /// missing cell as 0 rather than having to resume the walk.
    ///
    /// # Why a table and not a walk
    ///
    /// `bwt_smem1a` collects right endpoints by driving an FMD-index *forward*
    /// from a position and then finds each left end by backward extension. This
    /// index is unidirectional, so the forward half is unavailable; what is
    /// available is [`Reference::extend_left`], one base of backward search at
    /// O(1). Building a column per right end turns all of SMEM collection into
    /// that one primitive, and every pass then reads the table instead of
    /// re-searching. The alternative — a whole-pattern [`Reference::interval`]
    /// per `(b, e)` — costs a factor of the match length more, and the attempt
    /// that did it that way for the re-seeding pass alone measured 3.4x on the
    /// end-to-end run.
    ///
    /// The table is not large. A column's length is the longest match ending
    /// there, which against 2.2 Mb of DNA is about `log_4(2.2e6) ~ 11` bases
    /// unless the query really is repetitive, so this is O(query length) entries
    /// in practice and O(query length squared) at worst. That estimate is also
    /// what the initial capacity below is drawn from — a column that overruns it
    /// only costs the growth the old per-column `Vec` paid unconditionally.
    fn left_extensions(&self, query: &[u8]) -> ExtTable {
        let n = query.len();
        let mut data: Vec<(usize, usize)> = Vec::with_capacity(n * 16);
        let mut bounds: Vec<usize> = Vec::with_capacity(n + 2);
        bounds.push(0);
        bounds.push(0); // `e = 0`: no match ends before the query starts.
        let order = Reference::tabulated_order();
        for e in 1..=n {
            let mut iv = self.reference.whole();
            let mut b = e;
            // The first `order` steps of this descent are the same for every
            // right end that ends in the same word, so the reference holds them
            // tabulated and this reads them instead of re-walking. `dead`
            // records that the walk ended inside the table — an absent word, or
            // a base the index cannot match — so the loop after it does not
            // resume a match that is already over.
            let mut code = 0usize;
            let mut dead = false;
            while e - b < order && b > 0 {
                let Some(c) = Reference::base_code(query[b - 1]) else {
                    dead = true;
                    break;
                };
                code |= c << (2 * (e - b));
                b -= 1;
                match self.reference.tabulated(e - b, code) {
                    Some(next) => {
                        iv = next;
                        data.push(iv);
                    }
                    None => {
                        dead = true;
                        break;
                    }
                }
            }
            while !dead && b > 0 {
                b -= 1;
                if !Self::base_ok(query[b]) {
                    break;
                }
                match self.reference.extend_left(iv, query[b]) {
                    Some(next) => {
                        iv = next;
                        data.push(iv);
                    }
                    None => break,
                }
            }
            bounds.push(data.len());
        }
        ExtTable { data, bounds }
    }

    /// First pass: every SMEM of the query, as `(qbeg, qend, lo, hi)`.
    ///
    /// ```c
    /// while (x < len) {
    ///     if (seq[x] < 4) {
    ///         x = bwt_smem1(bwt, len, seq, x, 1, &a->mem1, a->tmpv);
    ///         for (i = 0; i < a->mem1.n; ++i) {
    ///             bwtintv_t *p = &a->mem1.a[i];
    ///             int slen = (uint32_t)p->info - (p->info>>32);
    ///             if (slen >= opt->min_seed_len) kv_push(bwtintv_t, a->mem, *p);
    ///         }
    ///     } else ++x;
    /// }
    /// ```
    ///
    /// bwa walks positions and asks for the SMEMs covering each; the union over
    /// all positions is the SMEM set of the query, which is what this computes
    /// directly. Writing `b(e)` for [`SeedTable::longest_at`] with
    /// `min_intv = 1`, a match is an SMEM exactly when it is `(b(e), e)` for some
    /// `e` — that is left-maximality — and when growing it rightwards forces its
    /// left end up, `b(e + 1) > b(e)` — that is right-maximality. No containment
    /// test is needed, unlike `bwt_smem1a`'s explicit "skip contained matches"
    /// guard: `b` is non-decreasing in `e`, so the emitted intervals nest in
    /// neither direction. The `min_seed_len` filter is applied afterwards, as in
    /// the C, because a short SMEM still shadows the matches inside it.
    ///
    /// # What this is not
    ///
    /// It replaces a fixed-length lookup at every query offset. That was
    /// strictly *more* sensitive than bwa — it reached every 12-mer occurrence,
    /// including the ones sitting inside a longer match that occurs elsewhere —
    /// and the surplus was visible in the output: four loci across four k-mers
    /// that `bwa mem` never reports.
    ///
    /// Returns `(qbeg, qend, s)` with `s` bwa's occurrence count; the loci come
    /// from [`SeedTable::interval`], which is the forward-text half of it.
    fn collect_smem(&self, table: &SeedTable) -> Vec<(usize, usize, usize)> {
        let n = table.n;
        let mut out = Vec::new();
        // `b(e + 1)` is `b(e)` of the next turn, so it is walked once and carried
        // rather than asked for twice. Each walk is a column of this table and a
        // scattered read of the other strand's, so the second ask was not free:
        // carrying it, here and in `reseed_smems`, took `--cpu 1` from 3.24 s to
        // 3.14 s and retired 1.2 G fewer instructions, 30.7 G to 29.5 G.
        let mut cur = table.longest_at(1, 1);
        for e in 1..=n {
            let this = cur;
            cur = if e < n { table.longest_at(e + 1, 1) } else { None };
            let Some((b, s)) = this else {
                continue;
            };
            // Contained in the match one base to the right, so not maximal.
            if cur.is_some_and(|(b2, _)| b2 <= b) {
                continue;
            }
            if e - b < self.seeding.min_seed_len {
                continue;
            }
            out.push((b, e, s));
        }
        out
    }

    /// Second pass: re-seed inside a long, rare SMEM (`bwamem.cpp:695`).
    ///
    /// ```c
    /// for (int64_t i=0; i<num_smem1; i++) {
    ///     SMEM *p = &matchArray[i];
    ///     int start = p->m, end = p->n +1;
    ///     if (end - start < split_len || p->s > opt->split_width) continue;
    ///     query_pos_ar[pos] = (end + start)>>1;
    ///     min_intv_ar[pos] = p->s + 1;
    ///     pos ++;
    /// }
    /// fmi->getSMEMsOnePosOneThread(..., query_pos_ar, min_intv_ar, ...,
    ///                              opt->min_seed_len, ...);
    /// ```
    ///
    /// This is why bwa's seed set is not the SMEM set, and the difference is
    /// exactly the four k-mers the every-offset seeding used to get wrong. Take
    /// the reverse strand of
    /// `TGAGAGAAAGTCCAATAAGTCTTTCCATAATAAAACGGGTTCTATAATATTTGTAGTGG...` against
    /// `Spn23F.fa`. `q[0..60)` is an SMEM occurring 3 times, at 15702, 252220 and
    /// 2083534. Strictly inside it are `q[0..47)` at 15702, 252220, 681656 and
    /// 2083534, and `q[7..32)` / `q[33..60)` at 986131. bwa reports 681656 and
    /// does not report 986131 — so neither "SMEMs only" nor "every exact match"
    /// is its seed set, and dropping contained matches loses 681656 while
    /// keeping them gains 986131.
    ///
    /// `min_intv = p->s + 1` is what separates the two. `60 >= split_len` (12)
    /// and `p->s = 3 <= split_width` (10) both hold, so the SMEM is re-searched
    /// from `(60 + 0) >> 1 = 30` for matches occurring **at least 4** times: not
    /// "seed again, shorter", but "seed for the copies this match hid". The
    /// longest match spanning position 30 that occurs 4 times is `q[0..47)`, at
    /// those four loci, so 681656 comes back. 986131's two matches occur 6 and 13
    /// times, over the threshold, but neither is maximal at position 30 — both
    /// lie inside `q[0..47)` — so it does not.
    ///
    /// The midpoint is bwa's choice of where to look, and it is a heuristic in
    /// the C too: one position, not a scan.
    ///
    /// The walk itself is `bwt_smem1` again, restricted to matches covering `x`.
    /// Left-maximality is the same table lookup; right-maximality is the same
    /// `b(e + 1) > b(e)` test, and it stays correct at the point where the walk
    /// runs out — if `b(e + 1) > x` then `query[x..e+1]` is too rare, which is
    /// both the C's forward-search break and a case where `b(e + 1) > b(e)`
    /// already holds.
    fn reseed_smems(
        &self,
        table: &SeedTable,
        smems: &[(usize, usize, usize)],
        raw: &mut Vec<(&'a str, usize, i64, usize, usize)>,
    ) {
        let n = table.n;
        let split_len = self.seeding.split_len();
        for &(b, e, s) in smems {
            if e - b < split_len || s > self.seeding.split_width {
                continue;
            }
            let x = (e + b) >> 1;
            let min_intv = s + 1;
            // As in `collect_smem`: `b(e2 + 1)` is the next turn's `b(e2)`.
            let mut cur = table.longest_at(x + 1, min_intv);
            for e2 in (x + 1)..=n {
                // `b2 > x` is the C's `ok[c].x[2] < min_intv` forward-search
                // break: no match covering `x` and ending at `e2` is frequent
                // enough, and none ending further right can be either.
                let Some((b2, s2)) = cur else {
                    break;
                };
                if b2 > x {
                    break;
                }
                let next = if e2 < n {
                    table.longest_at(e2 + 1, min_intv)
                } else {
                    None
                };
                cur = next;
                if next.is_some_and(|(b3, _)| b3 <= b2) {
                    continue;
                }
                // `if ((uint32_t)a->mem1.a[i].info - (a->mem1.a[i].info>>32)
                //      >= opt->min_seed_len)`, the filter on the re-seeded
                // matches (`mem_collect_intv`).
                if e2 - b2 < self.seeding.min_seed_len || s2 > self.seeding.max_seed_occ {
                    continue;
                }
                let (lo, hi) = table.interval(b2, e2);
                self.push_seed(lo, hi, b2, e2 - b2, raw);
            }
        }
    }

    /// Third pass: `bwt_seed_strategy1`, the "LAST-like" one
    /// (`bwamem.cpp:773`, guarded by `opt->max_mem_intv > 0`).
    ///
    /// ```c
    /// bwt_set_intv(bwt, q[x], ik);
    /// for (i = x + 1; i < len; ++i) {
    ///     if (q[i] < 4) {
    ///         bwt_extend(bwt, &ik, ok, 0);
    ///         if (ok[3 - q[i]].x[2] < max_intv && i - x >= min_len) {
    ///             *mem = ok[3 - q[i]];
    ///             mem->info = (uint64_t)x<<32 | (i + 1);
    ///             return i + 1;
    ///         }
    ///         ik = ok[3 - q[i]];
    ///     } else return i + 1;
    /// }
    /// return len;
    /// ```
    ///
    /// Grow rightwards from `x`, stop at the *first* end that is both long
    /// enough and rare enough, restart from that end: a greedy tiling of the
    /// query by short, moderately unique seeds. Where the second pass chases the
    /// copies a long match hid, this one covers query stretches no SMEM of
    /// `min_seed_len` or more reached at all.
    ///
    /// Two constants, both from the C rather than chosen. `max_intv` is
    /// `opt->max_mem_intv = 20` (`bwamem.cpp:121`) and the test is strict, so 19
    /// occurrences pass and 20 do not. The length bound is `i - x >= min_len`
    /// with `min_len = opt->min_seed_len`, i.e. a match of `min_seed_len + 1 = 9`
    /// bases; bwa-mem2 reaches the same 9 by passing `opt->min_seed_len + 1` as a
    /// length to `bwtSeedStrategyAllPosOneThread` (`bwamem.cpp:779`).
    ///
    /// The advance on *failure* is the C's and is not incidental. An absent match
    /// has count 0, which is below `max_intv`, so the loop still returns at the
    /// first `i` with `i - x >= min_len` — `x` moves on by `min_seed_len + 1` and
    /// only the seed is discarded (`if (m.x[2] > 0) kv_push(...)`). Restarting at
    /// `x + 1` instead would be a different, denser pass.
    ///
    /// # Measured: load-bearing, and free
    ///
    /// A previous attempt at this port measured the pass as inert while costing
    /// 3.2 s, which was true only of that attempt: it added the pass on top of a
    /// fixed-length lookup at every offset, whose seed set already contained
    /// everything a 9-base match could contribute. Against SMEM seeding it is
    /// neither. Removing it takes `annotate_hits` from 3,399 of 3,399 k-mers
    /// agreeing with the `bwa mem` path to 3,390, and `tests/list_vs_bwa.rs` from
    /// matching pyseer's kept set on 2,418 queries of 2,418 to 2,409, with two
    /// surplus loci and four crossed lists appearing. The reason is the one the
    /// paragraph above gives: an SMEM of `min_seed_len` or more can be absent
    /// from a query region entirely, and then only this pass reaches the
    /// diagonal.
    ///
    /// It is also free. Over five runs each, 0.60/0.64/0.64 s without it against
    /// 0.62/0.70/0.69 s with — the seeds it adds are read out of a table the
    /// other two passes have already built.
    fn seed_short(
        &self,
        query: &[u8],
        table: &SeedTable,
        raw: &mut Vec<(&'a str, usize, i64, usize, usize)>,
    ) {
        let max_intv = self.seeding.max_mem_intv;
        if max_intv == 0 {
            return;
        }
        let n = table.n;
        let min_len = self.seeding.min_seed_len;
        let mut x = 0usize;
        while x < n {
            if !Self::base_ok(query[x]) {
                x += 1; // `if (q[x] > 3) return x + 1;`
                continue;
            }
            // `return len` unless the loop below finds an end, which ends the scan.
            let mut next = n;
            let mut i = x + 1;
            while i < n {
                if !Self::base_ok(query[i]) {
                    next = i + 1;
                    break;
                }
                if i - x >= min_len {
                    let e = i + 1;
                    if table.count(x, e) < max_intv {
                        next = e;
                        // `if (m.x[2] > 0)`: an absent match still ends the scan
                        // here, it just contributes no seed.
                        let (lo, hi) = table.interval(x, e);
                        if hi > lo {
                            self.push_seed(lo, hi, x, e - x, raw);
                        }
                        break;
                    }
                }
                i += 1;
            }
            x = next;
        }
    }

    /// `mem_chain_flt` (`bwamem.cpp:506`): sort chains weight-descending and drop
    /// the ones a stronger, largely co-located chain already accounts for.
    ///
    /// ```c
    /// ks_introsort(mem_flt, n_chn, a);            // flt_lt = (a).w > (b).w
    /// a[0].kept = 3;
    /// kv_push(int, chains, 0);
    /// for (i = 1; i < n_chn; ++i) {
    ///     int large_ovlp = 0;
    ///     for (k = 0; k < chains.n; ++k) {
    ///         int j = chains.a[k];
    ///         int b_max = chn_beg(a[j]) > chn_beg(a[i])? chn_beg(a[j]) : chn_beg(a[i]);
    ///         int e_min = chn_end(a[j]) < chn_end(a[i])? chn_end(a[j]) : chn_end(a[i]);
    ///         if (e_min > b_max && (!a[j].is_alt || a[i].is_alt)) {
    ///             int li = chn_end(a[i]) - chn_beg(a[i]);
    ///             int lj = chn_end(a[j]) - chn_beg(a[j]);
    ///             int min_l = li < lj? li : lj;
    ///             if (e_min - b_max >= min_l * opt->mask_level && min_l < opt->max_chain_gap) {
    ///                 large_ovlp = 1;
    ///                 if (a[j].first < 0) a[j].first = i; // keep the first shadowed hit
    ///                 if (a[i].w < a[j].w * opt->drop_ratio && a[j].w - a[i].w >= opt->min_seed_len<<1)
    ///                     break;
    ///             }
    ///         }
    ///     }
    ///     if (k == chains.n) { kv_push(int, chains, i); a[i].kept = large_ovlp? 2 : 3; }
    /// }
    /// for (i = 0; i < chains.n; ++i) {
    ///     mem_chain_t *c = &a[chains.a[i]];
    ///     if (c->first >= 0) a[c->first].kept = 1;
    /// }
    /// ```
    ///
    /// Two things about this are easy to get wrong from the outside.
    ///
    /// It is a **query-interval** test. `chn_beg`/`chn_end` are `seeds->qbeg` and
    /// `seeds[n-1].qbeg + .len` (`bwamem.cpp:58`); `rid` is never consulted, and
    /// neither is the strand. Two chains on opposite ends of the reference are
    /// compared, and rightly so — the question being asked is whether the same
    /// stretch of *query* is already explained. That is what forces the filter to
    /// see both strands at once, and to map the reverse strand's offsets back to
    /// the forward frame first, since it is seeded from the reverse complement
    /// while all of bwa's `qbeg` are forward.
    ///
    /// And a dropped chain can come back. `a[j].first` records the first chain
    /// that significantly overlapped kept chain `j` — set before the drop test,
    /// so it is set whether or not that chain was dropped — and the trailing loop
    /// restores it with `kept = 1`. So the *first* shadowed chain of each kept
    /// chain always survives; only the second and later ones are lost. It is here
    /// because it is in the C, not because it earns its place: removing it changes
    /// no counter in `tests/list_vs_bwa.rs`, since the chain it saves is the
    /// second-strongest one and its seeds are covered by the strongest chain's
    /// alignment anyway.
    ///
    /// # Terms that are inert on this input, and why
    ///
    /// * `min_chain_weight` is 0 (`bwamem.cpp:138`), so the leading
    ///   "drop chains with small weight" loop discards nothing. Not written.
    /// * `max_chain_extend` is `1<<30` (`bwamem.cpp:139`), so the `kept == 1/2`
    ///   budget at `bwamem.cpp:597` never breaks, and the sweep that follows it
    ///   (`if (a[i].kept < 3) a[i].kept = 0`) is therefore unreachable. With it
    ///   unreachable, `large_ovlp` — whose only effect is `kept = 2` versus `3` —
    ///   has no observable consequence either, so neither is written.
    /// * `min_l < opt->max_chain_gap` (10 000, `bwamem.cpp:129`) compares a query
    ///   interval against a gap bound; these queries are single k-mers, so it is
    ///   always true. Kept anyway, because it is one comparison and the k-mer
    ///   length is a caller's choice.
    /// * `is_alt` is false everywhere — annotation references carry no ALT
    ///   contigs — so the `(!a[j].is_alt || a[i].is_alt)` guard is always taken.
    ///
    /// `opt->min_seed_len << 1` used to be the one place a bwa constant could not
    /// be copied literally: the seeding had no `min_seed_len`, only a fixed
    /// lookup length, and `12 << 1` stood in for it. Now that
    /// [`Seeding::min_seed_len`] is bwa's own `-k` it is copied, and with pyseer's
    /// `-k 8` the threshold is 16 rather than 24. It changes nothing here — every
    /// chain the ratio test wants to drop is a lone short seed against a chain
    /// tens of bases heavier, and 16, 24 and bwa's own default 38 all admit it.
    ///
    /// # What this cost and what it bought, measured
    ///
    /// It bought speed and nothing else. Over pyseer's 2,418 queries it removes
    /// 84,733 of 99,182 chains and changes not one reported alignment: every
    /// counter in `tests/list_vs_bwa.rs` is unmoved, including the 14 extras it
    /// was expected to explain. The comparison runs in 0.5 s instead of 1.8 s.
    ///
    /// The chains it drops are the ones `seed_covered` was already discarding for
    /// free — lone 12-mers whose seeds sit inside an alignment a stronger chain
    /// produced — so this is the cheap version of a test that was being paid for
    /// downstream. The 14 extras cannot be reached from here at all, and the
    /// argument is short: the filter is a function of query span and weight only,
    /// and on read 1418 bwa keeps the locus whose chain weighs 47 while the two
    /// extras' chains weigh 52 over the same query span. No weight-descending
    /// filter drops the 52s and keeps the 47. Eight of the 14 are in fact in bwa's
    /// output, in the `XA` of a *supplementary* record, which `read_sam` skips; the
    /// other six are loci reachable only by re-seeding, since the query region's
    /// maximal exact match is longer than the match at that locus and bwa's SMEM
    /// interval therefore never contains it.
    fn chain_flt(&self, chains: &mut Vec<(char, Chain<'a>)>, query_len: usize) {
        if chains.is_empty() {
            return;
        }
        // `bwamem.cpp:128`, `:129`, `:130`.
        const MASK_LEVEL: f64 = 0.50;
        const DROP_RATIO: f64 = 0.50;
        const MAX_CHAIN_GAP: i64 = 10_000;

        chains.sort_by(|a, b| b.1.weight.cmp(&a.1.weight));

        // `chn_beg`/`chn_end`, in forward query coordinates.
        let spans: Vec<(i64, i64)> = chains
            .iter()
            .map(|(strand, c)| {
                let qb = c.seeds[0].0;
                let (lb, ll) = c.seeds[c.seeds.len() - 1];
                let qe = lb + ll;
                if *strand == '+' {
                    (qb as i64, qe as i64)
                } else {
                    ((query_len - qe) as i64, (query_len - qb) as i64)
                }
            })
            .collect();

        let mut kept: Vec<usize> = vec![0];
        let mut first: Vec<Option<usize>> = vec![None; chains.len()];
        let mut dropped: Vec<bool> = vec![true; chains.len()];
        dropped[0] = false;
        for i in 1..chains.len() {
            let (bi, ei) = spans[i];
            let mut shadowed = false;
            for &j in &kept {
                let (bj, ej) = spans[j];
                let b_max = bj.max(bi);
                let e_min = ej.min(ei);
                if e_min <= b_max {
                    continue;
                }
                let min_l = (ei - bi).min(ej - bj);
                if (e_min - b_max) as f64 >= min_l as f64 * MASK_LEVEL && min_l < MAX_CHAIN_GAP {
                    if first[j].is_none() {
                        first[j] = Some(i);
                    }
                    let (wi, wj) = (chains[i].1.weight as i64, chains[j].1.weight as i64);
                    if (wi as f64) < wj as f64 * DROP_RATIO
                        && wj - wi >= (self.seeding.min_seed_len << 1) as i64
                    {
                        shadowed = true;
                        break;
                    }
                }
            }
            if !shadowed {
                kept.push(i);
                dropped[i] = false;
            }
        }
        for &j in &kept {
            if let Some(f) = first[j] {
                dropped[f] = false;
            }
        }
        let mut i = 0usize;
        chains.retain(|_| {
            let keep = !dropped[i];
            i += 1;
            keep
        });
    }

    /// Collapse overlapping seeds on one diagonal into maximal exact matches.
    ///
    /// `seeds` is `(query offset, length)` ascending, all on one diagonal. Two
    /// exact matches on a diagonal that overlap or abut are one exact match, so
    /// they are merged. The three seeding passes produce such pairs routinely: a
    /// re-seeded match lies inside the SMEM that spawned it, and both are
    /// reported at the loci they share.
    ///
    /// Why the length matters, measured. `h0` is `s->len * opt->a`, and the
    /// extension recurrence clamps at zero and restarts (`M ? M + s : 0`), so a
    /// path from the seed only survives a run of mismatches if `h0` holds it
    /// above zero. On one query bwa aligns 100 bases with 13 mismatches for a
    /// score of 35; with `h0 = 12` the from-origin path is clamped away and the
    /// best this aligner could report was 32, while the diagonal's real exact
    /// matches are 23, 15 and 14 bases long — `h0 = 23` keeps it alive. The 12
    /// was not a tuning choice but a mis-modelled quantity.
    fn merge_runs(seeds: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = Vec::new();
        for &(q, len) in seeds {
            match out.last_mut() {
                Some((b, l)) if q <= *b + *l => *l = (*l).max(q + len - *b),
                _ => out.push((q, len)),
            }
        }
        out
    }

    /// `mem_chain_weight` (`bwamem.cpp:429`): bases a chain's seeds cover.
    ///
    /// ```c
    /// for (j = 0, end = 0; j < c->n; ++j) {
    ///     const mem_seed_t *s = &c->seeds[j];
    ///     if (s->qbeg >= end) w += s->len;
    ///     else if (s->qbeg + s->len > end) w += s->qbeg + s->len - end;
    ///     end = end > s->qbeg + s->len? end : s->qbeg + s->len;
    /// }
    /// tmp = w; w = 0;
    /// ... the same over rbeg ...
    /// w = w < tmp? w : tmp;
    /// ```
    ///
    /// Covered *bases*, taking the smaller of the query and reference figures —
    /// not a seed count. The two differ whenever seeds overlap, which is the
    /// normal case once a re-seeded match and the SMEM that spawned it are both
    /// in the chain.
    ///
    /// The per-seed length is `s->len`, since the three passes contribute seeds
    /// of different lengths; it was one constant for all of them while the only
    /// pass was a fixed-length lookup, which is the same arithmetic on a
    /// degenerate input.
    ///
    /// This ordering is load-bearing, and the measurement that found it is worth
    /// recording. Chains are extended weight-descending, and `mem_chain2aln`'s
    /// coverage test makes the first chain's alignments suppress seeds in later
    /// ones. Counting seeds instead of bases let a noisy chain — many seeds,
    /// little coverage, and drifted diagonals counted in — run first and mask the
    /// real one: on three queries, fifteen anchors each reached bwa's exact locus
    /// with bwa's exact score of 35, every one of them was skipped as already
    /// covered, and the reported best was 32.
    fn chain_weight(&self, members: &mut [(usize, usize, usize)]) -> usize {
        let cover = |v: &[(usize, usize)]| {
            let mut w = 0usize;
            let mut end = 0usize;
            for &(b, len) in v {
                if b >= end {
                    w += len;
                } else if b + len > end {
                    w += b + len - end;
                }
                end = end.max(b + len);
            }
            w
        };
        members.sort_unstable();
        let q: Vec<(usize, usize)> = members.iter().map(|&(q, _, l)| (q, l)).collect();
        let mut r: Vec<(usize, usize)> = members.iter().map(|&(_, r, l)| (r, l)).collect();
        r.sort_unstable();
        cover(&q).min(cover(&r))
    }

    /// `cal_max_gap` (`bwamem.cpp:66`): longest gap worth allowing for a query
    /// stretch of `qlen`, i.e. where the gap penalty would eat the match score.
    ///
    /// ```c
    /// l_del = (int)((double)(qlen * opt->a - opt->o_del) / opt->e_del + 1.);
    /// l_ins = (int)((double)(qlen * opt->a - opt->o_ins) / opt->e_ins + 1.);
    /// l = max(l_del, l_ins); l = max(l, 1);
    /// return min(l, opt->w << 1);
    /// ```
    fn cal_max_gap(&self, qlen: i64) -> i64 {
        let a = self.scoring.match_score as i64;
        let o = self.scoring.gap_open as i64;
        let e = self.scoring.gap_extend as i64;
        let l = (qlen * a - o) / e + 1;
        l.max(1).min((self.seeding.band as i64) << 1)
    }

    /// Has this seed already been covered by an alignment produced earlier?
    ///
    /// `mem_chain2aln`'s "test whether extension has been made before"
    /// (`bwamem.cpp:2930`). A seed is skipped when it sits fully inside an
    /// existing alignment *and* close enough to that alignment's diagonal that
    /// extending from it could only rediscover it:
    ///
    /// ```c
    /// if (s->rbeg < p->rb || s->rbeg + s->len > p->re
    ///     || s->qbeg < p->qb || s->qbeg + s->len > p->qe) { v++; continue; }
    /// if (s->len - p->seedlen0 > .1 * l_query) { v++; continue; }
    /// qd = s->qbeg - p->qb; rd = s->rbeg - p->rb;
    /// max_gap = cal_max_gap(opt, qd < rd? qd : rd);
    /// w = max_gap < p->w? max_gap : p->w;
    /// if (qd - rd < w && rd - qd < w) break;      // "around" a previous hit
    /// qd = p->qe - (s->qbeg + s->len); rd = p->re - (s->rbeg + s->len);
    /// max_gap = cal_max_gap(opt, qd < rd? qd : rd);
    /// w = max_gap < p->w? max_gap : p->w;
    /// if (qd - rd < w && rd - qd < w) break;
    /// ```
    ///
    /// Two of bwa's terms are inert on this seed set and are noted rather than
    /// written. `p->seedlen0` is the length of the seed its alignment grew from;
    /// every seed here is `seed_len` long, so `s->len - p->seedlen0` is 0 and the
    /// second test never fires. `p->w` is the band the extension actually used,
    /// which bwa widens on retry; this aligner does not retry, so it is `band`.
    ///
    /// The follow-up test bwa runs when a seed *is* covered — scan the remaining
    /// seeds for a long one that overlaps on a *different* diagonal
    /// (`bwamem.cpp:2963`) — is also inert here, and provably so: a chain holds
    /// only seeds exactly on its own diagonal, so `t->qbeg - s->qbeg` always
    /// equals `t->rbeg - s->rbeg` and neither branch can break. A covered seed is
    /// therefore always skipped.
    fn seed_covered(
        &self,
        chain: &Chain,
        q0: usize,
        seed_len: usize,
        strand: char,
        query_len: usize,
        produced: &[LocalHit],
    ) -> bool {
        let s_len = seed_len as i64;
        let qbeg = q0 as i64;
        let rbeg = chain.diag + qbeg;
        let w0 = self.seeding.band as i64;
        for p in produced {
            if p.hit.seqid != chain.contig || p.hit.strand != strand {
                continue;
            }
            // The alignment's query interval in the frame this extension works
            // in: the reverse strand aligns the reverse complement, and
            // `LocalHit` stores forward-frame offsets.
            let (pqb, pqe) = if strand == '+' {
                (p.qb as i64, p.qe as i64)
            } else {
                ((query_len - p.qe) as i64, (query_len - p.qb) as i64)
            };
            let (prb, pre) = (p.ab as i64, p.ae as i64);
            if rbeg < prb || rbeg + s_len > pre || qbeg < pqb || qbeg + s_len > pqe {
                continue; // not fully contained
            }
            // Ahead of the seed.
            let qd = qbeg - pqb;
            let rd = rbeg - prb;
            let w = self.cal_max_gap(qd.min(rd)).min(w0);
            if (qd - rd) < w && (rd - qd) < w {
                return true;
            }
            // Behind it.
            let qd = pqe - (qbeg + s_len);
            let rd = pre - (rbeg + s_len);
            let w = self.cal_max_gap(qd.min(rd)).min(w0);
            if (qd - rd) < w && (rd - qd) < w {
                return true;
            }
        }
        false
    }

    /// Extend this chain's seeds the way `mem_chain2aln` does, appending to the
    /// read's alignment list.
    ///
    /// This replaces the last of the surrogates: "try six anchors spread across
    /// the chain, keep whichever scores best, and keep its ties". bwa instead
    /// walks *every* seed, longest first, and skips the ones an alignment it has
    /// already produced would only rediscover:
    ///
    /// ```c
    /// for (i = 0; i < c->n; ++i) srt[i] = (uint64_t)c->seeds[i].score<<32 | i;
    /// ks_introsort_64(c->n, srt);
    /// for (k = c->n - 1; k >= 0; --k) { s = &c->seeds[(uint32_t)srt[k]]; ... }
    /// ```
    ///
    /// The sort key is the seed's score packed above its index. Every seed here
    /// is the same length and so scores the same, which makes the key the index
    /// alone — and `k` counts *down*, so the faithful order is **descending query
    /// offset**. That is not an arbitrary direction: it is what bwa's own
    /// tie-break in this sort reduces to for equal-length seeds.
    ///
    /// `produced` is the read's whole list, shared across chains and both
    /// strands, because bwa's `av` is (`mem_align1_core` passes the same
    /// `mem_alnreg_v` to every `mem_chain2aln` call). Chains arrive
    /// weight-descending, which is the order `mem_chain_flt` leaves them in, so
    /// the strongest chain gets to define the alignments the later ones are
    /// tested against.
    fn extend_chain_seeds(
        &self,
        chain: &Chain,
        query: &[u8],
        strand: char,
        produced: &mut Vec<LocalHit>,
    ) {
        // bwa's `srt`: the seed's score packed above its index, sorted ascending,
        // then walked from the end (`bwamem.cpp:2189`, `:2206`). For seeds of one
        // length that reduces to descending index; with real lengths it is
        // descending length, ties broken by descending index — the longest seed,
        // whose `h0` is largest, goes first.
        let mut order: Vec<usize> = (0..chain.seeds.len()).collect();
        order.sort_by_key(|&i| (chain.seeds[i].1, i));
        for &i in order.iter().rev() {
            let (q0, len) = chain.seeds[i];
            if self.seed_covered(chain, q0, len, strand, query.len(), produced) {
                continue;
            }
            if let Some(h) = self.extend_from(chain, q0, len, query, strand) {
                produced.push(h);
            }
        }

    }

    /// `mem_sort_dedup_patch`'s redundancy pass (`bwamem.cpp:292`).
    ///
    /// Two alignments that cover almost the same query *and* almost the same
    /// reference are one alignment found twice; bwa keeps the higher-scoring one:
    ///
    /// ```c
    /// ks_introsort(mem_ars2, n, a);   // by the END position, not START
    /// for (i = 1; i < n; ++i) {
    ///     for (j = i-1; j >= 0 && p->rid == a[j].rid
    ///                  && p->rb < a[j].re + opt->max_chain_gap; --j) {
    ///         if (q->qe == q->qb) continue;                 // already excluded
    ///         or_ = q->re - p->rb;                          // reference overlap
    ///         oq = q->qb < p->qb? q->qe - p->qb : p->qe - q->qb;
    ///         mr = min(q->re - q->rb, p->re - p->rb);
    ///         mq = min(q->qe - q->qb, p->qe - p->qb);
    ///         if (or_ > opt->mask_level_redun * mr && oq > opt->mask_level_redun * mq) {
    ///             if (p->score < q->score) { p->qe = p->qb; break; }
    ///             else q->qe = q->qb;
    ///         }
    ///         ...
    ///     }
    /// }
    /// ```
    ///
    /// `mask_level_redun` is 0.95 (`bwamem.cpp:137`): the overlap has to be
    /// near-total on *both* axes, which is why this removes duplicates without
    /// collapsing genuinely repeated loci. Measurement put this at 235 of the 249
    /// alignments this aligner reported and bwa did not — the single largest gap,
    /// and about 17 times the next one.
    ///
    /// # What is deliberately left out
    ///
    /// The `else if` branch is `mem_patch_reg`, which *merges* two alignments
    /// separated by a gap into one spanning alignment. It applies when a read
    /// straddles a deletion longer than the extension would cross. These queries
    /// are single k-mers against a reference of the same species, and the branch
    /// needs a fresh Smith-Waterman over the joined interval, so it is not ported;
    /// if a k-mer ever did straddle such a gap the result would be two reported
    /// alignments where bwa reports one. `n_comp`, `seedcov`, `sub` and `csub`
    /// exist only to be carried across that merge.
    ///
    /// # Frames
    ///
    /// bwa's `rb`/`re` live in the forward+revcomp concatenation, so a forward
    /// and a reverse alignment are millions of bases apart there and the
    /// `max_chain_gap` window (10 kb) never brings them together. Restricting the
    /// comparison to one strand at a time is therefore exact, and it means
    /// `l_pac` need not be known: within a strand, `(±position)` orders as `rb`
    /// does. See [`Self::rb_key`] for the same argument.
    fn dedup_redundant(&self, all: &mut Vec<LocalHit>) {
        if all.len() <= 1 {
            return;
        }
        const MASK_LEVEL_REDUN: f64 = 0.95;
        const MAX_CHAIN_GAP: i64 = 10_000;

        // `rb`/`re` in an order-equivalent frame, per alignment.
        let frame: Vec<(String, char, i64, i64)> = all
            .iter()
            .map(|h| {
                let off = self.reference.contig_offset(&h.hit.seqid).unwrap_or(0) as i64;
                let (b, e) = (off + h.ab as i64, off + h.ae as i64);
                if h.hit.strand == '+' {
                    (h.hit.seqid.clone(), '+', b, e)
                } else {
                    (h.hit.seqid.clone(), '-', -e, -b)
                }
            })
            .collect();

        // Sort by `re`, which is what `mem_ars2` does and what makes the
        // scan-back window below finite.
        let mut idx: Vec<usize> = (0..all.len()).collect();
        idx.sort_by(|&x, &y| {
            frame[x]
                .3
                .cmp(&frame[y].3)
                .then(frame[x].2.cmp(&frame[y].2))
                .then(all[x].score.cmp(&all[y].score))
        });

        // `qe == qb` is bwa's tombstone for an excluded entry.
        let mut dead = vec![false; all.len()];
        for i in 1..idx.len() {
            let pi = idx[i];
            let (ref pc, ps, prb, pre) = frame[pi];
            for j in (0..i).rev() {
                let qi = idx[j];
                let (ref qc, qs, qrb, qre) = frame[qi];
                if *qc != *pc || qs != ps || prb >= qre + MAX_CHAIN_GAP {
                    // bwa *terminates* here rather than skipping, and that is
                    // sound: the array is ordered by `re`, so `a[j].re` only
                    // falls as `j` does, and one strand's and one contig's
                    // entries are contiguous under this key.
                    break;
                }
                if dead[qi] {
                    continue;
                }
                let or_ = qre - prb;
                let (pqb, pqe) = (all[pi].qb as i64, all[pi].qe as i64);
                let (qqb, qqe) = (all[qi].qb as i64, all[qi].qe as i64);
                let oq = if qqb < pqb { qqe - pqb } else { pqe - qqb };
                let mr = (qre - qrb).min(pre - prb);
                let mq = (qqe - qqb).min(pqe - pqb);
                if or_ as f64 > MASK_LEVEL_REDUN * mr as f64
                    && oq as f64 > MASK_LEVEL_REDUN * mq as f64
                {
                    if all[pi].score < all[qi].score {
                        dead[pi] = true;
                        break;
                    } else {
                        dead[qi] = true;
                    }
                }
            }
        }
        let mut i = 0;
        all.retain(|_| {
            let live = !dead[i];
            i += 1;
            live
        });
    }

    /// `mem_mark_primary_se_core` (`bwamem.cpp:1392`): which alignments are
    /// secondary to which.
    ///
    /// ```c
    /// z->n = 0; kv_push(int, *z, 0);
    /// for (i = 1; i < n; ++i) {
    ///     for (k = 0; k < z->n; ++k) {
    ///         int j = z->a[k];
    ///         int b_max = a[j].qb > a[i].qb? a[j].qb : a[i].qb;
    ///         int e_min = a[j].qe < a[i].qe? a[j].qe : a[i].qe;
    ///         if (e_min > b_max) {
    ///             int min_l = min(a[i].qe - a[i].qb, a[j].qe - a[j].qb);
    ///             if (e_min - b_max >= min_l * opt->mask_level) { ...; break; }
    ///         }
    ///     }
    ///     if (k == z->n) kv_push(int, *z, i);   // a new group leader
    ///     else a[i].secondary = z->a[k];
    /// }
    /// ```
    ///
    /// `z` collects group leaders in the incoming order, which is score
    /// descending, so `z[0]` is the primary. An alignment overlapping a leader's
    /// query interval by at least `mask_level = 0.50` of the shorter
    /// (`bwamem.cpp:128`) is that leader's secondary; one that overlaps no leader
    /// becomes a leader itself. `Some(j)` here is bwa's `a[i].secondary`, `None`
    /// its `-1`.
    ///
    /// `sub` and `sub_n`, which the C also maintains here, feed MAPQ only, and
    /// `annotate_hits` reads no MAPQ.
    ///
    /// # Why the other groups are then discarded outright
    ///
    /// Because pyseer never sees them, and that is not obvious from the grouping
    /// alone — it is two facts about `mem_reg2sam` (`bwamem.cpp:1541`, `:1543`,
    /// `:1551`):
    ///
    /// ```c
    /// if (p->secondary >= 0 && (p->is_alt || !(opt->flag&MEM_F_ALL))) continue;
    /// if (p->secondary >= 0 && ... && p->score < a->a[p->secondary].score * opt->drop_ratio) continue;
    /// ...
    /// if (l && p->secondary < 0) q->flag |= 0x800;   // supplementary
    /// ```
    ///
    /// Both skips are guarded on `p->secondary >= 0`, so a group leader is never
    /// dropped for scoring badly — it gets its own SAM record, flagged
    /// supplementary once one record has already been written. And pyseer discards
    /// exactly those: `bwa.py:57`, `if int(sam_fields[1]) & 2048 == 2048: continue`.
    /// A leader's own `XA` goes with it, since `mem_gen_alt` keys `XA` by group
    /// (`XA[secondary_all]`).
    ///
    /// So bwa's *list* and pyseer's *view of it* differ by whole groups, and this
    /// aligner had no notion of a group at all: it applied `XA_drop_ratio` and the
    /// `max_XA_hits` cap across every alignment, including the ones bwa exempts
    /// from both. Measured against bwa's full list that reads as 48 missing
    /// alignments — 38 of them supplementary records, 17 lost to the cap and 31 to
    /// the ratio — and against pyseer's output as 9 k-mers with loci pyseer does
    /// not report. They are the same defect seen from two sides, and the second
    /// side is the one that matters, because `annotate_hits` is the deliverable.
    fn mark_secondary(&self, sorted: &[LocalHit], query_len: usize) -> Vec<Option<usize>> {
        // `bwamem.cpp:128`.
        const MASK_LEVEL: f64 = 0.50;
        let mut secondary: Vec<Option<usize>> = vec![None; sorted.len()];
        let mut leaders: Vec<usize> = vec![0];
        // `qb`/`qe` are stored forward-frame, as bwa's are, so a read whose halves
        // map to opposite strands yields two groups rather than one.
        let q = |h: &LocalHit| -> (i64, i64) {
            let _ = query_len;
            (h.qb as i64, h.qe as i64)
        };
        for i in 1..sorted.len() {
            let (bi, ei) = q(&sorted[i]);
            let mut owner = None;
            for &j in &leaders {
                let (bj, ej) = q(&sorted[j]);
                let b_max = bj.max(bi);
                let e_min = ej.min(ei);
                if e_min <= b_max {
                    continue;
                }
                let min_l = (ei - bi).min(ej - bj);
                if (e_min - b_max) as f64 >= min_l as f64 * MASK_LEVEL {
                    owner = Some(j);
                    break;
                }
            }
            match owner {
                Some(j) => secondary[i] = Some(j),
                None => leaders.push(i),
            }
        }
        secondary
    }

    /// bwa's `rb`, as a key that induces the same order.
    ///
    /// `rb` is an offset into the index, and the index is the forward
    /// concatenation of every contig followed by its reverse complement. So it
    /// is *not* the forward coordinate the SAM reports:
    ///
    /// - a forward-strand hit has `rb = contig_offset + start`, below `l_pac`;
    /// - a reverse-strand hit has `rb = 2 * l_pac - re`, at or above `l_pac`.
    ///
    /// Two consequences, both of which change the order: every reverse hit
    /// sorts after every forward one, and within the reverse half a rising `rb`
    /// is a *falling* genomic coordinate. `l_pac` itself never has to be known —
    /// `(strand, ±position)` orders identically.
    ///
    /// This is what a first attempt at the tie-break got wrong. Sorting on the
    /// reported forward start picked bwa's primary in 16 of the 21 queries where
    /// bwa's own output shows a tie; this key picks it in 21 of 21. The 5 it
    /// missed were reverse-strand ties, which is exactly the population the
    /// distinction covers.
    ///
    /// `qb`, `alnreg_slt`'s third key, is not tracked: it only separates two
    /// alignments sharing a strand and an `rb`, and the dedup above has already
    /// collapsed those.
    fn rb_key(&self, h: &LocalHit) -> (u8, i64) {
        let off = self
            .reference
            .contig_offset(&h.hit.seqid)
            .unwrap_or(0) as i64;
        // The *alignment* extent, not the reported span: `rb`/`re` are what bwa
        // sorts on, and the reported span is a fixed-length window placed at the
        // alignment start (see `extend_from`).
        if h.hit.strand == '+' {
            (0, off + h.ab as i64)
        } else {
            (1, -(off + h.ae as i64))
        }
    }

    /// X-drop out of one anchor in both directions.
    fn extend_from(
        &self,
        chain: &Chain,
        qpos: usize,
        seed_len: usize,
        query: &[u8],
        strand: char,
    ) -> Option<LocalHit> {
        let seq = self.reference.contig_seq(chain.contig)?;
        let s = seed_len;
        if qpos + s > query.len() {
            return None;
        }
        let rpos_i = chain.diag + qpos as i64;
        if rpos_i < 0 {
            return None;
        }
        let rpos = rpos_i as usize;
        if rpos + s > seq.len() {
            return None;
        }
        // The seed must really match: a chain can be anchored on a drifted
        // diagonal where it does not.
        if seq[rpos..rpos + s] != query[qpos..qpos + s] {
            return None;
        }

        // Left first, then right, because bwa's order is load-bearing: the right
        // extension's `h0` is the score *after* the left one (`bwamem.cpp:2676`,
        // `sp->h0 = a->score`), and `h0` decides the clip test. The seed itself
        // is `h0` for the left extension (`:2232`, `s->len * opt->a`).
        let seed_score = s as i32 * self.scoring.match_score as i32;

        // Leftwards over the reversed prefixes, which turns a left extension
        // into the same right-extension problem.
        //
        // The two reversed copies are the last per-anchor allocation on this
        // path — one anchor in ten produces a hit, so they were being made and
        // freed for extensions that go nowhere. Kept per thread for the reason
        // `xdrop` keeps its buffers that way. The cells `extend_one` reaches are
        // its own, so the borrow held across the call cannot collide.
        thread_local! {
            static REV: std::cell::RefCell<(Vec<u8>, Vec<u8>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        let (left_score, left_q, left_r) = REV.with(|cell| {
            let mut b = cell.borrow_mut();
            let (ql, rl) = &mut *b;
            ql.clear();
            ql.extend(query[..qpos].iter().rev().copied());
            let rl_start = rpos.saturating_sub(ql.len() + self.seeding.flank);
            rl.clear();
            rl.extend(seq[rl_start..rpos].iter().rev().copied());
            self.extend_one(ql, rl, self.scoring.pen_clip5, seed_score)
        });

        // Rightwards from the end of the seed. The window is sized for the
        // end-to-end pass as well as the local one, so the clip rule has an
        // extent to work with.
        let qr = query.get(qpos + s..).unwrap_or(&[]);
        let rr_end = (rpos + s + qr.len() + self.seeding.flank).min(seq.len());
        let rr = seq.get(rpos + s..rr_end).unwrap_or(&[]);
        let (right_score, right_q, right_r) =
            self.extend_one(qr, rr, self.scoring.pen_clip3, seed_score + left_score);

        let score = seed_score + right_score + left_score;
        if score < self.scoring.min_score {
            return None;
        }
        let start = rpos - left_r;
        let aligned = s + left_q + right_q;
        // The alignment's own extents, bwa's `qb`/`qe`/`rb`/`re`. These do not
        // enter the reported span; `mem_sort_dedup_patch` and the chain tests are
        // defined over them.
        let ab = start;
        let ae = (rpos + s + right_r).min(seq.len());
        let qb_local = qpos - left_q;
        let qe_local = qpos + s + right_q;
        // Back to the forward query frame: the reverse strand was searched by
        // aligning the reverse complement, so its offsets are mirrored.
        let (qb, qe) = if strand == '+' {
            (qb_local, qe_local)
        } else {
            (query.len() - qe_local, query.len() - qb_local)
        };
        // The reported span is the *query* length placed at the alignment
        // start, not the aligned length.
        //
        // That is pyseer's convention, and it is not an approximation of the
        // aligned span: `bwa.py:76` computes `end = POS + len(SEQ) - 1` from the
        // whole SEQ field, so a soft-clipped `30M70S` alignment is still
        // reported as a 100-base interval. Every one of the 3,370 spans in the
        // reference output is exactly its k-mer's length. Matching it keeps the
        // two aligner modes interchangeable for anything reading this file; the
        // length actually aligned is kept in `query_aligned`.
        let end = (start + query.len()).min(chain.contig_len);
        if start >= end {
            return None;
        }
        Some(LocalHit {
            hit: Hit {
                seqid: chain.contig.to_string(),
                start: start as u64,
                end: end as u64,
                strand,
            },
            score,
            query_aligned: aligned,
            qb,
            qe,
            ab: ab as u64,
            ae: ae as u64,
        })
    }

    /// One extension: score, and how far each sequence was consumed.
    ///
    /// Implements bwa's choice between stopping at the local optimum and running
    /// out to the end of the query (`bwamem.cpp:2498`, `:2715`):
    ///
    /// ```c
    /// if (gscore <= 0 || gscore <= a->score - opt->pen_clip5) {
    ///     a->qb -= sp->qle; a->rb -= sp->tle;   // local
    /// } else {
    ///     a->qb = 0; a->rb -= sp->gtle;         // out to the query start
    /// }
    /// ```
    ///
    /// Note what the branch does *not* change. bwa keeps `a->score`, the local
    /// optimum, separately from `a->truesc`, the clip-adjusted one; `AS:i:` is
    /// the former (`bwamem.cpp:1691`) and `truesc` only feeds band inference.
    /// Returning `gscore` as the score drops the reported value 1-4 points below
    /// bwa's on exactly the alignments this fires for.
    ///
    /// `reference` must be at least [`Self::gextend_block`] long for the
    /// end-to-end pass to report a usable extent; when it is not — near a contig
    /// edge — the local optimum is used, because a `gtle` of zero would drag the
    /// alignment start to the anchor.
    fn extend_one(
        &self,
        query: &[u8],
        reference: &[u8],
        pen_clip: i32,
        h0: i32,
    ) -> (i32, usize, usize) {
        if query.is_empty() || reference.is_empty() {
            return (0, 0, 0);
        }
        // One kernel, not two. `ksw_extend` already returns everything this needs
        // — `score`/`qle`/`tle` as well as `gscore`/`gtle` — so calling
        // `block-aligner` for the first three was a second full DP over the same
        // rectangle. Removing it costs 61% of the instructions this binary
        // retires and takes `--cpu 1` from 3.2 s to 1.7 s.
        //
        // The two kernels are not interchangeable, and it matters which one is
        // kept rather than which is faster. `ksw_extend2` is what bwa runs
        // (`ksw.cpp:432`; bwa-mem2's `bandedSWA.cpp` is a SIMD rewrite of the same
        // recurrence), and this is a port of it. `block-aligner` is a different
        // algorithm that agreed with it on 256,791 of 256,895 extensions here.
        // The 104 that differ have block-aligner scoring higher — `13` against
        // `0`, `17` against `0` — because its recurrence clamps at zero and may
        // restart inside the window, reporting a segment that need not contain
        // the seed, where an anchored extension from `h0` cannot. bwa's is the
        // anchored one, so on those 104 it is `block-aligner` that departs from
        // bwa, not this. Dropping it removes a divergence rather than adding one.
        let k = self.ksw_extend(query, reference, self.seeding.band, h0);
        let (gscore, gtle) = (k.gscore, k.gtle);
        // `ksw_extend` reports totals; the callers sum extensions relative to the
        // anchor and add the seed themselves.
        let (score, qle, tle) = (k.score - h0, k.qle, k.tle);
        // `h0` is not a bookkeeping detail that cancels. It is the score the
        // extension starts from, and `ksw_extend2` seeds its first row with it:
        //
        // ```c
        // eh[0].h = h0;
        // eh[1].h = h0 > oe_ins? h0 - oe_ins : 0;
        // for (j = 2; j <= qlen && eh[j-1].h > e_ins; ++j) eh[j].h = eh[j-1].h - e_ins;
        // ```
        //
        // Run it from 1 instead of `s->len * opt->a` and that whole initialisation
        // collapses to zeros — `1 - (6+1) < 0` — so the leading-gap row vanishes
        // and the recurrence starts from the wrong origin. Measured: it returned
        // `gscore = -1, gtle = 1`, claiming a 43-base query was consumed against
        // one reference base, and the clip test then refused on
        // `gscore <= score - pen_clip`. That cost 46 queries where bwa's own locus
        // was never produced at all.
        //
        // So `h0` is threaded through, `gscore` comes back as bwa's total, and the
        // test below is bwa's verbatim (`bwamem.cpp:2498`, `:2715`) against the
        // total on this side too.
        let total = score + h0;
        // `gtle == 0` is not bwa's; it is how `ksw_extend` reports that no row
        // ever consumed the whole query, where a real extent is always >= 1.
        if gscore <= 0 || gscore <= total - pen_clip || gtle == 0 {
            (score, qle, tle)
        } else {
            (score, query.len(), gtle)
        }
    }

    /// Best score that consumes the *whole* query, and the reference it used.
    ///
    /// bwa's `gscore` / `gtle`, ported from `ksw_extend2` (`ksw.cpp:432`,
    /// bwa-mem2, MIT). Only the recurrence is taken — `bandedSWA.cpp` and
    /// `kswv.cpp` are SIMD rewrites of this same loop, and the extension itself
    /// stays with `block-aligner`, whose local score already agrees with bwa's
    /// `AS:i:` in every case measured.
    ///
    /// This exists because `gscore` is the one quantity block-aligner does not
    /// expose. Its `FREE_QUERY_END_GAPS` mode aligns the query through, and the
    /// crate does assign `reference_idx = best_argmax_j` there, but only under an
    /// assumption its own comment states — "can assume only the right region is
    /// computed when growing, since the min block size is greater than the query
    /// length" — which a short reference window violates, leaving the extent at
    /// zero while the score is real. Enlarging the window to two and four times
    /// the block size did not help. Computing it directly removes the guesswork.
    ///
    /// `h0` is the seed score bwa starts the extension from; the caller's totals
    /// are relative to the anchor, so it is 1 here (`ksw_extend2` asserts
    /// `h0 > 0`) and subtracted back out.
    ///
    /// The sequences are k-mer sized, so the plain `O(qlen * tlen)` loop costs
    /// microseconds and the banding below is bwa's, not an optimisation.
    fn ksw_extend(&self, query: &[u8], target: &[u8], w: usize, h0: i32) -> Ksw {
        let qlen = query.len();
        let tlen = target.len();
        if qlen == 0 || tlen == 0 {
            return Ksw::default();
        }
        let m = self.scoring.match_score as i32;
        let x = self.scoring.mismatch as i32;
        let o = self.scoring.gap_open as i32;
        let e = self.scoring.gap_extend as i32;
        let oe = o + e;
        let h0 = h0.max(1);

        // eh[j] = (H(i-1, j-1), E(i, j)); one extra cell for the row end.
        //
        // Per thread rather than per call, for the reason `xdrop` keeps its
        // buffers that way. `clear` + `resize` still zeroes every cell, so the
        // recurrence starts where `vec![]` left it; only the malloc/free pair
        // goes. Worth less than `xdrop`'s — this row is 3.6% of the run, not 39%.
        // Taken out of the cell and put back at the single exit, so the body
        // below reads as it did rather than moving inside a closure.
        thread_local! {
            static EH: std::cell::RefCell<Vec<(i32, i32)>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let mut eh = EH.take();
        eh.clear();
        eh.resize(qlen + 1, (0i32, 0i32));
        eh[0].0 = h0;
        eh[1].0 = if h0 > oe { h0 - oe } else { 0 };
        let mut j = 2;
        while j <= qlen && eh[j - 1].0 > e {
            eh[j].0 = eh[j - 1].0 - e;
            j += 1;
        }

        let mut max = h0;
        let mut max_i: i64 = -1;
        let mut max_j: i64 = -1;
        let mut max_ie: i64 = -1;
        let mut gscore = -1i32;
        let mut beg = 0usize;
        let mut end = qlen;
        let w = w.max(1);

        for i in 0..tlen {
            let mut f = 0i32;
            let mut row_max = 0i32;
            let mut mj: i64 = -1;
            // bwa's band, applied to the query range this row touches.
            if (beg as i64) < i as i64 - w as i64 {
                beg = (i - w) as usize;
            }
            if end as i64 > i as i64 + w as i64 + 1 {
                end = (i + w + 1).min(qlen);
            }
            if end > qlen {
                end = qlen;
            }
            let mut h1 = if beg == 0 {
                let v = h0 - (o + e * (i as i32 + 1));
                if v < 0 { 0 } else { v }
            } else {
                0
            };

            let mut jj = beg;
            while jj < end {
                let (mut big_m, mut ee) = eh[jj];
                eh[jj].0 = h1;
                // `M ? M + s : 0` — separating H and M is what stops bwa
                // producing a CIGAR like "100M3I3D20M".
                big_m = if big_m != 0 {
                    big_m + if query[jj] == target[i] && query[jj] != b'N' { m } else { x }
                } else {
                    0
                };
                let mut h = if big_m > ee { big_m } else { ee };
                h = if h > f { h } else { f };
                h1 = h;
                if row_max <= h {
                    mj = jj as i64;
                }
                row_max = if row_max > h { row_max } else { h };
                let mut t = big_m - oe;
                t = if t > 0 { t } else { 0 };
                ee -= e;
                ee = if ee > t { ee } else { t };
                eh[jj].1 = ee;
                t = big_m - oe;
                t = if t > 0 { t } else { 0 };
                f -= e;
                f = if f > t { f } else { t };
                jj += 1;
            }
            eh[end] = (h1, 0);
            // The whole query was consumed on this row: a candidate `gscore`.
            if jj == qlen {
                if gscore <= h1 {
                    max_ie = i as i64;
                    gscore = h1;
                }
            }
            if row_max == 0 {
                break;
            }
            if row_max > max {
                max = row_max;
                max_i = i as i64;
                max_j = mj;
            } else if self.scoring.x_drop > 0 {
                // bwa's z-drop, in the same two cases.
                let di = i as i64 - max_i;
                let dj = mj - max_j;
                let drop = if di > dj {
                    max - row_max - ((di - dj) as i32) * e
                } else {
                    max - row_max - ((dj - di) as i32) * e
                };
                if drop > self.scoring.x_drop {
                    break;
                }
            }
            // Shrink the active range the way bwa does.
            let mut nb = beg;
            while nb < end && eh[nb].0 == 0 && eh[nb].1 == 0 {
                nb += 1;
            }
            beg = nb;
            let mut ne = end as i64;
            while ne >= beg as i64 && eh[ne as usize].0 == 0 && eh[ne as usize].1 == 0 {
                ne -= 1;
            }
            end = if ne + 2 < qlen as i64 { (ne + 2) as usize } else { qlen };
        }

        EH.set(eh);
        Ksw {
            // The local optimum and where it sat, bwa's `score`/`qle`/`tle`.
            score: max,
            qle: if max_j >= 0 { (max_j + 1) as usize } else { 0 },
            tle: if max_i >= 0 { (max_i + 1) as usize } else { 0 },
            // A zero extent says no row ever consumed the whole query; a real
            // one is at least 1.
            gscore: if max_ie < 0 { 0 } else { gscore },
            gtle: if max_ie < 0 { 0 } else { (max_ie + 1) as usize },
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotate::fasta::Record;

    fn rec(name: &str, seq: &str) -> Record {
        Record {
            name: name.into(),
            seq: seq.as_bytes().to_vec(),
        }
    }

    /// `ksw_gscore` against cases whose answer is arithmetic, not a fixture.
    ///
    /// It is the one piece here whose output no other stage can cross-check:
    /// `xdrop` is validated against bwa's `AS:i:` over thousands of alignments,
    /// but `gscore`/`gtle` appear in no SAM field. A wrong value shows up only as
    /// a clip decision going the wrong way, several stages downstream, which is
    /// how a broken version survived two rounds of end-to-end measurement.
    #[test]
    fn ksw_gscore_consumes_the_whole_query() {
        let s = seq(88, 7);
        let extra = seq(32, 11);
        let recs = [rec("c", &format!("{s}{extra}"))];
        let index = Reference::new(&recs).expect("index");
        let a = LocalAligner::new(&index);
        let q = s.as_bytes();
        let r = format!("{s}{extra}").into_bytes();
        let h0 = 12;

        // Identical prefix: the whole query aligns to the whole of it, so the
        // score is `h0` plus one match per base and the extent is the query
        // length. Anything else means the recurrence is wrong.
        let k1 = a.ksw_extend(q, &r, a.seeding.band, h0);
        assert_eq!(
            (k1.gscore, k1.gtle),
            (h0 + 88, 88),
            "identical 88-mer: expected h0 + 88 matches consuming 88 reference bases"
        );

        // One mismatch in the middle costs a match and pays the penalty: 5.
        let mut q2 = q.to_vec();
        q2[44] = match q2[44] {
            b'A' => b'C',
            _ => b'A',
        };
        let k2 = a.ksw_extend(&q2, &r, a.seeding.band, h0);
        assert_eq!(
            (k2.gscore, k2.gtle),
            (h0 + 88 - 5, 88),
            "one mismatch costs 5, extent unchanged"
        );

        // A reference shorter than the query cannot consume it without gaps, and
        // the gaps must not be free.
        let k3 = a.ksw_extend(q, &r[..80], a.seeding.band, h0);
        let (g3, t3) = (k3.gscore, k3.gtle);
        assert!(
            g3 < h0 + 88 && t3 == 80,
            "80 reference bases: expected a gapped score below the ungapped one \
             and an extent of 80, got score={g3} extent={t3}"
        );
    }

    /// A pseudo-random but fixed sequence, so tests do not depend on a seed.
    fn seq(n: usize, salt: u64) -> String {
        let mut x = salt.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut s = String::with_capacity(n);
        for _ in 0..n {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s.push(match (x >> 33) & 3 {
                0 => 'A',
                1 => 'C',
                2 => 'G',
                _ => 'T',
            });
        }
        s
    }

    #[test]
    fn gap_costs_match_bwas_convention() {
        // bwa charges `O + n*E` for a gap of length n (`-O 6 -E 1`), and
        // `ksw_extend` spends `o + e` to open and `e` per base after, which is
        // the same schedule written as a recurrence.
        let s = Scoring::default();
        let cost = |n: i32| s.gap_open as i32 + n * s.gap_extend as i32;
        assert_eq!(cost(1), 7);
        assert_eq!(cost(2), 8);
    }

    #[test]
    fn an_exact_query_is_found_with_a_full_score() {
        let genome = seq(3000, 11);
        let r = Reference::new(&[rec("c1", &genome)]).unwrap();
        let a = LocalAligner::new(&r);
        let q = &genome.as_bytes()[1000..1060];
        let hits = a.align(q);
        assert_eq!(hits.len(), 1, "{hits:?}");
        assert_eq!(hits[0].hit.start, 1000);
        assert_eq!(hits[0].hit.end, 1060);
        assert_eq!(hits[0].hit.strand, '+');
        // 60 matches at +1 each.
        assert_eq!(hits[0].score, 60);
    }

    #[test]
    fn the_reverse_complement_is_found_on_the_minus_strand() {
        let genome = seq(3000, 12);
        let r = Reference::new(&[rec("c1", &genome)]).unwrap();
        let a = LocalAligner::new(&r);
        let q = revcomp(&genome.as_bytes()[1000..1060]);
        let hits = a.align(&q);
        assert_eq!(hits.len(), 1, "{hits:?}");
        assert_eq!(hits[0].hit.start, 1000);
        assert_eq!(hits[0].hit.end, 1060);
        assert_eq!(hits[0].hit.strand, '-');
    }

    /// The case exact search cannot do, and the largest share of what `mem`
    /// contributes: full length with a handful of substitutions.
    #[test]
    fn mismatches_are_tolerated_and_scored() {
        let genome = seq(4000, 13);
        let r = Reference::new(&[rec("c1", &genome)]).unwrap();
        let a = LocalAligner::new(&r);
        let mut q = genome.as_bytes()[1500..1600].to_vec();
        // Four substitutions, spread out so a 10-base seed survives between
        // them.
        for i in [7usize, 31, 55, 79] {
            q[i] = if q[i] == b'A' { b'C' } else { b'A' };
        }
        let hits = a.align(&q);
        assert!(!hits.is_empty(), "four mismatches in 100 bases must still map");
        assert_eq!(hits[0].hit.start, 1500);
        assert_eq!(hits[0].hit.end, 1600);
        // 96 matches, 4 mismatches: 96 - 16 = 80.
        assert_eq!(hits[0].score, 80, "{hits:?}");
    }

    /// The second-largest share: only part of the query belongs to the
    /// reference, and the rest must be clipped rather than dragging the
    /// alignment down.
    #[test]
    fn a_partially_matching_query_is_clipped() {
        let genome = seq(4000, 14);
        let r = Reference::new(&[rec("c1", &genome)]).unwrap();
        let a = LocalAligner::new(&r);
        let mut q = genome.as_bytes()[2000..2060].to_vec();
        // Replace the last 25 bases with something unrelated.
        q.truncate(35);
        q.extend_from_slice(seq(25, 99).as_bytes());
        let hits = a.align(&q);
        assert!(!hits.is_empty(), "{hits:?}");
        assert_eq!(hits[0].hit.start, 2000);
        // The span is the query length at the alignment start, as pyseer
        // reports it, while `query_aligned` records how much really aligned.
        assert_eq!(hits[0].hit.end - hits[0].hit.start, q.len() as u64);
        assert!(
            hits[0].query_aligned >= 30 && hits[0].query_aligned <= 45,
            "only the shared 35 bases should align, got {}",
            hits[0].query_aligned
        );
    }

    #[test]
    fn a_deletion_in_the_query_is_bridged() {
        let genome = seq(4000, 15);
        let r = Reference::new(&[rec("c1", &genome)]).unwrap();
        let a = LocalAligner::new(&r);
        let mut q = genome.as_bytes()[1000..1050].to_vec();
        q.extend_from_slice(&genome.as_bytes()[1053..1100]); // 3 bases dropped
        let hits = a.align(&q);
        assert!(!hits.is_empty(), "{hits:?}");
        assert_eq!(hits[0].hit.start, 1000);
        // 97 matches minus a 3-base gap (6 + 3 = 9): 97 - 9 = 88.
        assert!(hits[0].score >= 80, "{hits:?}");
        assert_eq!(hits[0].hit.end - hits[0].hit.start, q.len() as u64);
        assert!(hits[0].query_aligned >= 90, "{hits:?}");
    }

    #[test]
    fn an_unrelated_query_does_not_map() {
        let genome = seq(4000, 16);
        let r = Reference::new(&[rec("c1", &genome)]).unwrap();
        let a = LocalAligner::new(&r);
        assert!(a.align(seq(80, 12345).as_bytes()).is_empty());
    }

    #[test]
    fn a_query_below_the_minimum_score_is_dropped() {
        let genome = seq(4000, 17);
        let r = Reference::new(&[rec("c1", &genome)]).unwrap();
        let a = LocalAligner::new(&r);
        // 20 exact bases scores 20, under the default threshold of 30.
        let q = &genome.as_bytes()[500..520];
        assert!(a.align(q).is_empty(), "20 < min_score 30");
        // 40 clears it.
        let q = &genome.as_bytes()[500..540];
        assert!(!a.align(q).is_empty());
    }

    #[test]
    fn a_repeated_query_reports_every_equally_good_copy() {
        let unit = seq(200, 18);
        let filler_a = seq(300, 19);
        let filler_b = seq(300, 20);
        let genome = format!("{filler_a}{unit}{filler_b}{unit}{filler_a}");
        let r = Reference::new(&[rec("c1", &genome)]).unwrap();
        let a = LocalAligner::new(&r);
        let hits = a.align(&unit.as_bytes()[50..130]);
        assert_eq!(hits.len(), 2, "both copies tie: {hits:?}");
        assert!(hits.iter().all(|h| h.score == 80));
    }

    #[test]
    fn alignments_do_not_cross_a_contig_boundary() {
        let a_seq = seq(500, 21);
        let b_seq = seq(500, 22);
        let r = Reference::new(&[rec("c1", &a_seq), rec("c2", &b_seq)]).unwrap();
        let al = LocalAligner::new(&r);
        // Last 40 of c1 followed by the first 40 of c2: neither contig contains
        // this, and the alignment must not be allowed to bridge the join.
        let mut q = a_seq.as_bytes()[460..].to_vec();
        q.extend_from_slice(&b_seq.as_bytes()[..40]);
        for h in al.align(&q) {
            let clen = if h.hit.seqid == "c1" { 500 } else { 500 };
            assert!(h.hit.end <= clen, "{:?} runs past its contig", h.hit);
        }
    }
}
