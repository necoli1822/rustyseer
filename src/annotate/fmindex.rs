// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust; replaces
// the external `bwa fastmap` process with an in-process FM-index.

//! Exact whole-k-mer search against a reference (`bwa fastmap` replacement).
//!
//! # Why an exact search and not SMEM enumeration
//!
//! `bwa fastmap -l 9 -w 100` enumerates super-maximal exact matches, and
//! `bwa.py:126` then keeps only the ones that start at 0 and run the full
//! length of the query:
//!
//! ```python
//! if fastmap_fields[1] == '0' and fastmap_fields[2] == length:  # full hits only
//! ```
//!
//! An SMEM spanning the whole query *is* a full-length exact match, and its
//! occurrence set is the suffix-array interval of the whole query. So the
//! filtered output is exactly what a plain backward search returns, and
//! enumerating the shorter SMEMs on the way is work whose every result is
//! discarded. `-l 9` never binds, because 9 is far below any k-mer length.
//!
//! The equivalence was checked the other way round first: an FMD-index SMEM
//! enumeration was compared against `bwa fastmap` over 5,349 k-mers and agreed
//! on every interval, count, coordinate and strand
//! (`experiments/smem_test`). This module is the same index answering the
//! narrower question.
//!
//! # Layout
//!
//! The index covers the forward strand only, with contigs joined by a sentinel
//! that no query can contain, so no match can straddle two contigs. Reverse
//! hits come from searching the reverse complement of the k-mer, which is
//! cheaper than doubling the text and needs no mirror arithmetic.

use crate::annotate::fasta::{revcomp, Record};
use crate::annotate::intervals::Hit;
use libsais_rs::{libsais, SaSint};

/// Occurrences past this and the reference is repetitive enough that the hit
/// says nothing about location.
///
/// `bwa fastmap -w 100` prints `*` instead of the positions and
/// `bwa.py:130-138` skips the entry, leaving the k-mer unmapped unless some
/// other match already mapped it. Same number, same consequence.
pub const MAX_HITS: usize = 100;

/// Separator between contigs, and terminator.
///
/// Outside the query alphabet, so a match cannot span the join.
const SEP: u8 = b'$';

/// The BWT alphabet, in byte order, after [`Reference::new`]'s fold.
///
/// Byte order is lexicographic order here, so this doubles as the symbol
/// ranking the suffix array was built in.
const SYMS: &[u8] = b"$ACGNT";

/// Slots per rank checkpoint: the alphabet padded to a power of two.
///
/// Six symbols plus one spare, rounded up. Eight `u32` is 32 bytes, so a
/// checkpoint never straddles a cache line, and the index is a shift.
const SLOTS: usize = 8;

/// Slot for a byte outside [`SYMS`].
///
/// Its count never leaves zero, so a rank query for such a byte returns 0 and
/// [`Reference::extend_left`] reports the empty interval — which is what
/// "absent symbol" means.
const SPARE: u8 = 7;

/// Positions between rank checkpoints.
///
/// This trades table size against how far [`Rank::rank`] has to count past the
/// checkpoint. Measured over the whole `annotate_hits` run at `--cpu 1`, while
/// the counting was still a byte loop: 8 gave 3.34 s, 16 gave 3.18 s, 32 gave
/// 3.48 s.
///
/// It is not free to change now. Sixteen bytes is one `u128`, which is what
/// lets [`Rank::rank`] do the whole block in registers; another value needs
/// that rewritten.
const STRIDE: usize = 16;

/// `0x01` in every byte of a [`STRIDE`]-byte word.
const ONES: u128 = u128::MAX / 255;
/// `0x7f` in every byte.
const LOW7: u128 = ONES * 0x7f;
/// `0x80` in every byte.
const HIGH: u128 = ONES * 0x80;

/// The Burrows–Wheeler transform of `text` under suffix array `sa`.
///
/// The BWT, built from the suffix array directly. Written out rather than taken
/// `Vec<usize>` suffix array — widening `libsais`'s 32-bit one to hand it over
/// was the sole reason [`Reference`] ever held a second copy of the array.
fn bwt_of(text: &[u8], sa: &[SaSint]) -> Vec<u8> {
    let n = text.len();
    sa.iter()
        .map(|&p| {
            let p = p as usize;
            if p > 0 {
                text[p - 1]
            } else {
                text[n - 1]
            }
        })
        .collect()
}

/// Rank support over the BWT: occurrences of a symbol in a prefix.
///
/// This replaces `bio`'s `Occ`, which is a `Vec<Vec<usize>>` — one vector per
/// symbol, sampled every third position. It cost 36 MB on a 2.2 Mb reference,
/// half the process's resident set, and every rank query dereferenced a
/// per-symbol vector 5.8 MB long before it touched the BWT. The counts are
/// identical either way; this is the same quantity in 4.5 MB, with a
/// checkpoint's symbols adjacent so the lookup is one line.
///
/// Single-threaded that is a wash — 8.31 G cycles before, 8.29 G after, since
/// the shorter table is paid for by a longer count past the checkpoint. It is
/// the 8-thread run that shows what the footprint was doing: 0.61 s to 0.57 s,
/// eight workers no longer sharing 36 MB of last-level cache between them.
struct Rank {
    /// The BWT, with [`STRIDE`] trailing bytes so that the block containing any
    /// position can be read as one whole word. Their value does not matter:
    /// [`Rank::rank`] masks off everything at or past the position it was asked
    /// about, and that is never past the end of the real text.
    bwt: Vec<u8>,
    /// Length of the real BWT, without the padding.
    n: usize,
    /// `check[(i << 3) + s]`: occurrences of symbol `s` in `bwt[..i * STRIDE]`.
    ///
    /// `u32` because `libsais`'s 32-bit suffix array already caps the text at
    /// `i32::MAX`, so no count can overflow one; it halves the table.
    check: Vec<u32>,
    /// Byte to symbol slot; anything outside [`SYMS`] goes to [`SPARE`].
    slot: [u8; 256],
    /// BWT symbols strictly below each byte — the FM-index `C` array.
    less: [usize; 256],
}

impl Rank {
    fn new(mut bwt: Vec<u8>) -> Self {
        let mut slot = [SPARE; 256];
        for (i, &c) in SYMS.iter().enumerate() {
            slot[c as usize] = i as u8;
        }

        // `C[a]`, by byte value: an exclusive prefix sum of the BWT's symbol
        // counts. Byte order is the order the suffix array was built in.
        let mut less = [0usize; 256];
        for &c in &bwt {
            less[c as usize] += 1;
        }
        let mut acc = 0usize;
        for l in less.iter_mut() {
            let n = *l;
            *l = acc;
            acc += n;
        }

        let n = bwt.len();
        let blocks = (n / STRIDE) + 1;
        let mut check = vec![0u32; blocks * SLOTS];
        let mut cur = [0u32; SLOTS];
        for b in 0..blocks {
            check[b * SLOTS..b * SLOTS + SLOTS].copy_from_slice(&cur);
            let lo = b * STRIDE;
            for &c in &bwt[lo..(lo + STRIDE).min(n)] {
                cur[slot[c as usize] as usize] += 1;
            }
        }

        bwt.resize(blocks * STRIDE + STRIDE, 0);
        Rank {
            bwt,
            n,
            check,
            slot,
            less,
        }
    }

    /// Occurrences of `a` in `bwt[..pos]`.
    ///
    /// The count between the checkpoint and `pos` is over at most fifteen
    /// bytes, and a loop over that many is mostly loop — a data-dependent trip
    /// count the branch predictor cannot learn. Reading the block as one `u128`
    /// and doing the compare in SWAR makes it straight-line: it retires 3%
    /// *more* instructions and spends 4% fewer cycles, 8.09 G to 7.79 G, taking
    /// the `--cpu 1` run from 3.13 s to 3.04 s.
    #[inline]
    fn rank(&self, pos: usize, a: u8) -> usize {
        let b = pos / STRIDE;
        let base = self.check[b * SLOTS + self.slot[a as usize] as usize] as usize;
        let start = b * STRIDE;
        let word = u128::from_le_bytes(*self.bwt[start..].first_chunk::<STRIDE>().unwrap());
        // A byte equal to `a` becomes zero here, and nothing else does.
        let x = word ^ (ONES * a as u128);
        // Bit 7 of a byte, set exactly when that byte is zero. `y + LOW7`
        // cannot carry between bytes (`0x7f + 0x7f < 0x100`), so unlike the
        // `(x - ONES) & !x` form this has no false positives and needs no
        // assumption about which byte values can appear.
        let zero = !(x | ((x & LOW7) + LOW7)) & HIGH;
        // Bytes at or past `pos` do not count; `pos - start` is in `0..STRIDE`,
        // so the shift is in range and the padding is always masked away.
        let mask = (1u128 << ((pos - start) * 8)) - 1;
        base + (zero & mask).count_ones() as usize
    }

    /// One step of backward search: the interval of `aP` from that of `P`.
    ///
    /// `None` when `aP` is absent. This lives on `Rank` rather than on
    /// [`Reference`] because [`Ftab`] has to run it while the `Reference` is
    /// still being assembled.
    #[inline]
    fn extend(&self, (l, r): (usize, usize), a: u8) -> Option<(usize, usize)> {
        let less = self.less[a as usize];
        let nl = less + self.rank(l, a);
        let nr = less + self.rank(r, a);
        (nl < nr).then_some((nl, nr))
    }
}

/// Longest word [`Ftab`] tabulates.
///
/// Every order quadruples the table, and past a point the lookup misses cache
/// more often than the walk it replaced. Cycles over the `--cpu 1` run, median
/// of three, against 7.79 G with no table at all: order 6 gives 7.76 G, order 8
/// gives 7.55 G, order 9 gives 7.59 G, order 10 gives 7.68 G at 11 MB.
const FTAB_ORDER: usize = 8;

/// `A`, `C`, `G`, `T` to `0..4`; anything else to [`NOT_BASE`].
const BASE: [u8; 256] = {
    let mut t = [NOT_BASE; 256];
    t[b'A' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'T' as usize] = 3;
    t
};

/// [`BASE`] for a byte that is not one.
const NOT_BASE: u8 = 4;

/// Suffix-array interval of every ACGT word up to [`FTAB_ORDER`] bases.
///
/// The seeding walk (`LocalAligner::left_extensions`) restarts from the whole
/// index at every right end of the query and extends leftwards a base at a
/// time, so it repeats the first steps of the same descent about as many times
/// as the query is long. Tabulating them turns those steps into one array read.
///
/// It buys less than the step count suggests, and the reason is worth writing
/// down: the shallow steps were already the *cheap* ones. There are only
/// `4^d` distinct intervals at depth `d`, so up to about depth 6 the checkpoints
/// and BWT blocks those rank queries touch are the same few thousand lines on
/// every query and stay in cache. The table replaces cheap hot reads with other
/// cheap hot reads. What it does remove is the arithmetic and the branch per
/// step, which is worth 3% of the run at order 8 — see [`FTAB_ORDER`], where
/// order 6 is worth half that and order 10 is worse than nothing.
struct Ftab {
    /// Interval of the length-`d` word with code `c` at `iv[off[d] + c]`;
    /// `(0, 0)` where the word is absent.
    iv: Vec<(u32, u32)>,
    /// Where each length starts in `iv`; `off[0]` is unused.
    off: [usize; FTAB_ORDER + 2],
}

impl Ftab {
    fn new(rank: &Rank) -> Self {
        let mut off = [0usize; FTAB_ORDER + 2];
        for d in 1..=FTAB_ORDER {
            off[d + 1] = off[d] + (1 << (2 * d));
        }
        let mut iv: Vec<(u32, u32)> = Vec::with_capacity(off[FTAB_ORDER + 1]);
        let whole = (0usize, rank.n);
        // A word's code puts the base nearest the query's right end in the low
        // bits, so prepending one — which is what backward search does — adds it
        // above everything already there, and the shorter word is the code's low
        // part. Every entry is therefore one `extend` from an entry already
        // built.
        for d in 1..=FTAB_ORDER {
            for code in 0..(1usize << (2 * d)) {
                let prev = if d == 1 {
                    Some(whole)
                } else {
                    let (l, r) = iv[off[d - 1] + (code & ((1 << (2 * (d - 1))) - 1))];
                    (l < r).then_some((l as usize, r as usize))
                };
                let next = prev
                    .and_then(|p| rank.extend(p, b"ACGT"[code >> (2 * (d - 1))]))
                    .unwrap_or((0, 0));
                iv.push((next.0 as u32, next.1 as u32));
            }
        }
        Ftab { iv, off }
    }
}

/// An FM-index over one reference.
pub struct Reference {
    /// The concatenated forward text, kept because the local aligner extends
    /// against the actual bases (`crate::annotate::local`).
    text: Vec<u8>,
    rank: Rank,
    ftab: Ftab,
    /// Suffix array in the 32-bit form `libsais` produced.
    ///
    /// Widening it to `usize` left an 18 MB array where 9 MB says the same
    /// thing, and the pass that built it held both at once; `libsais`'s own
    /// index type already caps the text at `i32::MAX`, so nothing is lost.
    /// This is a memory change and not a speed one — it took peak RSS from
    /// 41 MB to 25 MB and left `--cpu 1` at 3.13 s against 3.14 s.
    sa: Vec<SaSint>,
    /// `(name, offset in the concatenated text, length)`, in file order.
    contigs: Vec<(String, usize, usize)>,
}

/// What a query found.
pub enum Search {
    /// Not present in this reference.
    Absent,
    /// Present, with these positions.
    Hits(Vec<Hit>),
    /// Present in more than [`MAX_HITS`] places; positions withheld.
    TooMany,
}

impl Reference {
    /// Build the index from FASTA records.
    pub fn new(records: &[Record]) -> Option<Self> {
        let mut text: Vec<u8> = Vec::new();
        let mut contigs = Vec::with_capacity(records.len());
        for r in records {
            contigs.push((r.name.clone(), text.len(), r.seq.len()));
            text.extend_from_slice(&r.seq);
            text.push(SEP);
        }
        if text.is_empty() {
            return None;
        }

        // Five symbols plus the separator — [`SYMS`]. Anything else in the
        // reference — an IUPAC ambiguity code, say — is folded to `N`, which no
        // k-mer can match, so those positions simply never produce a hit.
        for b in text.iter_mut() {
            if !matches!(*b, b'A' | b'C' | b'G' | b'T' | SEP) {
                *b = b'N';
            }
        }

        let mut sa_i = vec![0 as SaSint; text.len()];
        if libsais(&text, &mut sa_i, 0, None) != 0 {
            return None;
        }
        let sa = sa_i;
        // The BWT is handed straight over: `Rank` keeps it, so there is never a
        // second copy of it or of the suffix array.
        let rank = Rank::new(bwt_of(&text, &sa));
        let ftab = Ftab::new(&rank);

        Some(Self {
            text,
            rank,
            ftab,
            sa,
            contigs,
        })
    }

    /// Map a global text offset back to its contig.
    ///
    /// Returns `None` when the match would run off the end of the contig,
    /// which cannot happen given the sentinel but is cheap to assert.
    fn locate(&self, pos: usize, len: usize) -> Option<(&str, usize)> {
        // Contigs are laid out in order, so a linear scan is fine for the
        // dozens of records a draft assembly has; a finished genome has one.
        for (name, off, clen) in &self.contigs {
            if pos >= *off && pos < *off + *clen {
                let local = pos - *off;
                return (local + len <= *clen).then_some((name.as_str(), local));
            }
        }
        None
    }

    /// Every full-length exact occurrence of `kmer`, on both strands.
    ///
    /// Positions are 0-based half-open and sorted, so the output does not
    /// depend on suffix-array order.
    pub fn find(&self, kmer: &[u8]) -> Search {
        if kmer.is_empty() {
            return Search::Absent;
        }
        let mut hits: Vec<Hit> = Vec::new();
        let mut total = 0usize;

        let rc = revcomp(kmer);
        for (strand, query) in [('+', kmer), ('-', rc.as_slice())] {
            // A k-mer containing anything but ACGT cannot match: the reference
            // has those positions folded to `N`, and `N` is not searched for.
            if query.iter().any(|b| !matches!(b, b'A' | b'C' | b'G' | b'T')) {
                continue;
            }
            // A partial match is not a full-length hit, which is the only kind
            // `bwa.py` keeps, and `interval` answers only about whole patterns.
            let Some((lower, upper)) = self.interval(query) else {
                continue;
            };
            total += upper - lower;
            if total > MAX_HITS {
                return Search::TooMany;
            }
            for p in self.positions(lower, upper) {
                if let Some((name, local)) = self.locate(p, query.len()) {
                    hits.push(Hit {
                        seqid: name.to_string(),
                        start: local as u64,
                        end: (local + query.len()) as u64,
                        strand,
                    });
                }
            }
        }

        if hits.is_empty() {
            return Search::Absent;
        }
        hits.sort_by(|a, b| {
            a.seqid
                .cmp(&b.seqid)
                .then(a.start.cmp(&b.start))
                .then(a.strand.cmp(&b.strand))
        });
        Search::Hits(hits)
    }

    /// Suffix-array interval of an exact occurrence of `query`, half-open.
    ///
    /// The whole pattern or nothing: a partial match is not the question here,
    /// which is why this is not `bio`'s `backward_search` — that returns the
    /// longest matching *suffix* when the pattern is absent.
    pub fn interval(&self, query: &[u8]) -> Option<(usize, usize)> {
        if query.is_empty() {
            return None;
        }
        let mut iv = self.whole();
        for &a in query.iter().rev() {
            iv = self.extend_left(iv, a)?;
        }
        Some(iv)
    }

    /// Suffix-array interval of the empty pattern — every suffix.
    ///
    /// The starting state for [`Reference::extend_left`].
    pub fn whole(&self) -> (usize, usize) {
        (0, self.rank.n)
    }

    /// Prepend one base to an already-matched pattern.
    ///
    /// This is the single step [`Reference::interval`] iterates: a backward
    /// search grows the pattern *leftwards*, so the interval of `aP` is one
    /// rank computation away from the interval of `P`. Exposing it lets a caller
    /// walk `query[b..e]` for a fixed `e` and descending `b` at O(1) a base,
    /// where re-searching through [`Reference::interval`] costs O(e - b) each
    /// time. The SMEM collection in [`crate::annotate::local`] wants exactly
    /// that walk, at every `e`, so the difference is quadratic against cubic.
    ///
    /// It is *not* bwa's `bwt_extend`, which drives an FMD-index bidirectionally
    /// and can grow a match either way; this index covers the forward text only.
    /// Rightward growth has to come from restarting at a larger `e`.
    ///
    /// `None` when `a` never precedes an occurrence of `P`, i.e. `aP` is absent.
    #[inline]
    pub fn extend_left(&self, (l, r): (usize, usize), a: u8) -> Option<(usize, usize)> {
        self.rank.extend((l, r), a)
    }

    /// How many leading steps [`Reference::tabulated`] can answer.
    pub fn tabulated_order() -> usize {
        FTAB_ORDER
    }

    /// `A`, `C`, `G` or `T` as `0..4`, else `None`.
    ///
    /// The caller needs this to build the code it passes [`Reference::tabulated`],
    /// and it is the same "is this base matchable at all" test the walk makes.
    #[inline]
    pub fn base_code(b: u8) -> Option<usize> {
        let c = BASE[b as usize];
        (c != NOT_BASE).then_some(c as usize)
    }

    /// Interval of the length-`len` word with code `code`, from the tabulated
    /// prefixes.
    ///
    /// `code` is `sum(base_code(w[len - 1 - i]) << (2 * i))`, so it is built up
    /// as the word grows leftwards. `len` must be in `1..=tabulated_order()`.
    #[inline]
    pub fn tabulated(&self, len: usize, code: usize) -> Option<(usize, usize)> {
        let (l, r) = self.ftab.iv[self.ftab.off[len] + code];
        (l < r).then_some((l as usize, r as usize))
    }

    /// Text offsets of an interval.
    pub fn positions(&self, lower: usize, upper: usize) -> Vec<usize> {
        (lower..upper)
            .filter_map(|i| self.sa.get(i).map(|&x| x as usize))
            .collect()
    }

    /// Contig containing a text offset, and the offset within it.
    pub fn contig_of(&self, pos: usize) -> Option<(&str, usize, usize)> {
        self.contigs.iter().find_map(|(name, off, clen)| {
            (pos >= *off && pos < *off + *clen).then(|| (name.as_str(), pos - *off, *clen))
        })
    }

    /// Bases of one contig, by name.
    pub fn contig_seq(&self, name: &str) -> Option<&[u8]> {
        self.contigs
            .iter()
            .find(|(n, _, _)| n == name)
            .map(|(_, off, clen)| &self.text[*off..*off + *clen])
    }

    /// Contig names, in file order.
    pub fn contig_names(&self) -> impl Iterator<Item = &str> {
        self.contigs.iter().map(|(n, _, _)| n.as_str())
    }

    /// Where a contig starts in the concatenation, by name.
    ///
    /// bwa's `rb` is an offset into the same concatenation rather than a
    /// per-contig coordinate, and the order it induces is what
    /// `mem_sort_dedup_patch` leaves behind. See `LocalAligner::rb_key`.
    pub fn contig_offset(&self, name: &str) -> Option<usize> {
        self.contigs
            .iter()
            .find(|(n, _, _)| n == name)
            .map(|(_, off, _)| *off)
    }

    /// Total bases indexed, for progress reporting.
    pub fn len(&self) -> usize {
        self.contigs.iter().map(|(_, _, l)| l).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(name: &str, seq: &str) -> Record {
        Record {
            name: name.into(),
            seq: seq.as_bytes().to_vec(),
        }
    }

    fn hits(s: Search) -> Vec<Hit> {
        match s {
            Search::Hits(h) => h,
            Search::Absent => Vec::new(),
            Search::TooMany => panic!("unexpected TooMany"),
        }
    }

    /// Reference and query are chosen so the query's reverse complement is
    /// *absent*. Picking them carelessly gives two hits — one per strand — and
    /// makes a correct implementation look wrong.
    #[test]
    fn finds_a_forward_match_at_the_right_offset() {
        let r = Reference::new(&[rec("c1", "AAAACGTTGCAGGGG")]).unwrap();
        let h = hits(r.find(b"CGTTGCA"));
        assert_eq!(h.len(), 1, "revcomp TGCAACG must not also occur: {h:?}");
        assert_eq!(h[0].seqid, "c1");
        assert_eq!(h[0].start, 4);
        assert_eq!(h[0].end, 11);
        assert_eq!(h[0].strand, '+');
    }

    #[test]
    fn finds_the_reverse_complement_as_a_minus_strand_hit() {
        let r = Reference::new(&[rec("c1", "AAAACGTTGCAGGGG")]).unwrap();
        // The reference carries CGTTGCA; searching for its reverse complement
        // must find the same place, reported on the other strand.
        let h = hits(r.find(b"TGCAACG"));
        assert_eq!(h.len(), 1);
        assert_eq!(h[0].start, 4);
        assert_eq!(h[0].end, 11);
        assert_eq!(h[0].strand, '-');
    }

    /// A query equal to its own reverse complement occurs on both strands at
    /// the same place, and both are reported — as `bwa fastmap` does.
    #[test]
    fn a_palindromic_query_hits_both_strands() {
        let r = Reference::new(&[rec("c1", "TTTTGAATTCAAAA")]).unwrap();
        let h = hits(r.find(b"GAATTC")); // its own reverse complement
        assert_eq!(h.len(), 2);
        assert!(h.iter().all(|x| x.start == 4 && x.end == 10));
        assert!(h.iter().any(|x| x.strand == '+'));
        assert!(h.iter().any(|x| x.strand == '-'));
    }

    #[test]
    fn a_query_absent_from_the_reference_is_absent() {
        let r = Reference::new(&[rec("c1", "AAAAAAAAAA")]).unwrap();
        assert!(matches!(r.find(b"CGCGCGCG"), Search::Absent));
    }

    /// Neither contig is the other's reverse complement, so each query has
    /// exactly one hit and the count is a real signal.
    fn two_contigs() -> Reference {
        Reference::new(&[rec("c1", "GAGGTTAT"), rec("c2", "ACGACCTG")]).unwrap()
    }

    #[test]
    fn a_match_cannot_span_two_contigs() {
        // "TTAT" ends c1 and "ACGA" starts c2; concatenated they would read
        // TTATACGA, which the sentinel must keep unsearchable.
        let r = two_contigs();
        assert!(matches!(r.find(b"TTATACGA"), Search::Absent));
        // Each side on its own is found, so the sequences really are there.
        assert_eq!(hits(r.find(b"GAGGTTAT")).len(), 1);
        assert_eq!(hits(r.find(b"ACGACCTG")).len(), 1);
    }

    #[test]
    fn hits_are_attributed_to_the_right_contig() {
        let r = two_contigs();
        let h = hits(r.find(b"ACGACCTG"));
        assert_eq!(h.len(), 1);
        assert_eq!(h[0].seqid, "c2");
        assert_eq!(h[0].start, 0);
        assert_eq!(h[0].end, 8);
    }

    #[test]
    fn a_repeated_query_reports_every_copy_sorted() {
        let r = Reference::new(&[rec("c1", "ACGTAAACGTAAACGT")]).unwrap();
        let h = hits(r.find(b"ACGT"));
        let starts: Vec<u64> = h.iter().filter(|x| x.strand == '+').map(|x| x.start).collect();
        assert_eq!(starts, vec![0, 6, 12]);
        // Sorted output regardless of suffix-array order.
        assert!(h.windows(2).all(|w| (&w[0].seqid, w[0].start) <= (&w[1].seqid, w[1].start)));
    }

    #[test]
    fn more_than_max_hits_withholds_the_positions() {
        // 200 copies of a 4-mer: past the cap, as `bwa fastmap -w 100` is.
        let seq = "ACGTTTTT".repeat(200);
        let r = Reference::new(&[rec("c1", &seq)]).unwrap();
        assert!(matches!(r.find(b"ACGT"), Search::TooMany));
    }

    #[test]
    fn a_query_with_an_ambiguity_code_matches_nothing() {
        let r = Reference::new(&[rec("c1", "ACGTACGTACGT")]).unwrap();
        assert!(matches!(r.find(b"ACNT"), Search::Absent));
    }

    #[test]
    fn an_n_in_the_reference_is_not_matchable() {
        let r = Reference::new(&[rec("c1", "AAAANNNNAAAA")]).unwrap();
        assert!(matches!(r.find(b"NNNN"), Search::Absent));
        assert_eq!(hits(r.find(b"AAAA")).iter().filter(|h| h.strand == '+').count(), 2);
    }

    #[test]
    fn an_empty_query_finds_nothing() {
        let r = Reference::new(&[rec("c1", "ACGT")]).unwrap();
        assert!(matches!(r.find(b""), Search::Absent));
    }
}
