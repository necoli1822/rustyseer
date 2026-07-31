// Copyright 2026 Sunju Kim
//
// Part of rustyseer (Rust port of pyseer, Copyright 2017 Marco Galardini and
// John Lees, Apache-2.0). Notice of changes: reimplemented in Rust; replaces
// `pybedtools` / `bedtools intersect` and `bedtools closest`.

//! Overlap and nearest-feature queries over an annotation.
//!
//! `annotate_hits.py` runs three bedtools calls per reference:
//!
//! ```text
//! intersect -wb                 -> the features a hit lands in
//! closest -D ref -iu            -> the nearest feature not upstream
//! closest -D ref -id            -> the nearest feature not downstream
//! ```
//!
//! All three are answered here from one sorted list per sequence.
//!
//! # What `-D ref` means, and why overlaps appear in all three
//!
//! With `-D ref` bedtools signs the distance by reference orientation: a
//! feature entirely to the left of the hit is negative, entirely to the right
//! positive, and an overlapping feature is zero. `-iu` drops the negatives and
//! `-id` drops the positives, so a feature the hit lands inside — distance zero
//! — survives *both* filters and is reported as the nearest on either side.
//!
//! That is not a quirk to be tidied away: a k-mer inside a gene genuinely has
//! that gene as its nearest feature in both directions, and the three output
//! columns then agree. Only `-io` would exclude overlaps, and pyseer does not
//! pass it.
//!
//! # Coordinates
//!
//! Everything here is 0-based half-open. See the note in
//! [`crate::annotate::gff`] and the divergence recorded on [`Hit`].

use crate::annotate::gff::Feature;
use std::collections::HashMap;

/// Features grouped by sequence and sorted by start, ready to query.
pub struct Annotation {
    by_seq: HashMap<String, Vec<Feature>>,
}

impl Annotation {
    pub fn new(mut features: Vec<Feature>) -> Self {
        features.sort_by(|a, b| {
            a.seqid
                .cmp(&b.seqid)
                .then(a.start.cmp(&b.start))
                .then(a.end.cmp(&b.end))
        });
        let mut by_seq: HashMap<String, Vec<Feature>> = HashMap::new();
        for f in features {
            by_seq.entry(f.seqid.clone()).or_default().push(f);
        }
        Self { by_seq }
    }

    pub fn is_empty(&self) -> bool {
        self.by_seq.values().all(|v| v.is_empty())
    }

    fn features(&self, seqid: &str) -> &[Feature] {
        self.by_seq.get(seqid).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Every feature overlapping `[start, end)`, in sorted order.
    ///
    /// `bedtools intersect` counts an overlap of at least one base, so
    /// abutting intervals do not overlap.
    pub fn overlapping(&self, seqid: &str, start: u64, end: u64) -> Vec<&Feature> {
        self.features(seqid)
            .iter()
            .filter(|f| f.start < end && start < f.end)
            .collect()
    }

    /// Nearest features at or after the hit — `closest -D ref -iu`.
    ///
    /// **Every** feature at the minimum distance is returned, not just one.
    /// `bedtools closest` reports all ties by default (`-t all`), and
    /// `extract_genes` joins them with `|`; two genes that both contain the hit
    /// are both at distance zero, so this is the common case rather than an
    /// edge case.
    pub fn nearest_after(&self, seqid: &str, start: u64, end: u64) -> Vec<&Feature> {
        Self::ties(
            self.features(seqid)
                .iter()
                .filter(|f| f.end > start) // not entirely to the left
                .map(|f| (distance(start, end, f), f)),
        )
    }

    /// Nearest features at or before the hit — `closest -D ref -id`.
    pub fn nearest_before(&self, seqid: &str, start: u64, end: u64) -> Vec<&Feature> {
        Self::ties(
            self.features(seqid)
                .iter()
                .filter(|f| f.start < end) // not entirely to the right
                .map(|f| (distance(start, end, f), f)),
        )
    }

    /// Everything sharing the minimum distance, in sorted order.
    fn ties<'a>(it: impl Iterator<Item = (u64, &'a Feature)>) -> Vec<&'a Feature> {
        let mut best = u64::MAX;
        let mut out: Vec<&Feature> = Vec::new();
        for (d, f) in it {
            if d < best {
                best = d;
                out.clear();
                out.push(f);
            } else if d == best {
                out.push(f);
            }
        }
        out
    }
}

/// Unsigned distance from a hit to a feature, as `bedtools closest` counts it.
///
/// Zero **only** for a genuine overlap. A feature that merely abuts the hit is
/// one away, not zero — treating book-ended as touching makes it tie with the
/// gene the hit is actually inside, and the neighbour then appears in the
/// output as if the hit sat in both.
fn distance(start: u64, end: u64, f: &Feature) -> u64 {
    if f.start < end && start < f.end {
        0
    } else if f.end <= start {
        start - f.end + 1
    } else {
        f.start - end + 1
    }
}

/// One mapping of one k-mer.
///
/// `start` and `end` are 0-based half-open.
///
/// # Divergence from pyseer
///
/// `annotate_hits.py:167` writes bwa's **1-based** start into a BED file,
/// whose start is 0-based; the interval it hands bedtools is therefore the
/// right length but shifted one base to the right. The shift only changes an
/// answer when a hit abuts a feature boundary exactly, which is why it has
/// gone unnoticed, but it is still wrong and it is not reproduced here. The
/// *displayed* interval is unaffected — that one pyseer builds separately and
/// correctly, and this crate prints the same 1-based inclusive string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hit {
    pub seqid: String,
    pub start: u64,
    pub end: u64,
    pub strand: char,
}

impl Hit {
    /// `contig:start-end`, 1-based inclusive — the form pyseer prints.
    pub fn display(&self) -> String {
        format!("{}:{}-{}", self.seqid, self.start + 1, self.end)
    }
}

/// The three gene columns for one hit, in pyseer's output order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HitGenes {
    /// Nearest feature at or before the hit.
    pub before: String,
    /// Features the hit lands in, joined with `|` when there is more than one.
    pub within: String,
    /// Nearest feature at or after the hit.
    pub after: String,
}

/// Join names the way `extract_genes` accumulates them: `|` between features,
/// and an empty name still occupies its slot.
fn join(names: impl Iterator<Item = String>) -> String {
    let v: Vec<String> = names.collect();
    v.join("|")
}

impl Annotation {
    /// Annotate one hit.
    pub fn annotate(&self, hit: &Hit) -> HitGenes {
        HitGenes {
            before: join(
                self.nearest_before(&hit.seqid, hit.start, hit.end)
                    .into_iter()
                    .map(|f| f.name.clone()),
            ),
            within: join(
                self.overlapping(&hit.seqid, hit.start, hit.end)
                    .into_iter()
                    .map(|f| f.name.clone()),
            ),
            after: join(
                self.nearest_after(&hit.seqid, hit.start, hit.end)
                    .into_iter()
                    .map(|f| f.name.clone()),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feat(name: &str, start: u64, end: u64) -> Feature {
        Feature {
            seqid: "c1".into(),
            start,
            end,
            strand: '+',
            name: name.into(),
            kind: "CDS".into(),
        }
    }

    /// Three genes with gaps: [100,200) [300,400) [500,600).
    fn ann() -> Annotation {
        Annotation::new(vec![
            feat("geneB", 300, 400),
            feat("geneA", 100, 200),
            feat("geneC", 500, 600),
        ])
    }

    fn hit(start: u64, end: u64) -> Hit {
        Hit {
            seqid: "c1".into(),
            start,
            end,
            strand: '+',
        }
    }

    #[test]
    fn a_hit_inside_a_gene_reports_it_in_all_three_columns() {
        // Distance zero survives both the -iu and the -id filter.
        let g = ann().annotate(&hit(320, 350));
        assert_eq!(g.within, "geneB");
        assert_eq!(g.before, "geneB");
        assert_eq!(g.after, "geneB");
    }

    #[test]
    fn a_hit_between_genes_gets_its_two_neighbours() {
        let g = ann().annotate(&hit(420, 450));
        assert_eq!(g.within, "");
        assert_eq!(g.before, "geneB");
        assert_eq!(g.after, "geneC");
    }

    #[test]
    fn a_hit_before_everything_has_no_left_neighbour() {
        let g = ann().annotate(&hit(10, 20));
        assert_eq!(g.before, "");
        assert_eq!(g.within, "");
        assert_eq!(g.after, "geneA");
    }

    #[test]
    fn a_hit_after_everything_has_no_right_neighbour() {
        let g = ann().annotate(&hit(900, 950));
        assert_eq!(g.before, "geneC");
        assert_eq!(g.within, "");
        assert_eq!(g.after, "");
    }

    #[test]
    fn overlapping_genes_are_joined_with_a_pipe() {
        let a = Annotation::new(vec![feat("g1", 100, 400), feat("g2", 300, 600)]);
        let g = a.annotate(&hit(350, 360));
        assert_eq!(g.within, "g1|g2");
    }

    #[test]
    fn abutting_is_not_overlapping() {
        // Half-open: a hit ending exactly where a gene starts does not touch it.
        let a = Annotation::new(vec![feat("g", 100, 200)]);
        assert!(a.overlapping("c1", 50, 100).is_empty());
        assert!(a.overlapping("c1", 200, 250).is_empty());
        // One base of overlap is enough.
        assert_eq!(a.overlapping("c1", 50, 101).len(), 1);
        assert_eq!(a.overlapping("c1", 199, 250).len(), 1);
    }

    #[test]
    fn a_different_sequence_shares_no_features() {
        let a = ann();
        let g = a.annotate(&Hit {
            seqid: "other".into(),
            start: 320,
            end: 350,
            strand: '+',
        });
        assert_eq!(g, HitGenes::default());
    }

    #[test]
    fn nearest_picks_the_closer_of_two() {
        let a = ann();
        let names = |v: Vec<&Feature>| -> Vec<String> {
            v.into_iter().map(|f| f.name.clone()).collect()
        };
        // Just past geneB, far from geneC.
        assert_eq!(names(a.nearest_after("c1", 405, 410)), ["geneC"]);
        assert_eq!(names(a.nearest_before("c1", 405, 410)), ["geneB"]);
        // Nearer to geneC than to geneB.
        assert_eq!(names(a.nearest_before("c1", 495, 499)), ["geneB"]);
        assert_eq!(names(a.nearest_after("c1", 495, 499)), ["geneC"]);
    }

    /// Two genes containing the hit are both at distance zero, so both are
    /// reported on both sides — `bedtools closest` keeps every tie.
    #[test]
    fn every_tied_feature_is_reported() {
        let a = Annotation::new(vec![feat("g1", 100, 400), feat("g2", 300, 600)]);
        let g = a.annotate(&hit(350, 360));
        assert_eq!(g.within, "g1|g2");
        assert_eq!(g.before, "g1|g2");
        assert_eq!(g.after, "g1|g2");
    }

    /// Ties away from zero count too: two genes equidistant on the same side.
    #[test]
    fn equidistant_neighbours_are_both_reported() {
        let a = Annotation::new(vec![feat("left1", 0, 100), feat("left2", 50, 100)]);
        let g = a.annotate(&hit(200, 210));
        assert_eq!(g.before, "left1|left2");
        assert_eq!(g.after, "");
    }

    /// A gene that merely abuts the hit does not tie with the gene the hit is
    /// inside. Counting book-ended as distance zero puts the neighbour in the
    /// output as though the hit were in both.
    #[test]
    fn a_book_ended_gene_does_not_tie_with_an_overlapping_one() {
        let a = Annotation::new(vec![
            feat("neighbour", 100, 300), // ends exactly where the hit starts
            feat("host", 300, 500),      // contains the hit
        ]);
        let g = a.annotate(&hit(300, 320));
        assert_eq!(g.within, "host");
        assert_eq!(g.before, "host");
        assert_eq!(g.after, "host");
    }

    #[test]
    fn distances_are_zero_only_for_a_real_overlap() {
        let f = feat("g", 100, 200);
        assert_eq!(distance(150, 160, &f), 0); // inside
        assert_eq!(distance(90, 110, &f), 0); // straddles the start
        assert_eq!(distance(200, 210, &f), 1); // book-ended on the right
        assert_eq!(distance(90, 100, &f), 1); // book-ended on the left
        assert_eq!(distance(210, 220, &f), 11);
        assert_eq!(distance(80, 90, &f), 11);
    }

    #[test]
    fn display_is_one_based_inclusive() {
        // A 30-base hit at 0-based 99 prints as 100-129.
        let h = hit(99, 129);
        assert_eq!(h.display(), "c1:100-129");
        assert_eq!(h.end - h.start, 30);
    }

    #[test]
    fn an_empty_annotation_answers_nothing() {
        let a = Annotation::new(vec![]);
        assert!(a.is_empty());
        assert_eq!(a.annotate(&hit(1, 2)), HitGenes::default());
    }
}
