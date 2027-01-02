//! A compilation killed for outgrowing its memory cell runs again, and its
//! subqueue learns from the kill: running siblings share the memory it held,
//! each gaining at most one step, and every compilation not yet started,
//! itself included, gains one step. A job that grew is admitted at its whole cell: the kill showed that the declared
//! figures were short.
use super::model::Cell;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const STEP: u64 = 512 << 20;
/// Maximum number of `STEP` bumps a waiting non-donor sibling may accumulate above its
/// declared cell from other jobs' OOM kills.
pub const SIBLING_PROPAGATION_MAX_STEPS: u64 = 2;

/// Raised limits by job; job identities are unique across subqueues.
#[derive(Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Growth(BTreeMap<String, u64>);

impl Growth {
    /// Whether `job` already has a recorded OOM growth entry.
    pub fn has_grown(&self, job: &str) -> bool {
        self.0.contains_key(job)
    }
    /// The cell of a job's next attempt: one that grew at its whole raised cell, which never lowers its declaration;
    /// any other at its declared cell.
    pub fn cell(&self, job: &str, declared: Cell) -> Cell {
        self.0.get(job).map_or(declared, |grown| Cell::whole((*grown).max(declared.limit)))
    }
    /// `freed` is the killed attempt's limit; both lists carry current limits.
    /// Returns the running siblings' new limits.
    #[cfg(test)]
    pub fn out_of_memory(
        &mut self,
        freed: u64,
        running: &[(String, u64)],
        waiting: &[(String, u64)],
    ) -> Vec<(String, u64)> {
        let share = (freed / running.len().max(1) as u64).min(STEP);
        let raised: Vec<_> = running
            .iter()
            .map(|(job, limit)| (job.clone(), limit.saturating_add(share)))
            .collect();
        for (job, limit) in raised.iter().cloned().chain(
            waiting
                .iter()
                .map(|(job, limit)| (job.clone(), limit.saturating_add(STEP))),
        ) {
            self.0.insert(job, limit);
        }
        raised
    }
    /// Handles an OOM kill of `donor` that released `freed` bytes:
    /// - Running siblings share `freed`, each gaining at most one `STEP`.
    /// - Waiting `donor` gains `STEP` on its first OOM and adapts geometrically in `STEP`-aligned
    ///   increments on subsequent OOMs, clamped to `donor_ceiling` (and any per-entry ceiling,
    ///   never below its current limit).
    /// - Waiting non-donor siblings gain at most `STEP`, capped at
    ///   `declared_limit + SIBLING_PROPAGATION_MAX_STEPS * STEP` and clamped to their optional
    ///   per-entry ceiling when provided (never below their current limit).
    ///
    /// Each `waiting` entry is `(job_id, current_limit, declared_limit, ceiling)`.
    pub fn out_of_memory_for_donor(
        &mut self,
        donor: &str,
        freed: u64,
        running: &[(String, u64)],
        waiting: &[(String, u64, u64, Option<u64>)],
        donor_ceiling: Option<u64>,
    ) -> Vec<(String, u64)> {
        let share = (freed / running.len().max(1) as u64).min(STEP);
        let raised: Vec<_> = running
            .iter()
            .map(|(job, limit)| (job.clone(), limit.saturating_add(share)))
            .collect();
        for (job, limit) in &raised {
            self.0.insert(job.clone(), *limit);
        }
        for (job, current_limit, declared_limit, ceiling) in waiting {
            let next = if job == donor {
                let step = if self.has_grown(job) {
                    STEP.max((current_limit / 2).div_ceil(STEP).saturating_mul(STEP))
                } else {
                    STEP
                };
                let bumped = current_limit.saturating_add(step);
                let effective_ceiling = match (donor_ceiling, *ceiling) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
                match effective_ceiling {
                    Some(limit) => bumped.min(limit).max(*current_limit),
                    None => bumped,
                }
            } else {
                let cap = declared_limit
                    .saturating_add(STEP.saturating_mul(SIBLING_PROPAGATION_MAX_STEPS));
                let cap = match *ceiling {
                    Some(sibling_ceiling) => cap.min(sibling_ceiling).max(*current_limit),
                    None => cap,
                };
                current_limit.saturating_add(STEP).min(cap).max(*current_limit)
            };
            if next > *current_limit || job == donor {
                self.0.insert(job.clone(), next);
            }
        }
        raised
    }
    pub fn forget<'a>(&mut self, jobs: impl IntoIterator<Item = &'a str>) {
        for job in jobs {
            self.0.remove(job);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: u64 = 1 << 30;
    #[test]
    fn a_kill_spreads_its_memory_over_running_siblings_and_steps_the_waiting() {
        let mut growth = Growth::default();
        let owned = |jobs: &[(&str, u64)]| -> Vec<(String, u64)> {
            jobs.iter().map(|&(job, limit)| (job.to_owned(), limit)).collect()
        };
        let raised = growth.out_of_memory(
            GIB,
            &owned(&[("a", 4 * GIB), ("b", 4 * GIB), ("c", 4 * GIB), ("d", 4 * GIB)]),
            &owned(&[("killed", 4 * GIB), ("next", 2 * GIB)]),
        );
        assert_eq!(raised, owned(&[("a", 4 * GIB + GIB / 4), ("b", 4 * GIB + GIB / 4), ("c", 4 * GIB + GIB / 4), ("d", 4 * GIB + GIB / 4)]));
        assert_eq!(growth.cell("killed", Cell::whole(4 * GIB)).limit, 4 * GIB + STEP);
        assert_eq!(growth.cell("next", Cell::whole(2 * GIB)).limit, 2 * GIB + STEP);
        assert_eq!(growth.cell("next", Cell::whole(8 * GIB)).limit, 8 * GIB, "a raise never lowers a declaration");
        assert_eq!(growth.cell("unrelated", Cell::whole(GIB)).limit, GIB);
        let capped = growth.out_of_memory(8 * GIB, &owned(&[("a", 4 * GIB)]), &[]);
        assert_eq!(capped, owned(&[("a", 4 * GIB + STEP)]), "a sibling gains at most one step");
        growth.forget(["a", "killed"]);
        assert_eq!(growth.cell("killed", Cell::whole(4 * GIB)).limit, 4 * GIB);
        assert_eq!(growth.cell("next", Cell::whole(2 * GIB)).limit, 2 * GIB + STEP);
    }

    /// Q-G1.
    #[test]
    fn a_grown_job_is_admitted_at_its_whole_cell() {
        let mut growth = Growth::default();
        let declared = Cell { limit: 4 * GIB, expected: GIB };
        assert_eq!(growth.cell("j", declared), declared, "(a) the declared cell without growth");
        growth.out_of_memory(GIB, &[], &[("j".to_owned(), 4 * GIB)]);
        assert_eq!(growth.cell("j", declared), Cell::whole(4 * GIB + STEP), "(b) its whole grown cell");
    }

    #[test]
    fn out_of_memory_for_donor_steps_adaptively_and_clamps_to_ceiling() {
        const MIB: u64 = 1 << 20;
        let mut growth = Growth::default();
        assert!(!growth.has_grown("trace"));

        // First OOM of a small 64 MiB job preserves exact +STEP contract.
        growth.out_of_memory_for_donor(
            "small",
            64 * MIB,
            &[],
            &[("small".to_owned(), 64 * MIB, 64 * MIB, Some(16 * GIB))],
            Some(16 * GIB),
        );
        assert!(growth.has_grown("small"));
        assert_eq!(growth.cell("small", Cell::whole(64 * MIB)).limit, 64 * MIB + STEP);

        // Adaptive progression from 1280 MiB (1.25 GiB) reaches > 10 GiB in 5 retries.
        let declared = 1280 * MIB;
        let expected_sequence = [
            1792 * MIB,
            2816 * MIB,
            4352 * MIB,
            6912 * MIB,
            10496 * MIB,
        ];
        let mut current = declared;
        for &expected in &expected_sequence {
            growth.out_of_memory_for_donor(
                "trace",
                current,
                &[],
                &[("trace".to_owned(), current, declared, Some(16 * GIB))],
                Some(16 * GIB),
            );
            current = growth.cell("trace", Cell::whole(declared)).limit;
            assert_eq!(current, expected);
        }
        assert!(current >= 10 * GIB);

        // Ceiling clamps overshooting growth without lowering an already-higher current limit.
        growth.out_of_memory_for_donor(
            "trace",
            current,
            &[],
            &[("trace".to_owned(), current, declared, Some(12 * GIB))],
            Some(12 * GIB),
        );
        assert_eq!(growth.cell("trace", Cell::whole(declared)).limit, 12 * GIB);

        growth.out_of_memory_for_donor(
            "trace",
            12 * GIB,
            &[],
            &[("trace".to_owned(), 12 * GIB, declared, None)],
            Some(8 * GIB),
        );
        assert_eq!(
            growth.cell("trace", Cell::whole(declared)).limit,
            12 * GIB,
            "ceiling clamp never lowers an already-higher current limit"
        );
    }

    #[test]
    fn out_of_memory_for_donor_caps_sibling_propagation_and_preserves_wire_format() {
        const MIB: u64 = 1 << 20;
        let mut growth = Growth::default();
        let sib_decl = 512 * MIB;
        let high_decl = GIB;

        // Pre-seed a sibling that already grew above its propagation cap (e.g. from its own OOMs).
        growth.out_of_memory(GIB, &[], &[("already_high".to_owned(), 3 * GIB + STEP)]);
        assert_eq!(growth.cell("already_high", Cell::whole(high_decl)).limit, 4 * GIB);

        let mut donor_limit = 1280 * MIB;
        let mut sib_limit = sib_decl;
        for step_idx in 1..=5u64 {
            let raised = growth.out_of_memory_for_donor(
                "donor",
                donor_limit,
                &[("runner".to_owned(), 2 * GIB)],
                &[
                    ("donor".to_owned(), donor_limit, 1280 * MIB, Some(16 * GIB)),
                    ("sibling".to_owned(), sib_limit, sib_decl, Some(16 * GIB)),
                    ("already_high".to_owned(), 4 * GIB, high_decl, Some(16 * GIB)),
                ],
                Some(16 * GIB),
            );
            assert_eq!(raised, vec![("runner".to_owned(), 2 * GIB + STEP)]);
            donor_limit = growth.cell("donor", Cell::whole(1280 * MIB)).limit;
            sib_limit = growth.cell("sibling", Cell::whole(sib_decl)).limit;
            let expected_sib = sib_decl + STEP * step_idx.min(SIBLING_PROPAGATION_MAX_STEPS);
            assert_eq!(sib_limit, expected_sib, "step {step_idx}");
            assert_eq!(
                growth.cell("already_high", Cell::whole(high_decl)).limit,
                4 * GIB,
                "sibling already above propagation cap is neither lowered nor bumped further"
            );
        }

        // Verify transparent growth.json wire format round-trip.
        let encoded = serde_json::to_value(&growth).unwrap();
        let map = encoded.as_object().expect("transparent map");
        assert_eq!(map["sibling"].as_u64(), Some(sib_decl + STEP * SIBLING_PROPAGATION_MAX_STEPS));
        let decoded: Growth = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded.cell("sibling", Cell::whole(sib_decl)).limit, sib_limit);
    }

    #[test]
    fn out_of_memory_for_donor_clamps_waiting_sibling_to_per_sibling_ceiling() {
        let mut growth = Growth::default();
        let declared = (36 * GIB) / 10; // 3.6 GiB
        let usable = 4 * GIB;

        // First OOM on A: B has +STEP = 4.1 GiB, clamped to usable ceiling 4.0 GiB.
        // low_cap has a ceiling below its current limit: never lowered and not marked grown.
        growth.out_of_memory_for_donor(
            "a",
            declared,
            &[],
            &[
                ("a".to_owned(), declared, declared, Some(usable)),
                ("b".to_owned(), declared, declared, Some(usable)),
                ("low_cap".to_owned(), declared, declared, Some(3 * GIB)),
                ("uncapped_sib".to_owned(), declared, declared, None),
            ],
            Some(usable),
        );
        assert_eq!(growth.cell("a", Cell::whole(declared)).limit, usable);
        assert_eq!(growth.cell("b", Cell::whole(declared)).limit, usable);
        assert_eq!(growth.cell("low_cap", Cell::whole(declared)).limit, declared);
        assert!(!growth.has_grown("low_cap"));
        assert_eq!(growth.cell("uncapped_sib", Cell::whole(declared)).limit, declared + STEP);

        // Second OOM on A: B stays at 4.0 GiB and never exceeds its ceiling.
        growth.out_of_memory_for_donor(
            "a",
            usable,
            &[],
            &[("b".to_owned(), usable, declared, Some(usable))],
            Some(usable),
        );
        assert_eq!(growth.cell("b", Cell::whole(declared)).limit, usable);
    }
}
