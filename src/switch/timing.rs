//! Per-job grant accounting. VRAM and SM evidence have separate clocks, so a
//! job holding allocated but idle memory is not mistaken for a zero-VRAM job.
use crate::protocol::JobTiming;
use serde::{Deserialize, Serialize};

#[derive(Clone, Default, Serialize, Deserialize)]
struct ZeroTime {
    seconds: f64,
    at: Option<u64>,
    zero: Option<bool>,
}

impl ZeroTime {
    fn observe(&mut self, at: u64, used: Option<bool>, max_gap: u64) -> Option<f64> {
        let mut delta = 0.0;
        if let Some(previous) = self.at {
            if at < previous {
                return None;
            }
            if self.zero == Some(true) && used == Some(false) && at - previous <= max_gap {
                delta = seconds(at - previous);
                self.seconds += delta;
            }
        }
        self.at = Some(at);
        self.zero = used.map(|used| !used);
        Some(delta)
    }

    fn reset(&mut self) {
        self.at = None;
        self.zero = None;
    }
}

/// Per-run split of uncontended `no_utilisation` seconds before and after the first compute sample.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RunNoUtilBreakdown {
    pub seen_compute: bool,
    pub before_first_compute: f64,
    pub after_first_compute: f64,
}

fn seconds(ns: u64) -> f64 {
    ns as f64 / 1_000_000_000.0
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Timing {
    gpu_seconds: f64,
    preparation_seconds: f64,
    running_since: Option<u64>,
    #[serde(default)]
    gate_since: Option<u64>,
    preparation_since: Option<u64>,
    memory: ZeroTime,
    compute: ZeroTime,
    /// Intervals while holding the grant where this job showed no compute because another
    /// process was taking most of the GPU utilization.
    #[serde(default)]
    contended: ZeroTime,
    /// Cumulative wall `gpu_seconds` before the latest run began (`None` only in legacy snapshots).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    run_wall_baseline: Option<f64>,
    /// Cumulative `contended.seconds` before the latest run began (`None` only in legacy snapshots).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    run_contended_baseline: Option<f64>,
    /// Cumulative `preparation_seconds` before the latest run began.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    run_prep_baseline: Option<f64>,
    /// Cumulative `memory.seconds` (no_vram) before the latest run began.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    run_no_vram_baseline: Option<f64>,
    /// Cumulative `compute.seconds` (no_utilisation) before the latest run began.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    run_no_util_baseline: Option<f64>,
    /// False until the first non-contended `used == Some(true)` observation in the current run.
    #[serde(default)]
    run_seen_compute: bool,
    /// Uncontended `no_utilisation` deltas accumulated in the current run while `!run_seen_compute`.
    #[serde(default)]
    run_no_util_before_first_compute: f64,
    /// Uncontended `no_utilisation` deltas accumulated in the current run while `run_seen_compute`.
    #[serde(default)]
    run_no_util_after_first_compute: f64,
}

impl Timing {
    pub fn begin(&mut self, at: u64) {
        self.run_wall_baseline = Some(self.gpu_seconds);
        self.run_contended_baseline = Some(self.contended.seconds);
        self.run_prep_baseline = Some(self.preparation_seconds);
        self.run_no_vram_baseline = Some(self.memory.seconds);
        self.run_no_util_baseline = Some(self.compute.seconds);
        self.run_seen_compute = false;
        self.run_no_util_before_first_compute = 0.0;
        self.run_no_util_after_first_compute = 0.0;
        self.running_since = Some(at);
        self.preparation_since = Some(at);
        self.memory.reset();
        self.compute.reset();
        self.contended.reset();
    }

    pub fn memory(&mut self, at: u64, used: Option<bool>) {
        self.memory_with_gap(at, used, 2_000_000_000);
    }

    pub fn memory_with_gap(&mut self, at: u64, used: Option<bool>, max_gap: u64) {
        if !self.running_since.is_some_and(|start| at >= start) {
            return;
        }
        if self.gate_since.is_some() {
            return;
        }
        let _ = self.memory.observe(at, used, max_gap);
        if used == Some(true) {
            if let Some(start) = self.preparation_since.take() {
                self.preparation_seconds += seconds(at.saturating_sub(start));
            }
        }
    }

    /// The start of the grant being timed; none between grants.
    pub fn window(&self) -> Option<u64> {
        self.running_since
    }

    pub fn compute(&mut self, at: u64, used: Option<bool>, max_gap: u64) {
        self.compute_with_contention(at, used, false, max_gap);
    }

    /// Queue-imposed waits are exact intervals, independent of the NVML cadence.
    pub fn gate(&mut self, at: u64, waiting: bool) {
        self.memory.reset();
        self.compute.reset();
        self.contended.reset();
        if waiting {
            self.gate_since.get_or_insert(at);
        } else if let Some(start) = self.gate_since.take() {
            self.contended.seconds += seconds(at.saturating_sub(start));
        }
    }

    pub fn compute_with_contention(
        &mut self,
        at: u64,
        used: Option<bool>,
        contended: bool,
        max_gap: u64,
    ) {
        if !self.running_since.is_some_and(|start| at >= start) {
            return;
        }
        if self.gate_since.is_some() {
            return;
        }
        if contended {
            // Contended samples reflect waiting for a saturated co-resident job, not this
            // job's own GPU time or uncontended idleness.
            let _ = self.compute.observe(at, None, max_gap);
            let _ = self.contended.observe(at, Some(false), max_gap);
        } else {
            if let Some(delta) = self.compute.observe(at, used, max_gap) {
                if delta > 0.0 {
                    if self.run_seen_compute {
                        self.run_no_util_after_first_compute += delta;
                    } else {
                        self.run_no_util_before_first_compute += delta;
                    }
                }
                if used == Some(true) {
                    self.run_seen_compute = true;
                }
            }
            let _ = self.contended.observe(at, Some(true), max_gap);
        }
    }

    /// Current-run split of uncontended `no_utilisation` seconds before and after the first
    /// non-contended compute observation.
    pub fn run_no_util_breakdown(&self) -> RunNoUtilBreakdown {
        RunNoUtilBreakdown {
            seen_compute: self.run_seen_compute,
            before_first_compute: self.run_no_util_before_first_compute,
            after_first_compute: self.run_no_util_after_first_compute,
        }
    }

    /// Monotonic timestamp (ns) of the latest compute observation in the active run, if any.
    pub fn last_compute_at(&self) -> Option<u64> {
        self.compute.at
    }

    /// Current-run uncontended `no_utilisation` seconds (`before + after` for runs started on
    /// this build). Returns `0.0` when no run is active.
    pub fn current_run_no_utilisation_seconds(&self) -> f64 {
        if self.running_since.is_none() {
            return 0.0;
        }
        match self.run_no_util_baseline {
            Some(base) => (self.compute.seconds - base).max(0.0),
            None => self.run_no_util_before_first_compute + self.run_no_util_after_first_compute,
        }
    }

    pub fn stop(&mut self, at: u64) {
        self.gate(at, false);
        if let Some(start) = self.running_since.take() {
            self.gpu_seconds += seconds(at.saturating_sub(start));
        }
        if let Some(start) = self.preparation_since.take() {
            self.preparation_seconds += seconds(at.saturating_sub(start));
        }
        self.memory.reset();
        self.compute.reset();
        self.contended.reset();
    }

    pub fn snapshot(&self, at: u64) -> JobTiming {
        let wall_gpu = self.gpu_seconds
            + self
                .running_since
                .map(|start| seconds(at.saturating_sub(start)))
                .unwrap_or(0.0);
        let contention = self.contended.seconds
            + self.gate_since.map_or(0.0, |start| seconds(at.saturating_sub(start)));
        JobTiming {
            preparation_seconds: self.preparation_seconds
                + self
                    .preparation_since
                    .map(|start| seconds(at.saturating_sub(start)))
                    .unwrap_or(0.0),
            gpu_seconds: (wall_gpu - contention).max(0.0),
            no_vram_seconds: self.memory.seconds,
            no_utilisation_seconds: self.compute.seconds,
            contended_seconds: contention,
        }
    }

    /// Non-contended GPU seconds held during the currently active run only (excluding prior
    /// cooperative turns). Returns `0.0` when no run is active.
    pub fn current_run_gpu_seconds(&self, at: u64) -> f64 {
        let Some(start) = self.running_since else {
            return 0.0;
        };
        let wall = seconds(at.saturating_sub(start));
        let gate = self
            .gate_since
            .map_or(0.0, |g| seconds(at.saturating_sub(g)));
        let contended = match self.run_contended_baseline {
            Some(base) => (self.contended.seconds - base).max(0.0) + gate,
            // Legacy snapshot saved before per-run baselines existed: if no prior turns exist
            // (`gpu_seconds == 0.0`), all `contended.seconds` belong to this run; otherwise only
            // an active gate wait is attributable without borrowing prior turns' counters.
            None if self.gpu_seconds == 0.0 => self.contended.seconds + gate,
            None => gate,
        };
        (wall - contended).max(0.0)
    }

    /// Non-contended GPU seconds of the most recently completed run (`running_since.is_none()`).
    /// Returns `None` if a run is still active or if a legacy multi-turn snapshot lacks a per-run
    /// baseline (callers fall back to single-run wall time `finished_at - started_at`).
    pub fn last_run_gpu_seconds(&self, runs: u32) -> Option<f64> {
        if self.running_since.is_some() {
            return None;
        }
        match (self.run_wall_baseline, self.run_contended_baseline) {
            (Some(wall_base), Some(cont_base)) => {
                let wall = (self.gpu_seconds - wall_base).max(0.0);
                let cont = (self.contended.seconds - cont_base).max(0.0);
                Some((wall - cont).max(0.0))
            }
            _ if runs <= 1 => Some(self.snapshot(0).gpu_seconds),
            _ => None,
        }
    }

    /// Per-turn `JobTiming` breakdown for the most recently completed run (`running_since.is_none()`).
    pub fn last_run_timing(&self, runs: u32) -> Option<JobTiming> {
        if self.running_since.is_some() {
            return None;
        }
        let gpu_seconds = self.last_run_gpu_seconds(runs)?;
        let contended_seconds = match self.run_contended_baseline {
            Some(base) => (self.contended.seconds - base).max(0.0),
            None if runs <= 1 => self.contended.seconds,
            None => 0.0,
        };
        let preparation_seconds = match self.run_prep_baseline {
            Some(base) => (self.preparation_seconds - base).max(0.0),
            None if runs <= 1 => self.preparation_seconds,
            None => 0.0,
        };
        let no_vram_seconds = match self.run_no_vram_baseline {
            Some(base) => (self.memory.seconds - base).max(0.0),
            None if runs <= 1 => self.memory.seconds,
            None => 0.0,
        };
        let no_utilisation_seconds = match self.run_no_util_baseline {
            Some(base) => (self.compute.seconds - base).max(0.0),
            None if runs <= 1 => self.compute.seconds,
            None => 0.0,
        };
        Some(JobTiming {
            preparation_seconds,
            gpu_seconds,
            no_vram_seconds,
            no_utilisation_seconds,
            contended_seconds,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const S: u64 = 1_000_000_000;

    #[test]
    fn gate_wait_is_excluded_even_between_samples_and_across_restore() {
        let mut t = Timing::default();
        t.begin(S);
        t.gate(2 * S, true);
        let mut restored: Timing = serde_json::from_str(&serde_json::to_string(&t).unwrap()).unwrap();
        assert_eq!(restored.snapshot(12 * S).gpu_seconds, 1.0);
        restored.gate(13 * S, false);
        restored.stop(15 * S);
        assert_eq!(restored.snapshot(20 * S).gpu_seconds, 3.0);
        assert_eq!(restored.snapshot(20 * S).contended_seconds, 11.0);
    }

    #[test]
    fn preparation_runtime_and_idle_are_independent_and_freeze_on_departure() {
        let mut timing = Timing::default();
        timing.begin(S);
        timing.memory(S, Some(false));
        timing.memory(2 * S, Some(false));
        timing.memory(3 * S, Some(true));
        timing.compute(3 * S, Some(false), 3 * S);
        timing.compute(5 * S, Some(false), 3 * S);
        timing.stop(6 * S);
        let stats = timing.snapshot(100 * S);
        assert_eq!(stats.preparation_seconds, 2.0);
        assert_eq!(stats.gpu_seconds, 5.0);
        assert_eq!(stats.no_vram_seconds, 1.0);
        assert_eq!(stats.no_utilisation_seconds, 2.0);
    }

    #[test]
    fn unknown_samples_and_restart_gaps_do_not_count_as_idle() {
        let mut timing = Timing::default();
        timing.begin(S);
        timing.memory(S, Some(false));
        timing.memory(2 * S, None);
        timing.memory(3 * S, Some(false));
        timing.memory(9 * S, Some(false));
        assert_eq!(timing.snapshot(10 * S).no_vram_seconds, 0.0);
        let mut restored: Timing =
            serde_json::from_str(&serde_json::to_string(&timing).unwrap()).unwrap();
        restored.stop(10 * S);
        restored.begin(20 * S);
        restored.memory(21 * S, Some(true));
        restored.stop(22 * S);
        assert_eq!(restored.snapshot(30 * S).gpu_seconds, 11.0);
        assert_eq!(restored.snapshot(30 * S).preparation_seconds, 10.0);
    }

    #[test]
    fn contended_intervals_exclude_from_gpu_seconds_and_idle_and_survive_restarts() {
        let mut timing = Timing::default();
        timing.begin(0);
        for t in 0..=2 {
            timing.compute_with_contention(t * S, Some(true), false, 3 * S);
        }
        // 10s spent waiting because another job took most of the GPU utilization.
        for t in 3..=13 {
            timing.compute_with_contention(t * S, Some(false), true, 3 * S);
        }
        for t in 14..=16 {
            timing.compute_with_contention(t * S, Some(true), false, 3 * S);
        }
        // 2s genuinely idle while uncontended.
        for t in 17..=19 {
            timing.compute_with_contention(t * S, Some(false), false, 3 * S);
        }
        timing.stop(20 * S);
        let stats = timing.snapshot(100 * S);
        assert!((stats.contended_seconds - 10.0).abs() < 1e-6, "contended={}", stats.contended_seconds);
        assert!((stats.gpu_seconds - 10.0).abs() < 1e-6, "gpu={}", stats.gpu_seconds);
        assert!((stats.no_utilisation_seconds - 2.0).abs() < 1e-6, "no_util={}", stats.no_utilisation_seconds);

        // Multi-grant accumulation and restart serialization keep contended_seconds intact.
        let mut restored: Timing =
            serde_json::from_str(&serde_json::to_string(&timing).unwrap()).unwrap();
        restored.begin(30 * S);
        restored.compute_with_contention(31 * S, Some(true), false, 3 * S);
        restored.stop(35 * S);
        let after = restored.snapshot(40 * S);
        assert!((after.contended_seconds - 10.0).abs() < 1e-6);
        assert!((after.gpu_seconds - 15.0).abs() < 1e-6);

        // Pre-contended snapshots deserialize with contended_seconds = 0.
        let mut legacy = serde_json::to_value(&timing).unwrap();
        legacy.as_object_mut().unwrap().remove("contended").unwrap();
        let legacy: Timing = serde_json::from_value(legacy).unwrap();
        assert_eq!(legacy.snapshot(100 * S).contended_seconds, 0.0);
        assert_eq!(legacy.snapshot(100 * S).gpu_seconds, 20.0);
    }

    #[test]
    fn per_run_gpu_seconds_excludes_prior_cooperative_turns_and_handles_legacy_snapshots() {
        let mut timing = Timing::default();
        // Turn 1: 602s wall, 10s contended => 592s non-contended.
        timing.begin(100 * S);
        for t in 110..=120 {
            timing.compute_with_contention(t * S, Some(false), true, 3 * S);
        }
        timing.stop(702 * S);
        assert!((timing.snapshot(800 * S).gpu_seconds - 592.0).abs() < 1e-6);
        assert!((timing.last_run_gpu_seconds(1).unwrap() - 592.0).abs() < 1e-6);
        assert_eq!(timing.current_run_gpu_seconds(800 * S), 0.0);

        // Turn 2: starts at 1000s, runs 58s (with 3s contended in Turn 2 => 55s per-turn, 647s cumulative).
        timing.begin(1000 * S);
        for t in 1010..=1013 {
            timing.compute_with_contention(t * S, Some(false), true, 3 * S);
        }
        assert!((timing.current_run_gpu_seconds(1058 * S) - 55.0).abs() < 1e-6);
        assert!((timing.snapshot(1058 * S).gpu_seconds - 647.0).abs() < 1e-6);
        assert_eq!(timing.last_run_gpu_seconds(2), None);

        // Legacy snapshot restored mid-Turn-2 (no run_*_baseline): still excludes Turn 1's 602s!
        let mut legacy_active = serde_json::to_value(&timing).unwrap();
        legacy_active.as_object_mut().unwrap().remove("run_wall_baseline");
        legacy_active.as_object_mut().unwrap().remove("run_contended_baseline");
        let legacy_active: Timing = serde_json::from_value(legacy_active).unwrap();
        assert!((legacy_active.current_run_gpu_seconds(1058 * S) - 58.0).abs() < 1e-6);

        // Finish Turn 2 at 1600s (600s wall, 3s contended => 597s per-turn, 1189s cumulative).
        timing.stop(1600 * S);
        assert!((timing.last_run_gpu_seconds(2).unwrap() - 597.0).abs() < 1e-6);
        let turn2 = timing.last_run_timing(2).unwrap();
        assert!((turn2.gpu_seconds - 597.0).abs() < 1e-6);
        assert!((turn2.contended_seconds - 3.0).abs() < 1e-6);
        assert!((timing.snapshot(1700 * S).gpu_seconds - 1189.0).abs() < 1e-6);

        // Legacy finished multi-turn snapshot returns None so callers fall back to wall (fin - st).
        let mut legacy_done = serde_json::to_value(&timing).unwrap();
        legacy_done.as_object_mut().unwrap().remove("run_wall_baseline");
        legacy_done.as_object_mut().unwrap().remove("run_contended_baseline");
        let legacy_done: Timing = serde_json::from_value(legacy_done).unwrap();
        assert_eq!(legacy_done.last_run_gpu_seconds(2), None);
        assert!((legacy_done.last_run_gpu_seconds(1).unwrap() - 1189.0).abs() < 1e-6);
    }

    #[test]
    fn memory_with_gap_tracks_external_telemetry_cadence_and_freezes_preparation() {
        let mut ext = Timing::default();
        ext.begin(100 * S);
        // 3s remote telemetry cadence (> 2s local cap) still accumulates genuine 0-VRAM startup wait.
        ext.memory_with_gap(102 * S, Some(false), 30 * S);
        ext.memory_with_gap(105 * S, Some(false), 30 * S);
        assert!((ext.snapshot(105 * S).no_vram_seconds - 3.0).abs() < 1e-6);
        assert!((ext.snapshot(105 * S).preparation_seconds - 5.0).abs() < 1e-6);

        // First positive remote VRAM clears preparation_since and freezes preparation_seconds at 8.0s.
        ext.memory_with_gap(108 * S, Some(true), 30 * S);
        ext.memory_with_gap(111 * S, Some(true), 30 * S);
        let mid = ext.snapshot(200 * S);
        assert!((mid.preparation_seconds - 8.0).abs() < 1e-6);
        assert!((mid.gpu_seconds - 100.0).abs() < 1e-6);
        assert!((mid.no_vram_seconds - 3.0).abs() < 1e-6);

        // Genuine later 0-VRAM stretch across 3s intervals accumulates; >30s gap is dropped.
        ext.memory_with_gap(200 * S, Some(false), 30 * S);
        ext.memory_with_gap(203 * S, Some(false), 30 * S);
        ext.memory_with_gap(240 * S, Some(false), 30 * S);
        ext.stop(250 * S);
        let done = ext.snapshot(400 * S);
        assert!((done.preparation_seconds - 8.0).abs() < 1e-6);
        assert!((done.gpu_seconds - 150.0).abs() < 1e-6);
        assert!((done.no_vram_seconds - 6.0).abs() < 1e-6);

        // Local memory() still enforces the 2s gap cap.
        let mut local = Timing::default();
        local.begin(10 * S);
        local.memory(10 * S, Some(false));
        local.memory(13 * S, Some(false));
        assert_eq!(local.snapshot(13 * S).no_vram_seconds, 0.0);
    }

    #[test]
    fn no_util_breakdown_splits_before_and_after_first_compute_and_survives_roundtrip() {
        let mut t = Timing::default();
        t.begin(0);
        // 5s idle before first compute.
        for sec in 0..=5 {
            t.compute_with_contention(sec * S, Some(false), false, 3 * S);
        }
        // 10s contended wait: must NOT add to before/after and must NOT set seen_compute.
        for sec in 6..=16 {
            t.compute_with_contention(sec * S, Some(false), true, 3 * S);
        }
        // 8s gate wait: must NOT add to before/after.
        t.gate(17 * S, true);
        t.compute_with_contention(20 * S, Some(false), false, 3 * S);
        t.compute_with_contention(22 * S, Some(false), false, 3 * S);
        t.gate(25 * S, false);
        let mid = t.run_no_util_breakdown();
        assert!(!mid.seen_compute);
        assert!((mid.before_first_compute - 5.0).abs() < 1e-6);
        assert_eq!(mid.after_first_compute, 0.0);

        // First compute observation flips seen_compute.
        t.compute_with_contention(26 * S, Some(true), false, 3 * S);
        assert!(t.run_no_util_breakdown().seen_compute);

        // 7s post-compute uncontended idle, plus 5s contended wait (excluded).
        for sec in 27..=34 {
            t.compute_with_contention(sec * S, Some(false), false, 3 * S);
        }
        for sec in 35..=40 {
            t.compute_with_contention(sec * S, Some(false), true, 3 * S);
        }
        let b = t.run_no_util_breakdown();
        assert!(b.seen_compute);
        assert!((b.before_first_compute - 5.0).abs() < 1e-6);
        assert!((b.after_first_compute - 7.0).abs() < 1e-6);
        assert!(
            ((b.before_first_compute + b.after_first_compute) - t.current_run_no_utilisation_seconds())
                .abs()
                < 1e-6
        );
        assert_eq!(t.last_compute_at(), Some(40 * S));

        // JSON round-trip preserves breakdown exactly.
        let mut restored: Timing =
            serde_json::from_str(&serde_json::to_string(&t).unwrap()).unwrap();
        assert_eq!(restored.run_no_util_breakdown(), b);

        // Legacy JSON missing the new fields deserializes cleanly with defaults.
        let mut legacy = serde_json::to_value(&t).unwrap();
        let obj = legacy.as_object_mut().unwrap();
        obj.remove("run_seen_compute");
        obj.remove("run_no_util_before_first_compute");
        obj.remove("run_no_util_after_first_compute");
        let legacy_t: Timing = serde_json::from_value(legacy).unwrap();
        assert_eq!(legacy_t.run_no_util_breakdown(), RunNoUtilBreakdown::default());

        // Starting a new cooperative turn resets breakdown cleanly while preserving cumulative compute.seconds.
        restored.stop(45 * S);
        restored.begin(100 * S);
        assert_eq!(restored.run_no_util_breakdown(), RunNoUtilBreakdown::default());
        assert_eq!(restored.current_run_no_utilisation_seconds(), 0.0);
        assert!((restored.snapshot(100 * S).no_utilisation_seconds - 12.0).abs() < 1e-6);
    }
}
