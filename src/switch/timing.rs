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
    fn observe(&mut self, at: u64, used: Option<bool>, max_gap: u64) {
        if let Some(previous) = self.at {
            if at < previous {
                return;
            }
            if self.zero == Some(true) && used == Some(false) && at - previous <= max_gap {
                self.seconds += seconds(at - previous);
            }
        }
        self.at = Some(at);
        self.zero = used.map(|used| !used);
    }

    fn reset(&mut self) {
        self.at = None;
        self.zero = None;
    }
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
}

impl Timing {
    pub fn begin(&mut self, at: u64) {
        self.running_since = Some(at);
        self.preparation_since = Some(at);
        self.memory.reset();
        self.compute.reset();
        self.contended.reset();
    }

    pub fn memory(&mut self, at: u64, used: Option<bool>) {
        if !self.running_since.is_some_and(|start| at >= start) {
            return;
        }
        if self.gate_since.is_some() { return; }
        self.memory.observe(at, used, 2_000_000_000);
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
            self.compute.observe(at, None, max_gap);
            self.contended.observe(at, Some(false), max_gap);
        } else {
            self.compute.observe(at, used, max_gap);
            self.contended.observe(at, Some(true), max_gap);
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
}
