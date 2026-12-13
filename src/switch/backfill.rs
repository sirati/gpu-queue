//! Queue jumps may consume spare memory only within the currently running
//! workload's declared time horizon. Unknown or expired estimates give no room.
use super::config::SwitchConfig;
use super::state::{Job, Side, State};
use crate::protocol::Mode;
use std::collections::HashSet;
use std::time::Instant;

/// Remaining-time context for the currently running workload, accounting for
/// teardown/retention, yielding/stopping states, and cooperative turn/budget limits.
pub struct RunningHorizon {
    others: usize,
    all_cooperative: bool,
    exclusive_queued: bool,
    shared_vram_queued: bool,
    any_queued: bool,
}

impl RunningHorizon {
    pub fn of(s: &State) -> Self {
        let parties: HashSet<_> = s.running().map(Job::party).collect();
        let others = parties.len().saturating_sub(1);
        let all_cooperative = s.running().all(|j| j.spec.cooperative);
        let exclusive_queued = s.exclusive_queued();
        let shared_vram_queued = s.shared_vram_queued();
        let any_queued = s.any_queued();
        Self {
            others,
            all_cooperative,
            exclusive_queued,
            shared_vram_queued,
            any_queued,
        }
    }

    fn coop_cap(&self, cfg: &SwitchConfig, j: &Job, now: Instant) -> Option<f64> {
        if !j.spec.cooperative || j.retention.is_some() {
            return None;
        }
        let admitted = j.admitted_at?;
        let elapsed = now.saturating_duration_since(admitted).as_secs_f64();
        let grace = j.shutdown_grace_secs.unwrap_or(cfg.job_kill_grace_secs);
        let turn = super::fairness::Turn::of(&j.spec, cfg, grace);
        let weight = 1.25_f64.powf(self.others as f64);
        let previous = j.police.shared_sample_at.unwrap_or(admitted);
        let spent_now = j.police.shared_spent
            + now.saturating_duration_since(previous).as_secs_f64() / weight;
        let mut cap = ((turn.budget - grace - spent_now).max(0.0)) * weight;
        let waiter_queued = match j.mode() {
            Mode::Exclusive => self.any_queued,
            Mode::Shared => self.exclusive_queued || self.shared_vram_queued,
        };
        if waiter_queued {
            cap = cap.min((turn.turn - elapsed).max(0.0));
            if self.all_cooperative {
                cap = cap.min((turn.min_hold - elapsed).max(0.0));
            }
        }
        Some(cap)
    }

    /// Remaining horizon this running job authorizes for EASY backfill. Unknown estimates
    /// still return `None` (never manufacturing backfill room), while yielding, stopping,
    /// departing, and tearing-down (`retention.is_some()`) jobs return `Some(0.0)` because
    /// a teardown safety deadline (e.g. 300 s) is an upper bound for a ~1-2 s cleanup, not
    /// guaranteed occupancy behind which later shared jobs may jump an exclusive waiter.
    pub fn backfill_remaining(&self, cfg: &SwitchConfig, j: &Job, now: Instant) -> Option<f64> {
        // Exclusive execution after startup cannot provide shared backfill time.
        if j.exclusive_starting() { return Some(0.0); }
        if j.yield_sent || j.kill.is_some() || j.departing || j.retention.is_some() {
            return Some(0.0);
        }
        let expected = crate::estimate::seconds(j.spec.expected_runtime_secs)? as f64;
        let elapsed = now.saturating_duration_since(j.admitted_at?).as_secs_f64();
        let mut rem = (expected - elapsed).max(0.0);
        if let Some(cap) = self.coop_cap(cfg, j, now) {
            rem = rem.min(cap);
        }
        Some(rem)
    }

    /// Predicted remaining time until this running job leaves the GPU, used for preparation
    /// lookahead (`place_lead_time`). Unlike `backfill_remaining`, a cooperative job with an
    /// unknown runtime estimate still has a bounded finish time from its turn/budget policy.
    pub fn finish_remaining(&self, cfg: &SwitchConfig, j: &Job, now: Instant) -> Option<f64> {
        self.finish_remaining_with_estimate(cfg, j, now, None)
    }

    /// Predicted remaining time until this running job leaves the GPU, optionally calibrated by
    /// observed GPU runtimes for this workload (`hist_gpu_secs`). When an active job outlives its
    /// historical median (`elapsed > hist`), falls back to Lindy survival (`elapsed`) capped by
    /// its declared remaining estimate and cooperative turn/budget ceiling.
    pub(crate) fn finish_remaining_with_estimate(
        &self,
        cfg: &SwitchConfig,
        j: &Job,
        now: Instant,
        hist_gpu_secs: Option<f64>,
    ) -> Option<f64> {
        if j.yield_sent || j.kill.is_some() || j.departing || j.retention.is_some() {
            return Some(0.0);
        }
        let elapsed = j
            .admitted_at
            .map(|a| now.saturating_duration_since(a).as_secs_f64());
        let expected_rem = crate::estimate::seconds(j.spec.expected_runtime_secs).and_then(|expected| {
            let elapsed = elapsed?;
            Some((expected as f64 - elapsed).max(0.0))
        });
        let base_rem = match (hist_gpu_secs, elapsed) {
            (Some(hist), Some(elap)) => {
                let lindy = if elap <= hist { hist - elap } else { elap };
                Some(match expected_rem {
                    Some(decl) => lindy.min(decl),
                    None => lindy,
                })
            }
            _ => expected_rem,
        };
        let coop_cap = self.coop_cap(cfg, j, now);
        match (base_rem, coop_cap) {
            (Some(e), Some(c)) => Some(e.min(c)),
            (Some(e), None) => Some(e),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        }
    }
}

pub fn fits(cfg: &SwitchConfig, s: &State, side: Side, id: u64, now: Instant) -> bool {
    let Some(need) = s
        .job(side, id)
        .and_then(|j| crate::estimate::seconds(j.spec.expected_runtime_secs))
    else {
        return false;
    };
    let horizon = RunningHorizon::of(s);
    let remaining = s
        .running()
        .filter_map(|j| horizon.backfill_remaining(cfg, j, now))
        .fold(0.0_f64, f64::max);
    need as f64 <= remaining
}
